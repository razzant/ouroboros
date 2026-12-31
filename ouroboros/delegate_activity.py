"""What a delegated executor said and did, kept typed on the existing progress carrier (#1350).

``delegate_progress`` and the body's feed (``delegate_feed``) share this projection of journal events and
bounded timeline windows: text kind, delta, severity and actor stay typed for every consumer.

* **Source identity.** Each record covers an exact run-journal range, ``after_seq``
  (exclusive) to ``source.read_through`` (inclusive), read from the engine's own event
  stream (``gateways.claudexor_run_events``) whose ``seq`` is the same cursor
  ``delegate_wait`` already advances. Every event in the range belongs to exactly one
  part or to the technical seq runs, or is named as a gap inside the range when it did not
  reach this reader whole; no text joins across such a gap, nor across a keyed piece the
  preview left out (``speech_omitted``, ``_left_out``). A joined part names each
  fragment's seq and Unicode code point offset (``cuts``). Within the disclosed cut/run budgets a reader
  can present each ``(run_id, seq)`` once however two records' ranges overlap; beyond them it
  discloses possibly repeated text/counts with the retained source. Equal texts or timestamps
  are never merged, and a range is never counted as if every seq in it were an event.
* **Retained originals.** A task source keeps redacted SSE data as served, one LF per event; opaque
  payloads keep their observed id (``artifacts.store_actor_source_bytes``, category ``delegated_activity``,
  canonical custody store); the task-file route serves refs by content address (``gateway.task_archive.serve_task_source``).
* **Commit after emission.** The per-run cursor moves only when the caller reports the
  frame emitted. A process that lost it resumes at the last retained range, re-reading
  that range once; a reader's seq identity keeps it shown once. A terminal replay shows
  only the retained seqs no accepted frame carried (``retained_observations``), and a
  frame the replay answered moves the cursor too, so the feed does not offer it again.
  One publisher of a run's live words is active at a time (``handing_over``).
* **Honest gaps.** Unreadable or missing events inside a served range stay explicit gaps.
  The body follows the journal through its terminal tail (``delegate_feed.Feed``); a broken stream
  keeps its cursor for the next. An engine without the stream keeps the window view. The engine's
  refusal (``stream_error:<code>``) keeps what it served before it: a retryable one is retried;
  a permanent one is not read again. Later window records name the refused range, pass it
  only after emission, and promise no later read. Retained legacy provisional/final gaps
  remain readable and replayable.
* **Voice.** The executor's words stay attributed to the executor; the frame keeps
  ``narration=False``. An executor sentence is not evidence that a claim holds.
* **One utterance per engine key.** A message the engine keys (``speech``: an opaque key,
  compared only within its run and actor) is one part per record, unless an event inside the
  range was not read whole (the pieces on either side stay apart); a piece of only whitespace
  is kept for the join and is no line of its own. Its fragments are a draft
  and its complete text replaces them; against a whole draft this process saw stream it is
  ``updated`` (different) or ``carried`` (equal, its beginning shown whole by earlier frame
  texts, so the frame log adds only its new words); unknown claims neither. A text the engine
  names as several drafts joined (``joined_speech_keys``) is the complete text of them all
  (``speech.joined``) only when it is exactly their words in order, by the digest and length kept
  of each (``_repeats``); in any doubt every word stays as read. An abandon statement
  (``speech_abandoned``) marks a draft, also in the recalled ``latest_message``. Unkeyed text
  keeps the adjacent-delta rule; the typed ``final`` answer stays its own part, never merged.

The record rides ``progress_meta["delegated_activity"]`` (validated by
``subagent_messages.delegated_activity_meta`` at emission, delivery and replay). The frame
text stays a speech-first plain rendering for text-only readers: Telegram, logs, the
model's recent-progress context and older clients.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import threading
from bisect import bisect_left
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from itertools import groupby
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros.utils import truncate_within_limit

log = logging.getLogger(__name__)

ACTIVITY_VERSION = 1
SOURCE_CATEGORY = "delegated_activity"
# Per-part preview bounds. The retained source keeps every original byte; these only
# size what one progress row carries, generous enough that ordinary narration is whole.
_TEXT_CHARS = {"message": 6000, "thinking": 2000, "problem": 1200}
_SPEECH_BUDGET = 24_000
_MAX_PARTS = 40
# Identity inside one record: fragment boundaries of joined parts, and runs of technical
# seqs. Beyond these the record says so (``cuts_truncated`` / ``seqs_truncated``).
_MAX_CUTS = 1000
_MAX_SEQ_RUNS = 500
# The carrier's own bound (``subagent_messages._ACTIVITY_MAX_CHARS``) with headroom.
_RECORD_CHARS = 60_000
_TOP_LABELS = 6
_RECENT_TECHNICAL = 24
_DETAIL_CHARS = 160
_RECAP_CHARS = 700
_LINE_MESSAGE_CHARS = 600
_PROGRESS_TEXT_CHARS = 2000
_OMISSION = "\n⚠️ OMISSION NOTE: truncated at "
# The engine's typed error kinds beyond ``payload.error`` / ``tool.status == "error"``:
# mirrors ERROR_EVENT_TYPES in Claudexor control-api/src/run-timeline.ts (80ef3839).
_ERROR_RUN_EVENTS = frozenset({"run.failed", "reviewer.failed", "reviewer.timed_out"})
_MEMO_LIMIT = 256
_SPEECH_OPS = ("fragment", "complete", "abandoned")
_DRAFT_ACTORS = 32
# What stays here of a streamed text block instead of its words: their running sha256 (None once it ended or is
# unknown), their code points, and how many of the first ones the frame texts showed whole.
_Block = Tuple[Any, int, int]
_ENDED: _Block = (None, 0, 0)


@dataclass
class _RunMemo:
    """What this process committed to the human for one (task, run)."""

    shown_through: Optional[int] = None  # None: unknown here, resolved from retained sources
    latest_message: Dict[str, Any] = field(default_factory=dict)
    pending: Optional[Dict[str, Any]] = None  # a retained view whose emitter did not commit
    # Per actor, its text blocks since one last ended, by key in order ("": words no key names),
    # the latest ``_MAX_CUTS`` of them. An actor's blocks are sequential, so a new key of an
    # actor this process already saw began here. ``speech_whole``: every event of the run passed
    # this process (it started at seq 0, lost no event, evicted no actor).
    drafts: "OrderedDict[str, Dict[str, _Block]]" = field(default_factory=OrderedDict)
    speech_whole: Optional[bool] = None
    pending_drafts: Optional[Tuple["OrderedDict[str, Dict[str, _Block]]", bool]] = None
    refused: Optional[Dict[str, Any]] = None  # the engine's refusal of the stream for good: never read again
    # Per set of source names: verified holes and unresolved legacy framing, neither asked for again.
    unserved: Optional[Tuple[Tuple[str, ...], List[Tuple[int, int]], List[Tuple[int, int]]]] = None
    # One publisher of this run's live words at a time (``handing_over``): the speech thread, the window view
    # and a terminal replay hold it while they hand frames over, so none shows what another is showing.
    handoff: threading.Lock = field(default_factory=threading.Lock)


_MEMO: "OrderedDict[Tuple[str, str], _RunMemo]" = OrderedDict()
_MEMO_LOCK = threading.Lock()


def reset_process_memo() -> None:
    """Forget what this process showed and which engines list the stream (tests reuse ids)."""
    from ouroboros.gateways import claudexor_observation, claudexor_run_events

    with _MEMO_LOCK:
        _MEMO.clear()
    with claudexor_run_events._SUPPORT_LOCK:
        claudexor_run_events._SUPPORT.clear()
    with claudexor_observation._SUPPORT_LOCK:
        claudexor_observation._SUPPORT.clear()


def _memo(task_id: str, run_id: str) -> _RunMemo:
    with _MEMO_LOCK:
        memo = _MEMO.pop((task_id, run_id), None) or _RunMemo()
        _MEMO[(task_id, run_id)] = memo
        while len(_MEMO) > _MEMO_LIMIT:
            _MEMO.popitem(last=False)
        return memo


@contextlib.contextmanager
def handing_over(ctx: Any, run_id: str):
    """One publisher of this run's live words at a time (#6098). The body's speech thread, the window view of a
    detail read and a terminal replay hold it while they hand over frames: a frame the other has committed is no
    longer pending, and one it is still handing over is no one else's to replay, so the same words are not shown
    twice or beside each other."""
    with _memo(str(getattr(ctx, "task_id", "") or ""), run_id).handoff:
        yield


def _text(value: Any, limit: int) -> str:
    return truncate_within_limit(value, limit) if isinstance(value, str) else ""


def _words(part: Dict[str, Any]) -> bool:
    """Whether a part shows anything: a draft piece of only whitespace is carried, never a line of its own."""
    return isinstance(part.get("text"), str) and bool(part["text"].strip())


def _actor(harness: Any, attempt: Any) -> str:
    return "/".join(str(v) for v in (harness, attempt) if isinstance(v, str) and v)[:120]


def _safe_run(run_id: str) -> str:
    # Mirrors ``store_actor_source_bytes``'s source-id normalization; the seq suffix is never stripped.
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(run_id)).lstrip("._")


def _source_id(run_id: str, first: int, last: int, *, single: bool = False) -> str:
    # Opaque data cannot verify its own run id. Bind its source to the exact addressed run, not a sanitized alias.
    key = hashlib.sha256(run_id.encode()).hexdigest() if single else _safe_run(run_id)
    return f"{key}-{first}-{last}{'-sse' if single else ''}"[:160]


# -- classification (typed fields only) ------------------------------------------------

def _typed(item: Dict[str, Any], key: Any, op: Any, final: bool) -> Dict[str, Any]:
    """The engine's speech facts on one item: a message's key and op, the typed final
    answer (never keyed), or an abandon statement on any other event."""
    if not (isinstance(key, str) and key and op in _SPEECH_OPS):
        key = op = None
    if item["kind"] == "message" and final:
        item["final"] = True
    elif item["kind"] == "message" and op in ("fragment", "complete"):
        item.update(key=key, op=op)
    elif item["kind"] not in ("message", "thinking") and op == "abandoned":
        item["abandons"] = key
    return item


def _event_item(seq: int, value: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """One served journal event as speech, problem or technical activity. An event this
    reader cannot read whole is marked ``unreadable``: a line that is not a JSON object, or
    a message whose stated speech names no utterance it can use."""
    if value is None:
        return {"kind": "technical", "seq": seq, "actor": "", "label": "unreadable event line", "detail": "",
                "unreadable": True}
    etype = str(value.get("type") or "event")
    payload = value.get("payload") if isinstance(value.get("payload"), dict) else {}
    tool = payload.get("tool") if isinstance(payload.get("tool"), dict) else {}
    actor = _actor(payload.get("harness_id") or payload.get("harness"),
                   payload.get("attempt_id") or payload.get("attemptId"))
    htype = str(payload.get("type") or "") if etype == "harness.event" else ""
    stated = payload.get("speech") if htype else None
    speech = stated if isinstance(stated, dict) else {}
    final = bool(htype) and payload.get("final") is True
    if htype in ("message", "thinking") and isinstance(payload.get("text"), str):
        nested = payload.get("payload") if isinstance(payload.get("payload"), dict) else {}
        item = {"kind": htype, "seq": seq, "actor": actor, "text": payload["text"],
                "delta": nested.get("delta") is True, "joined": nested.get("joined_speech_keys")}
    elif payload.get("error") or tool.get("status") == "error" or etype in _ERROR_RUN_EVENTS:
        text = next((v for v in (payload.get("error"), tool.get("error_summary"), payload.get("text"),
                                 payload.get("message"), payload.get("title")) if isinstance(v, str) and v), etype)
        item = {"kind": "problem", "seq": seq, "actor": actor, "text": text,
                "label": str(tool.get("name") or htype or etype)[:120]}
    else:
        if htype == "tool_call":
            label, detail = str(tool.get("name") or htype), tool.get("target")
        elif htype == "tool_result":
            label, detail = "tool results", " ".join(str(v) for v in (tool.get("name"), tool.get("status")) if v)
        else:
            label = htype or etype
            detail = next((v for v in (payload.get("title"), payload.get("message"), payload.get("summary"))
                           if isinstance(v, str) and v and v != label), "")
        item = {"kind": "technical", "seq": seq, "actor": actor, "label": label[:80], "detail": _text(detail, _DETAIL_CHARS)}
    item = _typed(item, speech.get("key"), speech.get("op"), final)
    if htype == "message" and stated is not None and not (item.get("key") or item.get("final")):
        item["unreadable"] = True
    return item


def _window_item(row: Dict[str, Any]) -> Dict[str, Any]:
    """One bounded timeline-window row (an engine without the stream): no seq exists."""
    actor = _actor(row.get("harnessId"), row.get("attemptId"))
    title = row.get("title")
    speech = (row.get("speechKey"), row.get("speechOp"))
    if row.get("textKind") in ("message", "thinking") and isinstance(title, str):
        return _typed({"kind": row["textKind"], "actor": actor, "text": title, "delta": row.get("textDelta") is True},
                      *speech, row.get("textFinal") is True)
    label = str(title or row.get("type") or "event")
    if row.get("severity") == "error":
        return _typed({"kind": "problem", "actor": actor, "text": label, "label": str(row.get("type") or "")[:120]},
                      *speech, False)
    return _typed({"kind": "technical", "actor": actor, "label": label[:80], "detail": ""}, *speech, False)


def _speech(items: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split items into ordered speech/problem parts, technical items and abandon statements.

    Unkeyed text: only the engine's delta fact joins it, and only adjacent fragments of one
    stream (kind + actor); complete texts and every other event stay separate parts, as the
    engine's timeline contract states (``textDelta``). A joined part keeps its first and
    last seq, its fragment count and each later fragment's ``[seq, code_point_offset]``.
    A keyed message is one part per (actor, key), placed at its first item: fragments join
    as above wherever they fall, and its complete text waits beside them for ``_settle``, as do
    the keys an unkeyed text says it joined. The typed final answer never joins anything. No fragment
    joins across an event this reader did not get whole (``_holes``): it opens a new part, of its key too.
    """
    parts: List[Dict[str, Any]] = []
    technical: List[Dict[str, Any]] = []
    abandoned: List[Dict[str, Any]] = []
    first: Dict[Tuple[str, str], Dict[str, Any]] = {}  # a key's first part in this record
    keyed: Dict[Tuple[str, str], Dict[str, Any]] = {}  # the part its next fragment joins
    stream, lost, previous = None, -1, None  # ``lost``: the latest seq not read whole

    def after_loss(part: Dict[str, Any]) -> bool:
        return lost >= part.get("last_seq", lost + 1)

    for item in items:
        kind, seq = item["kind"], item.get("seq")
        if seq is not None:
            if item.get("unreadable"):
                lost = seq
            elif previous is not None and seq > previous + 1:
                lost = seq - 1
            previous = seq
        if item.get("abandons"):
            abandoned.append({"actor": item["actor"], "key": item["abandons"],
                              **({"seq": item["seq"]} if "seq" in item else {})})
        if kind in ("message", "thinking"):
            if item.get("key"):
                scope = (item["actor"], item["key"])
                part = keyed.get(scope)
                if part is None or (item["op"] == "fragment" and after_loss(part)):
                    part = keyed[scope] = {
                        "kind": kind, "actor": item["actor"], "text": "", "speech": {"key": item["key"], "op": "fragment"}}
                    first.setdefault(scope, part)
                    parts.append(part)
                elif item["op"] == "complete" and part is not first[scope]:
                    # A complete text is whole: it takes its utterance's first place; the pieces after a loss go.
                    parts[:] = [kept for kept in parts if kept is first[scope] or "speech" not in kept
                                or (kept["actor"], kept["speech"]["key"]) != scope]
                    part = keyed[scope] = first[scope]
                if "seq" in item:
                    part.setdefault("seq", item["seq"])
                    part["last_seq"] = item["seq"]
                if item["op"] == "complete":
                    part["complete"] = item["text"]
                else:
                    if part.get("fragments") and "seq" in item:
                        part.setdefault("cuts", []).append([item["seq"], len(part["text"])])
                    part["text"] += item["text"]
                    part["fragments"] = part.get("fragments", 0) + 1
                stream = None
                continue
            key = (kind, item["actor"])
            joins = item["delta"] and not item.get("final")
            last = parts[-1] if parts else None
            if joins and last is not None and stream == key and not after_loss(last):
                if "seq" in item:
                    last.setdefault("cuts", []).append([item["seq"], len(last["text"])])
                    last["last_seq"] = item["seq"]
                last["text"] += item["text"]
                last["fragments"] += 1
            else:
                part = {"kind": kind, "actor": item["actor"], "text": item["text"]}
                if "seq" in item:
                    part.update(seq=item["seq"], last_seq=item["seq"])
                if item.get("final"):
                    part["final"] = True
                elif item["delta"]:
                    part.update(delta=True, fragments=1)
                elif isinstance(item.get("joined"), list):
                    part["joined"] = item["joined"]
                parts.append(part)
            stream = key if joins else None
            continue
        stream = None
        if kind == "problem":
            parts.append({key: item[key] for key in ("kind", "seq", "actor", "label", "text") if key in item})
        else:
            technical.append(item)
    return parts, technical, abandoned


def _repeats(blocks: List[_Block], text: str) -> Optional[int]:
    """None unless ``text`` is word for word these blocks in order, each known whole; else how many code points of its
    beginning the frame texts already showed."""
    start = seen = 0
    for digest, chars, shown in blocks:
        words = text[start:start + chars].encode("utf-8", "surrogatepass")
        if digest is None or digest.digest() != hashlib.sha256(words).digest():
            return None
        seen += shown if seen == start else 0
        start += chars
    return seen if start == len(text) else None


def _settle(parts: List[Dict[str, Any]], abandoned: List[Dict[str, Any]], memo: _RunMemo, exact: bool):
    """What each keyed or joined part shows, and the actors' text blocks once this record is committed.

    The rule is the module's (one utterance per engine key); ``carried`` counts code points (``_displayed``). A
    joined text must name the actor's latest blocks, none of them ended. The whole draft is known only where the key
    began in view (a new key of an actor seen before, or the run's start) and every event since passed here:
    ``exact`` is a gap-free exact range. One that lost an event (``_holes``) or passes the cursor on window rows
    proves nothing and leaves nothing proven for later records. Unknown is never a difference or an equality.
    """
    gone = {(mark["actor"], mark["key"]) for mark in abandoned}
    drafts = OrderedDict((actor, {key: _ENDED if (actor, key) in gone else block for key, block in run.items()})
                         for actor, run in memo.drafts.items() if exact)
    whole = exact and bool(memo.speech_whole)
    for part in parts:
        complete, names, carried = part.pop("complete", None), part.pop("joined", None), None
        actor, speech = part["actor"], part.get("speech")
        run = drafts.get(actor, {})
        if part["kind"] != "message" or not (speech or run):
            continue
        if speech is None:
            if names and list(run)[-len(names):] == names:
                carried = _repeats([run[key] for key in names], part["text"])
            if carried is None:  # words of its own: nothing joins across them, though the latest draft may still complete
                run = dict([*[block for block in run.items() if block[0]][-1:], ("", _ENDED)])
            else:
                run, part["speech"] = {names[-1]: _ENDED}, {"key": names[0], "op": "complete", "joined": names}
        else:
            key = speech["key"]
            known = exact and (run or whole) and (actor, key) not in gone
            digest, chars, shown = run.get(key, (hashlib.sha256() if known else None, 0, 0))
            if digest is not None:
                digest = digest.copy()
                digest.update(part["text"].encode("utf-8", "surrogatepass"))
            run[key] = digest, chars + len(part["text"]), shown
            if complete is None:
                part["delta"] = True
                if len(run) > _MAX_CUTS:
                    del run[next(iter(run))]
            else:
                carried = _repeats([run[key]], complete)
                if carried is None and digest is not None and run[key][1]:
                    part["updated"] = True
                part.pop("cuts", None)
                part["text"], speech["op"], run = complete, "complete", {key: _ENDED}
        if carried:
            part["carried"] = carried
        drafts[actor] = run
        drafts.move_to_end(actor)
    if not exact:
        return OrderedDict(), False
    while len(drafts) > _DRAFT_ACTORS:
        drafts.popitem(last=False)
        whole = False
    return drafts, whole


def _displayed(drafts: "OrderedDict[str, Dict[str, _Block]]", record: Dict[str, Any]) -> None:
    """Advance a draft's displayed beginning over each piece that stands whole above this frame text's cut (a blank one
    has no line there). It stops at any other piece: from there the frame log prints the complete text again."""
    frame = progress_text(record)
    above, lines = frame.partition("\n")[0], iter(activity_lines(record, message_chars=_LINE_MESSAGE_CHARS, recap=False, log=True))
    for part in record["parts"]:
        if part["kind"] == "message" and _words(part):  # the messages' lines come first, one each
            above += "\n" + next(lines)
        run, key, size = drafts.get(part["actor"], {}), part.get("speech", {}).get("key"), len(part["text"])
        digest, chars, shown = run.get(key, _ENDED)
        if digest is not None and size <= _LINE_MESSAGE_CHARS and shown + size == chars and frame.startswith(above):
            run[key] = digest, chars, chars


def _holes(after: int, through: int, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The seqs of an exact range that did not reach this reader whole, as gaps inside it:
    ``not_served`` (the stream skipped them) or ``unreadable`` (a line or speech fact), each
    named: ``_frames`` keeps a record to ``_MAX_PARTS`` of them."""
    holes: List[Dict[str, Any]] = []

    def add(first: int, last: int, reason: str) -> None:
        if holes and holes[-1]["through_seq"] == first - 1 and holes[-1]["reason"] == reason:
            holes[-1]["through_seq"] = last
        else:
            holes.append({"after_seq": first - 1, "through_seq": last, "reason": reason})

    previous = after
    for item in [*items, {"seq": through + 1}]:
        if item["seq"] > previous + 1:
            add(previous + 1, item["seq"] - 1, "not_served")
        if item.get("unreadable"):
            add(item["seq"], item["seq"], "unreadable")
        previous = item["seq"]
    return holes


def _bounded(parts: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Preview bounds per row, the parts kept and those left out: messages and problems claim the budget before thinking.
    A text that joined drafts comes after other speech and before those drafts, whole or not at all: cut, it would hide
    their words. Kept, it stands for them where the first of them here began. A truncated part keeps only the fragment
    cuts inside its preview prefix; the record's cut budget is spent in order and a part it ran out on says
    ``cuts_truncated``."""
    places = defaultdict(list)
    for index, part in enumerate(parts):
        places[part["actor"], part.get("speech", {}).get("key")].append(index)
    runs = {index: sorted(i for key in part["speech"]["joined"] for i in places[part["actor"], key])
            for index, part in enumerate(parts) if "joined" in part.get("speech", ())}
    drafts = {i for run in runs.values() for i in run}
    budget, chosen, stood = _SPEECH_BUDGET, {}, set()
    for index in sorted(range(len(parts)), key=lambda i: (parts[i]["kind"] == "thinking", i in drafts, i not in runs)):
        part, run = parts[index], runs.get(index)
        cost = (sum(map(len, (part["text"], *part["speech"]["joined"]))) if run
                else min(len(part["text"]), _TEXT_CHARS[part["kind"]]))
        if index in stood or len(chosen) >= _MAX_PARTS or cost > budget:
            continue
        budget -= cost
        if run:
            stood.update(run)
            index, part["seq"] = run[0], parts[run[0]]["seq"]
        chosen[index] = part
    kept, cuts_left = [chosen[index] for index in sorted(chosen)], _MAX_CUTS
    for part in kept:
        limit, chars = _TEXT_CHARS[part["kind"]], len(part["text"])
        part["chars"] = chars
        if chars > limit and "joined" not in part.get("speech", ()):
            part.update(text=truncate_within_limit(part["text"], limit), truncated=True)
        if "cuts" in part:
            marker = part["text"].rfind(_OMISSION) if part.get("truncated") else -1
            prefix = marker if marker >= 0 else len(part["text"])
            cuts = [cut for cut in part["cuts"] if cut[1] < prefix]
            if len(cuts) > cuts_left:
                cuts, part["cuts_truncated"] = cuts[:cuts_left], True
            cuts_left -= len(cuts)
            part["cuts"] = cuts
    return kept, [part for index, part in enumerate(parts) if index not in chosen and index not in stood]


def _left_out(record: Dict[str, Any], part: Dict[str, Any]) -> None:
    """Count a part the preview leaves out. Its seqs stay read, so a keyed piece is also named
    in ``speech_omitted`` (present whenever a message is left out; ``speech_omitted_truncated``
    past its bound): no reader may join an utterance's words across a piece it was not shown."""
    omitted = record.setdefault("omitted", {})
    omitted[part["kind"]] = omitted.get(part["kind"], 0) + 1
    if part["kind"] != "message":
        return
    named = record.setdefault("speech_omitted", [])
    if part.get("speech") and "seq" in part:
        if len(named) < _MAX_PARTS:
            named.append({"actor": part["actor"], "key": part["speech"]["key"], "seq": part["seq"],
                          "last_seq": part["last_seq"]})
        else:
            record["speech_omitted_truncated"] = True


def _technical(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    from supervisor.event_observation import merge_spans

    if not items:
        return {}
    counts = Counter(item["label"] for item in items)
    top = counts.most_common(_TOP_LABELS)
    recent = [{key: item[key] for key in ("seq", "actor", "label", "detail") if item.get(key) not in (None, "")}
              for item in items[-_RECENT_TECHNICAL:]]
    out: Dict[str, Any] = {"count": len(items), "labels": [[label, n] for label, n in top], "recent": recent}
    if len(counts) > len(top):
        out["other_kinds"] = len(counts) - len(top)
    if len(items) > len(recent):
        out["recent_omitted"] = len(items) - len(recent)
    runs = [list(span) for span in merge_spans((item["seq"], item["seq"]) for item in items if "seq" in item)]
    if runs:
        out.update({"seqs": runs} if len(runs) <= _MAX_SEQ_RUNS else {"seqs_truncated": True})
    return out


def _fit(record: Dict[str, Any]) -> Dict[str, Any]:
    """Keep the record inside the carrier bound, shedding identity detail before words."""
    def size() -> int:
        return len(json.dumps(record, ensure_ascii=False))

    technical = record.get("technical") or {}
    for shed in (lambda: [part.update(cuts=[], cuts_truncated=True) for part in record["parts"] if part.get("cuts")],
                 lambda: technical.pop("seqs", None) is not None and technical.update(seqs_truncated=True),
                 lambda: technical.update(recent=technical.get("recent", [])[-6:])):
        if size() <= _RECORD_CHARS:
            break
        shed()
    # JSON escaping can exceed the carrier even when code-point previews fit.
    # At most _MAX_PARTS removals; the source remains whole and every removed
    # preview is counted, so the binder never silently drops the entire record.
    while size() > _RECORD_CHARS and record["parts"]:
        _left_out(record, record["parts"].pop())
    return record


# -- the observation record --------------------------------------------------------------

def _persist(ctx: Any, task_id: str, run_id: str, events: List[Any], *, first: Optional[int] = None,
             single: bool = False) -> Dict[str, Any]:
    """Retain the served redacted lines as one task source handle; ``{}`` when it failed."""
    try:
        from ouroboros.artifacts import store_actor_source_bytes, task_id_for_artifacts
        from ouroboros.delegate_custody import custody_root

        if task_id_for_artifacts(ctx) != task_id:
            return {}  # a store not bound to the record's own task publishes no ref
        data = "".join(event.data + "\n" for event in events).encode("utf-8")
        ref = store_actor_source_bytes(
            custody_root(ctx), task_id, category=SOURCE_CATEGORY,
            source_id=_source_id(run_id, first or events[0].seq, events[-1].seq, single=single), data=data, extension="jsonl")
        return {key: ref[key] for key in ("kind", "root", "path", "size", "sha256")}
    except Exception:
        log.warning("delegated activity source for %s could not be retained", run_id, exc_info=True)
        return {}


def _retained_sources(ctx: Any, task_id: str, run_id: str) -> List[Tuple[int, int, Dict[str, Any]]]:
    """Address this run's retained ranges; unrelated source bodies are never read."""
    try:
        from ouroboros.artifacts import task_artifact_dir_path
        from ouroboros.delegate_custody import custody_root

        base = task_artifact_dir_path(custody_root(ctx), task_id)
        directory = base / "source_handles" / SOURCE_CATEGORY
        span, digest = r"-(\d+)-(\d+)", r"-([0-9a-f]{64})\.jsonl"
        plain = re.compile(re.escape(_safe_run(run_id)) + span + digest)
        single = re.compile(hashlib.sha256(run_id.encode()).hexdigest() + span + "-sse" + digest)
        ranges = []
        with os.scandir(directory) as entries:
            for entry in entries:
                match = plain.fullmatch(entry.name) or single.fullmatch(entry.name)
                if match:
                    ranges.append((int(match[1]), int(match[2]), {
                        "kind": "task_source", "root": "artifact_store",
                        "path": f"source_handles/{SOURCE_CATEGORY}/{entry.name}",
                        "size": entry.stat().st_size, "sha256": match[3]}))
        return sorted(ranges, key=lambda item: (item[0], -item[1]))
    except (OSError, ValueError):
        return []


def _record(task_id: str, run_id: str, after: int, through: int, items: List[Dict[str, Any]],
            source: Dict[str, Any], gaps: List[Dict[str, Any]], memo: _RunMemo) -> Dict[str, Any]:
    parts, technical_items, abandoned = _speech(items)
    served = source.get("kind") == "run_events"
    holes = _holes(after, source["read_through"], items) if served else []
    exact = served and not holes
    if exact and memo.speech_whole is None:
        memo.speech_whole = after == 0
    drafts = _settle(parts, abandoned, memo, exact)
    gaps = holes + gaps
    # A draft piece that is only whitespace stays: its seq is read, so a reader joining the utterance across
    # records needs it. Other blank parts carry nothing; no reader shows a blank piece as words.
    parts, left = _bounded([part for part in parts if _words(part) or (part.get("speech") or {}).get("op") == "fragment"])
    record: Dict[str, Any] = {"v": ACTIVITY_VERSION, "task_id": task_id, "run_id": run_id,
                              "after_seq": after, "through_seq": through, "source": source, "parts": parts}
    for part in left:
        _left_out(record, part)
    if abandoned:
        record["speech_abandoned"] = abandoned[:_MAX_PARTS]
        if len(abandoned) > _MAX_PARTS:
            record.setdefault("omitted", {})["speech_abandoned"] = len(abandoned) - _MAX_PARTS
    for key, value in (("technical", _technical(technical_items)), ("gaps", gaps)):
        if value:
            record[key] = value
    if memo.latest_message and not any(part["kind"] == "message" and _words(part) for part in parts):
        # Text-only readers (the Telegram card) keep the run's latest words, marked earlier.
        record["latest_message"] = _recap(memo.latest_message, abandoned)
    record = _fit(record)
    _displayed(drafts[0], record)
    memo.pending, memo.pending_drafts = record, drafts
    return memo.pending


def _recap(message: Dict[str, Any], abandoned: List[Dict[str, Any]]) -> Dict[str, Any]:
    """A message as the run's latest words, keeping its engine facts and an abandon stated since."""
    recap = {key: message[key] for key in ("seq", "actor", "final") if key in message}
    speech = message.get("speech")
    if isinstance(speech, dict):
        gone = any(mark["actor"] == message.get("actor") and mark["key"] == speech.get("key") for mark in abandoned)
        recap["speech"] = {"key": speech.get("key"), "op": "abandoned" if gone else speech.get("op")}
    recap["text"] = truncate_within_limit(message["text"], _RECAP_CHARS)
    return recap


def _commit(memo: _RunMemo, record: Dict[str, Any], shown_through: int) -> Callable[[], None]:
    def commit() -> None:
        memo.shown_through = max(int(memo.shown_through or 0), shown_through)
        messages = [part for part in record["parts"] if part["kind"] == "message" and _words(part)]
        if messages:
            memo.latest_message = _recap(messages[-1], record.get("speech_abandoned") or [])
        elif record.get("latest_message"):
            memo.latest_message = dict(record["latest_message"])
        if memo.pending is record:
            memo.drafts, memo.speech_whole = memo.pending_drafts
            memo.pending = memo.pending_drafts = None
    return commit


def shown_cursor(ctx: Any, task_id: str, run_id: str, after_seq: Optional[int] = None) -> int:
    """Where this process's view of the run's journal ends: what it showed, else the last retained
    range (read again once), else the journal's beginning; ``window_observations`` resumes here too,
    narrowed by its own cursor (``after_seq``), which the body's feed does not have."""
    memo = _memo(task_id, run_id)
    if memo.shown_through is None:
        sources = _retained_sources(ctx, task_id, run_id)
        start = max(sources, key=lambda item: item[1])[0] - 1 if sources else 0
        memo.shown_through = start if after_seq is None or not sources else min(int(after_seq or 0), start)
    return int(memo.shown_through or 0)


def stream_observations(ctx: Any, run_id: str, read: Any, *, after: int, through: Optional[int] = None,
                        gaps: Optional[List[Dict[str, Any]]] = None):
    """Retain one journal read and yield its frame/commit, optionally naming an observed fence and unread gaps."""
    task_id = str(getattr(ctx, "task_id", "") or "")
    memo = _memo(task_id, run_id)
    memo.refused = dict(read.problem) if read.problem is not None and not read.problem["retryable"] else memo.refused
    availability = bool(not read.events and through is None and memo.refused)
    if not read.events and through is None and not (availability and after):
        return
    through = max(read.through_seq, after) if through is None else through
    source: Dict[str, Any] = {"ended": True} if read.ended else {}
    if read.problem is not None:
        source.update(reason=f"stream_error:{read.problem['code']}", retryable=read.problem["retryable"])
    batches = list(_retain_batches(ctx, task_id, run_id, after, read.events)) or [(read.through_seq, [], {})]
    if memo.refused is not None and memo.pending is not None:
        yield from retained_observations(ctx, run_id)
        after = max(after, int(memo.shown_through or 0))
    for i, (end, items, evidence) in enumerate(batches, 1):
        tail = i == len(batches)
        if not tail and end <= after:
            continue
        selected = [item for item in items if item["seq"] > after]
        facts = {"kind": "timeline_window" if availability else "run_events", **evidence,
                 "read_through": end, "events": len(selected)}
        yield from _frames(task_id, run_id, 0 if availability else after, max(through, after) if tail else end,
                           selected, {**facts, **source} if tail else facts, (gaps or []) if tail else [], memo,
                           through if tail and memo.refused and gaps else end)
        if memo.pending is not None:
            return
        after = end


def _exact_event(value: Any, seq: int, run_id: str) -> Optional[Dict[str, Any]]:
    return value if (isinstance(value, dict) and type(value.get("seq")) is int and value["seq"] == seq
                     and value.get("run_id") == run_id) else None


def _retain_batches(ctx: Any, task_id: str, run_id: str, after: int, events: List[Any]):
    """Persist before publication. Ordinary JSON lines stay together; an opaque or multiline payload keeps its SSE id."""
    def opaque_id(event: Any) -> Optional[int]:
        return event.seq if "\n" in event.data or _exact_event(event.value, event.seq, run_id) is None else None

    for opaque, group in groupby(events, key=opaque_id):
        batch = list(group)
        ref = _persist(ctx, task_id, run_id, batch, first=after + 1, single=opaque is not None)
        items = [_event_item(event.seq, _exact_event(event.value, event.seq, run_id)) for event in batch]
        after = batch[-1].seq
        yield after, items, {"ref": ref} if ref else {"retained": False}


def _frames(task_id: str, run_id: str, after: int, through: int, items: List[Dict[str, Any]], source: Dict[str, Any],
            gaps: List[Dict[str, Any]], memo: _RunMemo, shown: int):
    """Split exact coverage at the gap cap: a folded gap would mask carried seqs and replay them at terminal.
    Only the last frame carries the fence/stream facts; an uncommitted frame ends this read."""
    holes = (_holes(after, source["read_through"], items)  # each item adds two holes at most, the end one more
             if source["kind"] == "run_events" and 2 * len(items) >= _MAX_PARTS else [])
    start = end = 0
    for hole in holes[_MAX_PARTS::_MAX_PARTS]:
        cut = hole["after_seq"]
        while end < len(items) and items[end]["seq"] <= cut:
            end += 1
        piece = items[start:end]
        record = _record(task_id, run_id, after, cut, piece, {
            **{key: source[key] for key in ("kind", "ref", "retained") if key in source},
            "read_through": cut, "events": len(piece)}, [], memo)
        yield record, _commit(memo, record, cut)
        if memo.pending is record:
            return
        after, start = cut, end
    items = items[start:]
    record = _record(task_id, run_id, after, through, items,
                     {**source, "events": len(items)} if len(holes) > _MAX_PARTS else source, gaps, memo)
    yield record, _commit(memo, record, shown)


def _retained_events(ctx: Any, task_id: str, run_id: str, first: int, last: int, ref: Dict[str, Any]):
    """Decode verified source framing, or None for a legacy range whose record boundaries cannot be proven."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.delegate_custody import custody_root

    raw = read_actor_source_bytes(custody_root(ctx), task_id, ref)
    # Only LF terminates records (not e.g. U+2028). A writer-stamped SSE source holds exactly one opaque
    # payload and its observed id, ``last``. Never take its identity from an invalid or foreign body.
    single = ref["path"].endswith(f"-sse-{ref['sha256']}.jsonl")
    try:
        text = raw.decode("utf-8").removesuffix("\n")
        rows = [json.loads(line) for line in ([text] if single else text.split("\n"))]
    except ValueError:
        return [(last, None)] if single else None
    if single:
        return [(last, _exact_event(rows[0], last, run_id))]
    previous, events = first - 1, []
    for row in rows:
        seq = row.get("seq") if isinstance(row, dict) else None
        if type(seq) is not int or not previous < seq <= last or row.get("run_id") != run_id:
            return None
        events.append((seq, row))
        previous = seq
    return events if previous == last else None


def _within(spans: List[Tuple[int, int]], first: int, last: int) -> List[Tuple[int, int]]:
    """Intersect sorted disjoint inclusive spans with one source's range."""
    index = bisect_left(spans, (first,))
    if index and spans[index - 1][1] >= first:
        index -= 1
    stop = bisect_left(spans, (last + 1,), lo=index)
    return [(max(lo, first), min(hi, last)) for lo, hi in spans[index:stop]]


def retained_observations(ctx: Any, run_id: str, uncarried: Any = None):
    """Replay locally, without waiting for the engine. ``uncarried`` names uncovered seqs; None uses the local cursor.
    With coverage, a pending retained frame stays the feed's, and a frame the replay answered moves this process's
    cursor with it, so the feed does not offer the same words again. Cache proved holes separately from ambiguous
    legacy ranges; retry read and verification failures."""
    from supervisor.event_observation import merge_spans, minus_spans

    task_id = str(getattr(ctx, "task_id", "") or "")
    memo = _memo(task_id, run_id)
    sources = _retained_sources(ctx, task_id, run_id)
    names = tuple(ref["path"] for _first, _last, ref in sources)
    unserved, ambiguous = memo.unserved[1:] if memo.unserved and memo.unserved[0] == names else ([], [])
    missing = (uncarried(task_id, minus_spans([(first, last) for first, last, _ref in sources], [*unserved, *ambiguous]))
               if uncarried and sources else None)
    record = memo.pending
    if record is not None and (missing is None or not record["source"].get("ref")):
        source = record["source"]
        refused = any(gap.get("retryable") is False for gap in record.get("gaps") or [])
        shown = record["through_seq"] if refused else source.get("read_through", record["through_seq"])
        yield record, _commit(memo, record, shown)
        if memo.pending is record:
            return  # the caller did not commit; never advance past that undelivered frame
    if missing is not None:
        learned = yield from _undelivered(ctx, task_id, run_id, sources, missing, unserved, memo)
        if learned is not None:
            holes, unknown = learned
            memo.unserved = (names, merge_spans([*unserved, *holes]), merge_spans([*ambiguous, *unknown]))
        return
    after = int(memo.shown_through or 0)
    for first, last, ref in sources:
        if last <= after or first > after + 1:
            continue  # Missing ranges stay unshown, never an invented cursor advance.
        events = _retained_events(ctx, task_id, run_id, first, last, ref)
        selected = [_event_item(seq, row) for seq, row in events or [] if seq > after]
        if not selected:
            continue
        yield from _frames(task_id, run_id, after, last, selected,
                           {"kind": "run_events", "read_through": last, "events": len(selected), "ref": ref}, [], memo, last)
        after = int(memo.shown_through or 0)


def _undelivered(ctx: Any, task_id: str, run_id: str, sources: List[Tuple[int, int, Dict[str, Any]]],
                 missing: List[Tuple[int, int]], unserved: List[Tuple[int, int]],
                 shown: Optional[_RunMemo] = None):
    """Replay uncovered seqs under their original refs, with a separate draft/recap view. Cached holes shape slices
    at either edge and inside, never cross carried events or trigger a read alone. Only fully inspected, absent
    seqs become new holes; ambiguous framing is not evidence that the journal skipped a seq. ``shown`` is the
    caller's process memo: a frame the replay answered moves its cursor too (#6098), never the feed's own record."""
    from supervisor.event_observation import activity_spans, merge_spans, minus_spans

    memo, carried, present, ambiguous, unread = _RunMemo(), [], [], [], []
    for first, last, ref in sources:
        # Sources start in order: discard earlier claims and only subtract the overlap with this ref.
        carried = _within(carried, first, carried[-1][1]) if carried else []
        wanted = minus_spans(_within(missing, first, last), carried)
        if not wanted:
            continue
        try:
            events = _retained_events(ctx, task_id, run_id, first, last, ref)
        except (OSError, ValueError):  # no verified bytes now; this range is not proof of a hole
            log.debug("retained activity of %s could not be read", run_id, exc_info=True)
            unread.append((first, last))
            continue
        if events is None:
            ambiguous.append((first, last))
            continue
        present.extend((seq, seq) for seq, _row in events)
        for lo, hi in merge_spans([*wanted, *_within(unserved, first, last)]):
            start = bisect_left(events, (lo,))
            end = bisect_left(events, (hi + 1,), lo=start)
            selected = [_event_item(seq, row) for seq, row in events[start:end]]
            if not selected:
                continue
            view = memo.drafts, memo.speech_whole, memo.latest_message
            if lo - 1 != (memo.shown_through or 0):
                memo.drafts, memo.speech_whole, memo.latest_message = OrderedDict(), False, {}
            for record, commit in _frames(task_id, run_id, lo - 1, hi, selected,
                                          {"kind": "run_events", "read_through": hi, "events": len(selected),
                                           "ref": ref}, [], memo, hi):
                yield record, _emitted(shown, record, commit)
                if memo.pending is record:
                    return None  # the caller did not commit; never advance past that undelivered frame
                carried.extend(activity_spans(record))
            if (memo.shown_through or 0) > hi:
                memo.drafts, memo.speech_whole, memo.latest_message = view
        carried = merge_spans(carried)
    unresolved = minus_spans(missing, [*present, *unread])
    holes = minus_spans(unresolved, ambiguous)
    return holes, minus_spans(unresolved, holes)


def _emitted(shown: Optional[_RunMemo], record: Dict[str, Any], commit: Callable[[], None]) -> Callable[[], None]:
    """The caller's commit plus the process cursor it moves once the frame was emitted (#6098): a replay shows
    words another publisher left, and this process's cursor must say so, or the feed offers them again. It moves
    only after emission and never touches the feed's own record."""
    if shown is None:
        return commit

    def emitted() -> None:
        commit()
        shown.shown_through = max(int(shown.shown_through or 0), int(record["through_seq"]))

    return emitted


def window_observations(ctx: Any, run_id: str, advance: Any, *, after_seq: int):
    """Replay local words before the fallback window. Only the body's feed reads the engine journal, including its
    terminal tail. A refusal names its unread range without promising a later read; no window row owns an exact seq.
    The window commits only after emission."""
    task_id = str(getattr(ctx, "task_id", "") or "")
    memo = _memo(task_id, run_id)
    shown_cursor(ctx, task_id, run_id, after_seq)
    yield from retained_observations(ctx, run_id)
    after, through = shown_cursor(ctx, task_id, run_id, after_seq), int(advance.seq)
    if through <= after:
        return
    rows = [_window_item(row) for row in advance.events]
    problem = memo.refused
    reason = f"stream_error:{problem['code']}" if problem else "stream_not_listed"
    source = {"kind": "timeline_window", "reason": reason, "rows": len(rows),
              **({"retryable": False} if problem else {}),
              **({"rows_omitted": advance.events_omitted} if advance.events_omitted else {})}
    gaps = [{"after_seq": after, "through_seq": through, "reason": reason, "retryable": False}] if problem else []
    record = _record(task_id, run_id, after, through, rows, source, gaps, memo)
    yield record, _commit(memo, record, through)


# -- plain renderings (frame text, Telegram card) ----------------------------------------

def _actor_label(actor: str) -> str:
    return actor.replace("/", " · ") if actor else "executor"


def gap_line(gap: Dict[str, Any], run_id: str) -> str:
    """One unread range, as the frame text and the card state it."""
    span = f"seq {int(gap.get('after_seq', 0)) + 1}–{gap.get('through_seq')}"
    if gap.get("reason") in ("not_served", "unreadable", "not_read"):     # inside a read range (``_holes``)
        return (f"not read whole: {span} ({gap.get('reason')}); an utterance around it may lack words — "
                f"the retained source keeps every line served")
    if gap.get("reason") == "stream_end_before_fence":
        return f"not shown: {span} (stream ended before the observed cursor); coverage unresolved on run {run_id}"
    if gap.get("retryable") is False:  # the engine refused the stream for good
        return (f"not shown: {span} ({gap.get('reason')}); run {run_id}'s journal can no longer be read, "
                f"so no later delegate_wait shows them — the run's result is reported separately")
    if gap.get("final") and gap.get("retryable"):
        return (f"not shown: {span} ({gap.get('reason')}); the engine could not read run {run_id}'s journal — "
                f"another delegate_wait on the run tries again")
    if gap.get("final"):
        return (f"not shown: {span} ({gap.get('reason')}); the wait returned before reading them — "
                f"they remain on run {run_id}'s journal, and another delegate_wait on the run reads them")
    return f"not shown yet: {span} ({gap.get('reason')}); read at the run's next advance or its end"


def _speech_line(part: Dict[str, Any], abandoned: set, chars: int, log: bool) -> str:
    """One message as plain text, its engine facts as a tag. A text-only reader cannot open
    the card's folded answer, so the typed final answer keeps its words here whatever else
    the record or an earlier one said. In the frame ``log`` a complete text whose equal draft
    earlier frames carried prints only the words after it (a card shows the words whole)."""
    actor, text = part.get("actor", ""), part.get("text")
    speech = part.get("speech") if isinstance(part.get("speech"), dict) else {}
    carried = part.get("carried") if log and speech.get("op") == "complete" and not part.get("updated") else None
    if type(carried) is int and carried > 0 and isinstance(text, str):
        cut = text.rfind(_OMISSION) if part.get("truncated") else -1
        rest = text[min(carried, cut if cut >= 0 else len(text)):]
        return (f"{_actor_label(actor)} (continued, complete): {_text(rest, chars)}" if rest
                else f"{_actor_label(actor)} (complete as streamed above)")
    tag = (" (answer)" if part.get("final") else " (updated)" if part.get("updated") else " (abandoned)"
           if speech.get("op") == "fragment" and (actor, speech.get("key")) in abandoned else "")
    return f"{_actor_label(actor)}{tag}: {_text(text, chars)}"


def activity_lines(activity: Dict[str, Any], *, message_chars: int, recap: bool, log: bool = False) -> List[str]:
    """Speech first, then problems, then counts, then gaps — one plain line each."""
    lines: List[str] = []
    parts = [part for part in activity.get("parts") or [] if isinstance(part, dict)]
    abandoned = {(mark.get("actor", ""), mark.get("key")) for mark in activity.get("speech_abandoned") or []
                 if isinstance(mark, dict)}
    for part in parts:
        if part.get("kind") == "message" and _words(part):
            lines.append(_speech_line(part, abandoned, message_chars, log))
    if recap and not lines and isinstance(activity.get("latest_message"), dict):
        earlier = activity["latest_message"]
        speech = earlier.get("speech") if isinstance(earlier.get("speech"), dict) else {}
        facts = ["earlier", *(["abandoned"] if speech.get("op") == "abandoned" else []),
                 *(["answer"] if earlier.get("final") is True else [])]
        lines.append(f"{_actor_label(earlier.get('actor', ''))} ({', '.join(facts)}): {_text(earlier.get('text'), message_chars)}")
    for part in parts:
        if part.get("kind") == "problem":
            label = " ".join(v for v in (_actor_label(part.get("actor", "")), part.get("label", "")) if v)
            lines.append(f"⚠ {label}: {_text(part.get('text'), 300)}")
    if thinking := sum(1 for part in parts if part.get("kind") == "thinking"):
        lines.append(f"thinking ×{thinking} (in the task card's details)")
    technical = activity.get("technical") or {}
    if technical.get("count"):
        kinds = " · ".join(f"{label} ×{n}" for label, n in technical.get("labels") or [])
        lines.append(" · ".join(v for v in (f"{technical['count']} technical events", kinds) if v))
    source = activity.get("source") or {}
    if source.get("provisional"):
        cause = "the exact read failed" if str(source.get("reason", "")).startswith("stream_") else "the exact range was not read"
        lines.append(f"bounded timeline window shown meanwhile ({cause})")
    for gap in activity.get("gaps") or []:
        lines.append(gap_line(gap, str(activity.get("run_id") or "")))
    if source.get("rows_omitted"):
        lines.append(f"+{source['rows_omitted']} earlier timeline rows not shown (bounded window; the run's own timeline has them)")
    return lines


def progress_text(activity: Dict[str, Any]) -> str:
    """The frame text: speech-first, bounded; its end, never cut, names what the preview left out and the retained source."""
    head = f"🛰 delegated run {activity['run_id']} @seq {activity['through_seq']}"
    lines = activity_lines(activity, message_chars=_LINE_MESSAGE_CHARS, recap=False, log=True)
    source = activity.get("source") or {}
    ref = source.get("ref") or {}
    end = f"\nsource: {ref.get('root')}:{ref['path']}" if ref.get("path") else ""
    if omitted := ", ".join(f"{count} {kind}" for kind, count in (activity.get("omitted") or {}).items() if count):
        refused = [fact.get("retryable") for fact in (source, *(activity.get("gaps") or []))]
        where = "they can no longer be read" if False in refused else "not read yet" if True in refused else "on the run's journal"
        end = f"\nnot shown here: {omitted} ({'whole in the source' if end else where})" + end
    text = "\n".join([head, *lines]) if lines or end else f"{head}: " + (
        "journal unavailable; shown words and retained sources are unchanged" if source.get("retryable") is False else "(new session events)")
    return truncate_within_limit(text, _PROGRESS_TEXT_CHARS - len(end)) + end


def card_text(activity: Dict[str, Any], limit: int) -> str:
    """Speech first; reserve the tail for problems, incomplete coverage and counts."""
    parts = [part for part in activity.get("parts") or [] if isinstance(part, dict)]
    speech = "\n".join(activity_lines({**activity, "parts": [p for p in parts if p.get("kind") == "message"],
                                      "technical": {}, "gaps": [], "source": {}}, message_chars=limit, recap=True))
    details = activity_lines({**activity, "parts": [p for p in parts if p.get("kind") != "message"]},
                             message_chars=limit, recap=False)
    omitted = ", ".join(f"{count} {kind}" for kind, count in (activity.get("omitted") or {}).items() if count)
    left_out = [f"Not in this card: {omitted}"] if omitted else []
    tail = "\n".join([*details, *left_out])
    if len(tail) > limit // 2:
        # Many diagnostics also need a compact summary; no category disappears
        # behind the speech preview. Telegram appends the full task reference.
        details = []
        problems = [p for p in parts if p.get("kind") == "problem"]
        if problems:
            details.append(f"⚠ {len(problems)} problems; first: {_text(problems[0].get('text'), 120)}")
        thinking = sum(p.get("kind") == "thinking" for p in parts)
        if thinking:
            details.append(f"thinking ×{thinking} (in the task card's details)")
        technical = activity.get("technical") or {}
        if technical.get("count"):
            details.append(f"{technical['count']} technical events")
        gaps, source = activity.get("gaps") or [], activity.get("source") or {}
        if gaps:
            first = gaps[0]
            details.append(f"not shown: {len(gaps)} unread ranges (first seq {int(first.get('after_seq', 0)) + 1}–{first.get('through_seq')})")
        if source.get("provisional"):
            details.append("Incomplete source: exact range not read; bounded window shown")
        if source.get("rows_omitted"):
            details.append(f"{source['rows_omitted']} earlier timeline rows not shown")
        tail = "\n".join([*details, *left_out])
    preview = truncate_within_limit(speech, max(0, limit - len(tail) - bool(tail)))
    return "\n".join(part for part in (preview, tail) if part)
