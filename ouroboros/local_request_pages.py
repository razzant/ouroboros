"""A local server's paged request: the room's closed pages of the record as user messages of their own, the turn's
changing rest in its last user message (``llm_messages.project_local_system_prefix`` with ``layered``).

llama.cpp (and Ollama, which runs it for a GGUF) restores a hybrid model's state only from checkpoints it took where a
user message starts: unconditionally at the last one, at earlier ones no closer than ``--checkpoint-min-step``. With
the whole changing system text in one notice opening the task, and the host's rows and the clock line after it as
messages of their own, the next turn took only the system message from the cache and read the rest again (9-11
thousand tokens early in an hour, 25-32 thousand at its end on a 9B). Here the notice is cut where the room's closed
pages end (``memory_view_parts.RoomLines``, declared on C's head, ``section_floor.room_pages``): the first message
holds the notice header and everything up to the first page's end, each later page a message of its own, and the
last message the rest of C, the one end line, the person's words that opened the turn and the host's rows glued after
them (``TURN_SEPARATOR``), so in the first round the last user message is the one whose start the next turn shares.

The model reads the same bytes of C, the same words and rows in the same order: only frames are added (each page's
continuation header, the turn's, and a label over an open remainder of the conversation), and a reader joins the
pieces back into C by the insertion fact (``notice_pieces``), never by reading frames out of text. Only host rows are
glued: a row of the owner's or a principal's words, a citation, a list or any other row stops the glue and keeps its
own place. Pure: nothing canonical is changed."""
from __future__ import annotations

import hashlib
from collections import deque
from contextlib import contextmanager
from typing import Any, Dict, List, Mapping, Optional, Tuple

PAGE_HEAD = "[SYSTEM NOTICE continues: this room's record]\n\n"
TURN_HEAD = "[SYSTEM NOTICE continues: this turn]\n\n"
OPEN_LABEL = "### Open conversation (continued)\n"
# Size recovery's model-free step for a refused paged copy (``loop_model_call``): the same view as one notice, before
# any memory is changed; its retry, an automatic pass, takes no pages (``pages_allowed``).
ONE_NOTICE_STEP = "one_notice"
_PAGED: deque = deque(maxlen=64)  # the raw digests of the last paged candidates this process prepared
_ONE_NOTICE_TURNS: deque = deque(maxlen=64)  # the turns and routes a local one notice reached (``note_sent_form``)


def _turn(context: Any) -> str:
    """The turn and route a physical attempt belongs to: its round's id less the round (``exec_<id>:round:<n>``) and
    its route (``route_fp``: provider, address, model), else "": each server a turn reaches keeps its own form."""
    turn = str(getattr(context, "round_id", "") or "").rpartition(":round:")[0]
    return f"{turn}|{getattr(context, 'route_fp', '') or ''}" if turn else ""


def note_sent_form(request: Any) -> None:
    """Remember the turn and route of a request to a local server that went as its one notice and reached it
    (``reached_form``): the rest of that turn keeps the form on that route (``pages_allowed``), so a later round never
    leaves the cache the one notice filled for pages its input fits again (after a size recovery's pass, a fold, a
    recount). A turn changes form at most once on a route, from pages to the one notice; the next turn pages again.
    The memory is this process's: a worker that takes the turn over mid-way, or 64 later such turns in the process,
    lets the turn page once more, and its server reads what follows its first user message again."""
    notice = (getattr(request, "sealed_layout", None) or {}).get("local_notice")
    turn = _turn(getattr(request, "physical_context", None))
    if (isinstance(notice, Mapping) and "pieces" not in notice and notice.get("message") == 1  # a cloud copy's stands later
            and turn and turn not in _ONE_NOTICE_TURNS):
        _ONE_NOTICE_TURNS.append(turn)


@contextmanager
def reached_form(request: Any):
    """Around one physical attempt (``llm_attempt._execute_candidate``): a send its server got, an answer or a failure
    the ledger did not prove unsent, notes its form (``note_sent_form``); one refused before the transport (in the
    model's queue, by the attempt limit, at its admission: ``released``) leaves the turn's form as it was."""
    try:
        yield
    except BaseException as exc:
        from ouroboros.usage_accounting import POSITIVE_PHYSICAL_ATTEMPT_STATES, physical_attempt_capture_from_exception

        if getattr(physical_attempt_capture_from_exception(exc), "state", "") in POSITIVE_PHYSICAL_ATTEMPT_STATES:
            note_sent_form(request)
        raise
    note_sent_form(request)


def note_paged(digest: str) -> None:
    """Remember a prepared paged candidate by its raw digest (``llm_attempt._attempt_request``)."""
    _PAGED.append(digest)


def paged_capture(capture: Any) -> bool:
    """Whether the candidate a size refusal names (a capture or a pre-dispatch refusal's facts) was a paged copy this
    process prepared."""
    digest = getattr(capture, "candidate_raw_sha256", None)
    return bool(digest) and digest in _PAGED


def pages_allowed(strict: bool) -> bool:
    """Whether a send may take the paged form at all: its route's template takes several user turns (a strict one
    is known before the copy is made: ``local_role_order.alternating_route``), it is no size recovery's retry (an
    automatic pass: the one notice is the first smaller copy, before any memory is changed) and no Max asked back
    from a temporary Low (the call's predicate names its work's room, ``loop_routes._FirstContactHint.start_room``):
    that send's seam keeps the work's room beside the whole reply (``max_unfit``) by the final copy's count, which
    the paged choice cannot know before the copy is built, and its view changes from Low's, so the cache has little
    to give it; it goes as its one notice, as it did before the pages, and the frames never keep it out. Nor does a
    turn whose one notice already reached this route (``note_sent_form``). An explicit ordinary ``LegacyResumeSend``
    can start with one notice in alternating order on local ``/v1`` or native Ollama without a Go template, even
    without a live verdict: the sole send neither retries nor teaches that order. A final letter or a timeout repeat
    does not get that preference; its existing gates choose the form, and a letter's refusal has its own plain
    request (``loop_llm_call``)."""
    from ouroboros.usage_accounting import current_physical_attempt_context, current_physical_attempt_predicate

    context = current_physical_attempt_context()
    asked = getattr(current_physical_attempt_predicate(), "start_room", None)
    return not (strict or getattr(context, "automatic_pass_used", False) or (
        callable(asked) and getattr(context, "rendered_mode", "") == "max" and asked() is not None)
        or (turn := _turn(context)) and turn in _ONE_NOTICE_TURNS)


def paged_route_system(target: Dict[str, Any], messages: List[Dict[str, Any]], tools: Any,
                       max_tokens: int) -> List[Dict[str, Any]]:
    """``llm_openai_compatible.project_route_system`` for a send: a local server's paged form where the send may take
    it (``pages_allowed``: no strict template, no size recovery's retry) and the admission's own check passes it
    (``llm_attempt.pages_fit``), else the one notice."""
    from ouroboros.llm_attempt import pages_fit
    from ouroboros.llm_openai_compatible import local_server_route, project_route_system
    from ouroboros.local_role_order import alternating_route

    if not local_server_route(target) or not pages_allowed(alternating_route(target, "/v1")):
        return project_route_system(target, messages)
    paged = project_route_system(target, messages, layered=True)
    if "pieces" in ((target.get("wire_layout") or {}).get("notice") or {}) and not pages_fit(
            target, {"messages": paged, "tools": tools or [], "max_tokens": max_tokens}):
        return project_route_system(target, messages)
    return paged


def one_notice_of(failed: Any, request: Any) -> bool:
    """Whether ``request`` takes the one notice where ``failed`` was a paged copy (``paged_capture``): the same view
    without its frames, the smaller copy of size recovery's own comparison in the refusal's round (whatever its first
    step, the same view at the reply's reserve included; ``context_anchor.retry_smaller`` with ``one_notice``) though
    its host rows, no longer sharing the turn's message, may make it the larger in bytes. No other comparison (an
    exhausted reply's, say) asks it."""
    layout = getattr(request, "sealed_layout", None) or {}
    return paged_capture(failed) and "pieces" not in (layout.get("local_notice") or {})


def page_cuts(body: str, pages: Any) -> Optional[Tuple[List[Tuple[int, int]], bool]]:
    """The ranges of ``body`` (C after its head and blank line, where the room starts) each message carries, and
    whether rows of the conversation follow the last closed page, from the head declaration's ``pages``; None unless
    they still describe ``body``: the room's length and digest match, the ends rise inside the room and a newline
    stands at each (it joins two messages' pieces and belongs to neither). An end behind blank text is passed over:
    a template trims a message's text, and a person's row may end in spaces it would drop."""
    if not isinstance(pages, Mapping):
        return None
    chars, ends, lane = pages.get("room_chars"), pages.get("ends"), pages.get("lane_end")
    if (type(chars) is not int or not 0 < chars <= len(body) or not isinstance(ends, list) or not ends
            or not all(type(end) is int for end in ends) or type(lane) is not int
            or hashlib.sha256(body[:chars].encode("utf-8")).hexdigest() != pages.get("room_sha256")):
        return None
    if any(not low < high for low, high in zip([0, *ends], ends)) or not ends[-1] <= lane < chars or any(
            body[end] != "\n" for end in ends):
        return None
    ends = [end for end in ends if not body[end - 1].isspace()]
    if not ends:
        return None
    starts = [0, *(end + 1 for end in ends)]
    return list(zip(starts, [*ends, len(body)])), lane > ends[-1]


def gluable(row: Any) -> bool:
    """A host row the turn's last message takes after the person's words: a user row of plain text typed at
    production as one of the host's own state facts of a turn's opening (what its tools leave out and load, its round
    facts, its peers, its held quote handles, its skills, its clock line) and still bound to that text
    (``host_row_intact``: a type an older merge left over other words proves nothing). Anything else, the owner's, a
    principal's, a peer's or a place's words included (those come typed or untyped), a cited source, a returned
    work's facts or the room's program history, stops the glue and keeps its place."""
    from ouroboros.capability_breakage import CHANGE_KIND, START_KIND
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, QUOTE_HANDLES_KIND, host_row_intact
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
    from ouroboros.peer_roster import ROSTER_SNAPSHOT_NAME, ROSTER_UPDATE_NAME
    from ouroboros.send_clock import CLOCK_ROW_NAME
    from ouroboros.skill_context_snapshot import SNAPSHOT_KIND

    kinds = (START_KIND, CHANGE_KIND, "tool_manifest", CONTEXT_FACTS_NAME, ROSTER_SNAPSHOT_NAME, ROSTER_UPDATE_NAME,
             QUOTE_HANDLES_KIND, SNAPSHOT_KIND, CLOCK_ROW_NAME)
    return (isinstance(row, dict) and row.get("role") == "user" and row.get(HOST_CONTEXT_KIND_KEY) in kinds
            and host_row_intact(row) and not any(key in row for key in ("name", "images", "tool_calls")))


def paged_rows(lead: str, body: str, end: str, pages: Any, first: Any, rest: List[Any]
               ) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, Any], int]]:
    """``(rows, fact, taken)``: the user messages that replace the task's first row and the ``taken`` host rows of
    ``rest`` glued to it, and the insertion fact, or None when the request takes the one notice: no closed page, pages that no longer describe C,
    or a first row that is not the person's plain text. ``lead`` is the notice's header naming ``end``; ``rest`` the
    rows after ``first``. The fact keeps the one notice's keys for the last message (``message``, ``part``,
    ``chars``, ``end``) and says where each piece of C stands (``pieces``: message, start, end), where the person's
    words and each glued row stand in the last message's text (``glued``), and whether that message ends the
    projection, so the clock line joins it (``joined_tail``, ``send_clock``)."""
    from ouroboros.llm_messages import TURN_SEPARATOR, _joined

    cut = page_cuts(body, pages)
    if cut is None or not isinstance(first, dict) or first.get("role") != "user" or not isinstance(
            first.get("content"), str):
        return None
    ranges, open_tail = cut
    heads = [lead, *([PAGE_HEAD] * (len(ranges) - 2)), TURN_HEAD + (OPEN_LABEL if open_tail else "")]
    rows: List[Dict[str, Any]] = [{"role": "user", "content": head + body[low:high]}
                                  for head, (low, high) in zip(heads[:-1], ranges[:-1])]
    notice = heads[-1] + body[ranges[-1][0]:] + "\n" + end
    last = {**first, "content": notice + "\n\n" + first["content"]}
    glued = [[len(notice) + 2, len(last["content"])]]
    taken = 0
    for row in rest:
        joined = _joined(last, row) if gluable(row) else None
        if joined is None:
            break
        glued.append([len(last["content"]) + len(TURN_SEPARATOR), len(joined["content"])])
        last, taken = joined, taken + 1
    pieces = [[index + 1, len(head), len(head) + high - low] for index, (head, (low, high)) in
              enumerate(zip(heads, ranges))]
    fact = {"message": len(ranges), "part": "lead", "chars": len(notice), "end": end, "pieces": pieces,
            "glued": glued, "joined_tail": taken == len(rest)}
    return [*rows, last], fact, taken


def one_notice_rows(rows: List[Any], notice: Any) -> Optional[Tuple[List[Dict[str, Any]], Dict[str, Any]]]:
    """``(rows, fact)``: a paged copy's rows as the one notice's copy of the same source (``project_local_system_prefix``
    without ``layered``): C's pieces in one notice under the same end line, opening the person's words, each glued row
    a row of its own again, every row after the turn's message as it is; None where the fact and the rows disagree.
    The other form of a paged send a strict template takes (``send_clock.alternating_form``, ``local_role_order``)."""
    from ouroboros.llm_messages import local_notice

    found = notice_pieces(rows, notice) if isinstance(notice, Mapping) and "pieces" in notice else None
    if found is None or found["task"] is None:
        return None
    last, texts = notice["message"], {index: _opening(rows[index]) for index, _start, _stop in found["pieces"]}
    body, spans = "\n".join(texts[index][start:stop] for index, start, stop in found["pieces"]), found["glued"]
    one = local_notice(body, notice["end"])
    opened = {"role": "user", "content": one + "\n\n" + texts[last][spans[0][0]:spans[0][1]]}
    glued = [{"role": "user", "content": texts[last][start:stop]} for start, stop in spans[1:]]
    return ([rows[0], opened, *glued, *rows[last + 1:]],
            {"message": 1, "part": "lead", "chars": len(one), "end": notice["end"]})


def _opening(row: Any) -> Optional[str]:
    """A user row's opening text: its string, or its first part's when that part is text."""
    content = row.get("content") if isinstance(row, dict) and row.get("role") == "user" else None
    first = content[0] if isinstance(content, list) and content and isinstance(content[0], dict) else None
    return content if isinstance(content, str) else first.get("text") if first and first.get("type") == "text" else None


def notice_pieces(messages: List[Any], notice: Any) -> Optional[Dict[str, Any]]:
    """Where a local send's notice put C after its head and the person's words, read from its insertion fact
    ``notice`` (``llm_messages.project_local_system_prefix``) and checked against each message's frame, never found in
    text: ``pieces`` (message index, start, end of each piece of C in that message's opening text; they join by one
    newline), ``task`` (message index and start of the words that opened the turn, or None for a notice of its own)
    and ``glued`` (the paged form's spans of those words and each glued row in the last message's text). One notice
    (``message``, ``chars``, ``end``) is one piece; None where the fact and the messages disagree."""
    from ouroboros.llm_messages import local_notice_body, local_notice_head

    def text(index: Any) -> Optional[str]:
        return _opening(messages[index]) if type(index) is int and 0 < index < len(messages) else None

    if not isinstance(notice, Mapping):
        return None
    if "pieces" not in notice:
        bounds = local_notice_body(text(notice.get("message")), notice)
        if bounds is None:
            return None
        task = None if notice.get("part") == "alone" else (notice["message"], notice["chars"] + 2)
        return {"pieces": [(notice["message"], *bounds)], "task": task, "glued": []}
    pieces, end, last = notice["pieces"], notice.get("end"), notice.get("message")
    for index, (message, start, stop) in enumerate(pieces):
        opening = text(message)
        frames = ((local_notice_head(end),) if index == 0 else (TURN_HEAD, TURN_HEAD + OPEN_LABEL)
                  if index == len(pieces) - 1 else (PAGE_HEAD,))
        if (opening is None or not start <= stop <= len(opening) or opening[:start] not in frames
                or message == last and opening[stop:stop + len(end) + 1] != "\n" + end):
            return None
    return {"pieces": [tuple(piece) for piece in pieces], "task": (last, notice["glued"][0][0]),
            "glued": [tuple(span) for span in notice["glued"]]}
