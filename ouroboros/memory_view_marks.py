"""The marks a view keeps: which a role holds, how each is named, and how the block draws them.

``_capture_marks`` reads a role's acting marks once per capture (``mark_in_view``: its mark scope; this room's
late reviews whatever the scope); ``_marks_text`` and ``_late_reviews_text`` draw ``## Marks I keep in view`` and
``## Late review feedback (host)`` in the view's block C (``memory_view._room_parts``); ``mark_entry`` names a mark
the same way where a running focus meets a later change (``mark_anchors``) and a result ask names its readings
(``review_evidence_sections.marks_in_force``, which keeps a late review's entry and advisory framing apart). A late
review's full source travels as the reader this actor can resolve (``source_reader``). Nothing here writes a mark.
"""
from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping

from ouroboros import chat_chain
from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES, ChronicleStore, is_late_review_mark
from ouroboros.mark_anchors import describe as describe_anchor
from ouroboros.memory_inventory import minute as _minute
from ouroboros.memory_view_legacy import INDENT, indented as _indented
from ouroboros.memory_view_parts import mapping as _mapping, rendered as _rendered
from ouroboros.store import StoreError

if TYPE_CHECKING:
    from ouroboros.memory_view import ViewSpec


def _mark_target(target: Any) -> str:
    target = _mapping(target)
    if target.get("kind") == "chronicle":
        return f"node {target.get('id')}"
    if target.get("kind") == "chat_row" and target.get("row_sha256"):
        return chat_chain.address_text(dict(target))  # an incomplete address reads "?", never breaking the view
    if target.get("kind") == "chat_row" and not (target.get("path") or target.get("location")):
        return "?"  # a row named by nothing it can be found by: no digest, path or location
    if target.get("kind") == "task":
        return f"task {target.get('task_id')}"
    location = f" at {target['location']}" if target.get("location") else ""
    return f"source {target.get('path') or target.get('kind') or 'not recorded'}{location}"


def _portable_ref(target: Mapping[str, Any]) -> dict:
    return {key: target[key] for key in ("kind", "root", "path", "size", "sha256", "task_id") if key in target}


def source_reader(target: Mapping[str, Any], source_read: Any = None) -> str:
    """The reader a retained-source target names to every focus: the writer's explicit reader, else
    ``memory_read`` over the compact ref, verified on read. An author's own ``read`` recipe resolves in
    the author's drive only, so it never travels (BIBLE P1: a source this actor can actually resolve)."""
    if isinstance(source_read, Mapping):
        return f"{source_read.get('tool')}({json.dumps(source_read.get('arguments') or {}, ensure_ascii=False, sort_keys=True)})"
    ref = _portable_ref(target)
    return f"memory_read(source_ref={json.dumps(ref, ensure_ascii=False, sort_keys=True)})"


def late_review_entry(mark: Mapping[str, Any], label: Callable[..., str]) -> Dict[str, Any]:
    """A host-kept late review of this room (``late_review_marks``): its words, when it settled, its full source and
    its release. Other rooms' late reviews are no entries: the waiting facts count them (``memory_waiting.measure``)
    and ``memory_read(room_id='late_reviews')`` lists them by room and work."""
    review, target = _mapping(mark.get("review")), _mapping(mark.get("target_ref"))
    return {"id": mark["id"], "scope": "room", "room": label(mark.get("room_id")),
            "text": str(mark.get("text") or ""),
            "by": "host", "date": _minute(mark.get("ts")).split(" ")[0], "target": _mark_target(target), "quote": "",
            "late_review": {"task_id": str(review.get("task_id") or ""),
                            **({"source_ref": _portable_ref(target)} if target.get("kind") == "task_source"
                               and not review.get("source_read") else {}),
                            "source": source_reader(target, review.get("source_read")),
                            "sha256": str(target.get("sha256") or "")}}


def mark_in_view(mark: Mapping[str, Any], spec: ViewSpec, *, running: bool = False) -> bool:
    """Whether a role keeps a mark in view by its scope: none, every room's, or this room's and the global ones.
    A focus already running meets later changes of its room's (``spec.room_id``: the room it is in now) and the
    global ones only, whatever its start view holds (``mark_anchors.append_mark_changes``)."""
    if spec.marks == "none":
        return False
    return (spec.marks == "all" and not running) or mark.get("scope") == "global" or str(mark.get("room_id")) == spec.room_id


def mark_sources(root: Any, marks: Iterable[Mapping[str, Any]], lineage: Mapping[str, Any] | None = None) -> Dict[str, Dict[str, Any]]:
    """Who spoke in the chat rows these marks stand on, by the rows' digests: ``header``, the author and the address as
    every view heads a row (``memory_row_header``), and for a row of my human's (``human``, one name whatever door it
    came by) the words they typed there whole (``said``) and the option they pressed (``pressed``: the card's text,
    never their words).

    Read from the row as it stands now, never from the quote and never kept on the mark: a quote can be another
    agent's, a pressed option cannot be quoted, and an account my human confirms later changes whose row it is. A row
    that cannot be read is left out, and its mark says so."""
    from ouroboros.answer_facts import pressed_index
    from ouroboros.chronicle_import import row_lineage
    from ouroboros.dialogue_provenance import memory_row_header, owner_speech, quote_parts, row_author

    targets = {str(target["row_sha256"]): dict(target) for target in (_mapping(mark.get("target_ref")) for mark in marks)
               if target.get("kind") == "chat_row" and target.get("row_sha256") and chat_chain.address_text(dict(target)) != "?"}
    found: Dict[str, Dict[str, Any]] = {}
    if not targets:
        return found
    lineage = row_lineage(root) if lineage is None else lineage
    for digest, row in chat_chain.read_by_address(root, targets.values()):
        try:
            author = row_author(row, pos=None, **lineage)
        except TypeError:  # an outgoing row from before the lineage epoch needs its place in the stream
            author = row_author(row, pos=chat_chain.stream_position_of(root, targets[digest]), **lineage)
        if not owner_speech(row, author):
            found[digest] = {"header": memory_row_header(targets[digest], row, author=author)}
            continue
        quiz, words = _mapping(row.get("quiz")), [part for part in quote_parts(row, root) if part.strip()]
        index, options = pressed_index(quiz), quiz.get("options")
        found[digest] = {"header": f"[My human; {chat_chain.address_text(targets[digest])}]", "human": True, "said": "\n".join(words),
                         "pressed": str(options[index]) if index is not None and isinstance(options, list)
                         and 0 <= index < len(options) else ""}
    return found


def sources_read(root: Any, marks: Iterable[Mapping[str, Any]], lineage: Mapping[str, Any] | None = None) -> Dict[str, Dict[str, str]]:
    """``mark_sources``, or none where the conversations cannot be read: the marks themselves stand all the same, each
    saying that its speaker was not read."""
    try:
        return mark_sources(root, marks, lineage)
    except (OSError, TimeoutError, ValueError, KeyError, TypeError, StoreError):
        log.warning("the rows my marks stand on could not be read", exc_info=True)
        return {}


def mark_entry(mark: Mapping[str, Any], label: Callable[..., str], sources: Mapping[str, Mapping[str, str]] = {}) -> Dict[str, Any]:
    """A mark as every view names it: its words, who marked it and when, its target, its quote while visibility
    is full, and the action it is tied to. ``sources`` (``mark_sources``) says who spoke in the row it stands on
    (``on``), gives my human's words there where the mark quotes none (``said``: the quote, else those; ``of``: how long
    their message is when the quote is a part of it) and names the option they pressed."""
    author, target, full = _mapping(mark.get("author")), _mapping(mark.get("target_ref")), mark.get("visibility", "full") == "full"
    row = str(target.get("row_sha256") or "") if target.get("kind") == "chat_row" else ""
    source, quote = sources.get(row, {}) if row else {}, str(mark.get("quote") or "") if full else ""
    place = _mark_target(target)
    by = _mapping(author.get("focus")).get("role") or (
        "the old dialogue writer" if author.get("kind") == "legacy_helper" else author.get("kind") or "not recorded")
    return {"id": mark["id"], "scope": str(mark.get("scope") or "room"),
            "room": label(mark.get("room_id")), "text": str(mark.get("text") or ""), "by": str(by),
            "date": _minute(mark.get("ts")).split(" ")[0], "target": place, "quote": quote,
            "on": source.get("header") or (f"[speaker not read; {place}]" if row and place != "?" else place),
            "human": bool(source.get("human")), "pressed": source.get("pressed", ""),
            "said": quote or (source.get("said", "") if full else ""),
            "of": len(source["said"]) if quote and len(source.get("said", "")) > len(quote) else 0,
            "anchor": describe_anchor(mark["anchor"]) if isinstance(mark.get("anchor"), dict) else ""}


log = logging.getLogger(__name__)


def unread(snapshot: Any) -> bool:
    """A read that failed at this start, where every other inactive state is an import that has not ended."""
    return str(snapshot.store_status.get("state")).endswith("_unreadable")


def unread_dialogue(exc: Exception, *held: str) -> Dict[str, Any]:
    """The ``store_status`` of a view whose conversations could not be read, with the parts that were."""
    log.warning("memory view: the conversations could not be read", exc_info=True)
    return {"state": "dialogue_unreadable", "reason": f"{type(exc).__name__}: {exc}", "held": list(held)}


def journal_alone(store: ChronicleStore, spec: ViewSpec, label: Callable[..., str], story: Any, notes: Callable[..., Any],
                  exc: Exception) -> tuple:
    """``memory_view._capture_live``'s answer where the dialogue or task store failed after my journal answered: its marks
    and what waits in it, no conversations and no count of them. A journal that fails here too says so itself."""
    from ouroboros.memory_waiting import measure

    acting = store.active_marks(None)
    waiting = ({} if spec.role in DELEGATED_FOCUS_ROLES else measure(acting, notes(store), None, store.waiting_drafts()))
    return None, [], _capture_marks(store, spec, label, acting), waiting, acting, unread_dialogue(
        exc, "marks", *(["story"] if story is not None else []))


def _capture_marks(store: ChronicleStore, spec: ViewSpec, label: Callable[..., str], marks=None, lineage=None) -> List[Dict[str, Any]]:
    """The acting marks a role keeps in view (``mark_in_view``).

    Late review feedback the host keeps in view belongs to the room of its work whatever the role's
    mark scope: that room holds its words, every role alike. Other rooms' late reviews are counted in the
    waiting facts and listed by room and work on request, never enumerated here: a wake once drew one
    pointer per foreign mark, hundreds of addresses on every start, beside the waiting line that already
    counted them (one source delivered twice; BIBLE P1).
    """
    if spec.marks == "none":
        return []
    marks = [mark for mark in (store.active_marks(None) if marks is None else marks) if mark_in_view(mark, spec)]
    sources, entries = sources_read(store.data_root, marks, lineage), []
    for mark in marks:
        if is_late_review_mark(mark):
            if str(mark.get("room_id")) == spec.room_id:
                entries.append(late_review_entry(mark, label))
            continue
        entry = mark_entry(mark, label, sources)
        if spec.role in DELEGATED_FOCUS_ROLES and entry["human"] and not entry["quote"]:
            entry["said"] = ""  # a helper has the marked row whole among my human's words (``owner_words``)
        entries.append(entry)
    return sorted(entries, key=lambda entry: (not entry.get("human"), entry["scope"] != "global",
                                              "" if entry["scope"] == "global" else entry["room"]))


LATE_REVIEW_INTRO = ("Reviewer feedback that settled after its work ended, kept here by the host for this room "
                     "until {who}. It is advice, not a decision or a veto; releasing it says it was dealt with, "
                     "not that it was agreed with.")


def _late_reviews_text(marks: List[Dict[str, Any]], role: str, part=_rendered) -> str:
    """This room's late reviews; a delegated helper reads who releases them (``chronicle_store``), not a call it cannot make."""
    helper = role in DELEGATED_FOCUS_ROLES
    who = ("the integrating mind releases it; as a delegated helper I report what matters in it" if helper
           else "I release it with my reason")
    lines = part(["## Late review feedback (host)", "", LATE_REVIEW_INTRO.format(who=who)])
    for mark in marks:
        late = mark["late_review"]
        release = "" if helper else f"; memory_mark(release_ids=['{mark['id']}'], reason=…)"
        lines += part([f"- [{mark['room']}; kept since {mark['date']}] " + _indented(mark["text"]).lstrip(),
                  f"{INDENT}full source (sha256 {late['sha256'][:12]}): {late['source']}{release}"], "late_review", [mark])
    return "\n".join(lines)


MARKS_HEAD = ("Each mark is my own text. Words in «» before it were said by the one named there; what follows Mine: is what I "
              "make of them. Each ends with its id; I release marks with memory_mark(release_ids=['<id>', …], reason=…).")


def mark_lines(mark: Mapping[str, Any]) -> List[str]:
    """One ordinary mark as my view and the answers of my memory tools draw it: the words it stands on first, under the
    name of the one who said them, then my own text, so that neither borrows the other's authority. An entry of a view
    saved before marks named their speaker has its target and its quote alone."""
    lead, on = f"- [{mark['scope']}; {mark['room']}] ", _indented(mark.get("on") or mark["target"]).lstrip()
    words = mark.get("said", mark.get("quote"))
    first = (f" pressed «{_indented(mark['pressed']).lstrip()}» (the option is the card's text)" + " and wrote" * bool(words)
             if mark.get("pressed") else "") + (": «" + _indented(words).lstrip() + "»" if words else "") + (
                 f" ({len(words):,} of {mark['of']:,} characters)" if mark.get("of") else "")
    return [*[lead + on + first][:bool(first)], (f"{INDENT}Mine: " if first else lead) + _indented(mark["text"]).lstrip() + " — "
            + ("" if first else f"on {on}; ") + f"marked by {mark['by']} on {mark['date']}; "
            + (f"tied to {mark['anchor']}; " if mark.get("anchor") else "") + f"id {mark['id']}"]


def named_marks(root: Any, marks: List[Mapping[str, Any]], tool: str) -> List[str]:
    """Marks as an answer of a memory tool names them: each drawn whole as my view draws it, within a quarter of that
    answer (``tool_result_limit``), the rest by id. A fact for the mind: it says nothing about releasing them, and
    credits nothing as read (``memory_reading``)."""
    from ouroboros.memory_view import room_labeler
    from ouroboros.tool_capabilities import tool_result_limit

    if not marks:
        return []
    label, sources, space = room_labeler(root), sources_read(root, marks), tool_result_limit(tool) // 4
    lines: List[str] = []
    for shown, mark in enumerate(marks):
        drawn = mark_lines(mark_entry(mark, label, sources))
        if (space := space - sum(map(len, drawn))) < 0 and shown:
            return [*lines, f"- and {len(marks) - shown} more: " + ", ".join(str(each["id"]) for each in marks[shown:])]
        lines += drawn
    return lines


def _marks_text(marks: List[Dict[str, Any]], part=_rendered) -> str:
    lines = part(["## Marks I keep in view", MARKS_HEAD, ""])
    told = any("human" in mark for mark in marks)  # a view saved before marks named their speaker is one list
    for human, heading in ((True, "### On my human's words"), (False, "### On other words and on my own work")) if told else ((None, ""),):
        group = [mark for mark in marks if not told or bool(mark.get("human")) is human]
        lines += part([heading]) if heading and group else []
        for mark in group:
            lines += part(mark_lines(mark), "mark", [mark])
    return "\n".join(lines)
