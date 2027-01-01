"""The marks a view keeps: which a role holds, how each is named, and how the block draws them.

``_capture_marks`` reads a role's acting marks once per capture (``mark_in_view``: its mark scope; this room's
late reviews whatever the scope); ``_marks_text`` and ``_late_reviews_text`` draw ``## Marks I keep in view`` and
``## Late review feedback (host)`` in the view's block C (``memory_view._room_parts``); ``mark_entry`` names a mark
the same way where a running focus meets a later change (``mark_anchors``) and a result ask names its readings
(``review_evidence_sections.marks_in_force``, which keeps a late review's entry and advisory framing apart). A late
review's full source travels as the reader this actor can resolve (``source_reader``). Nothing here writes a mark.
"""
from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, List, Mapping, Optional

from ouroboros import chat_chain
from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES, ChronicleStore, is_late_review_mark
from ouroboros.mark_anchors import describe as describe_anchor
from ouroboros.memory_inventory import minute as _minute
from ouroboros.memory_view_legacy import INDENT, indented as _indented
from ouroboros.memory_view_parts import mapping as _mapping, rendered as _rendered
from ouroboros.recorded_text import display_text, recorded_json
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
        return f"{source_read.get('tool')}({recorded_json(source_read.get('arguments') or {}, sort_keys=True)})"
    ref = _portable_ref(target)
    return f"memory_read(source_ref={recorded_json(ref, sort_keys=True)})"


def late_review_entry(mark: Mapping[str, Any], label: Callable[..., str]) -> Dict[str, Any]:
    """A host-kept late review of this room (``late_review_marks``): its words, when it settled, its full source and
    its release. Other rooms' late reviews are no entries: the waiting facts count them (``memory_waiting.measure``)
    and ``memory_read(room_id='late_reviews')`` lists them by room and work."""
    review, target = _mapping(mark.get("review")), _mapping(mark.get("target_ref"))
    return {"id": mark["id"], "scope": "room", "room": display_text(label(mark.get("room_id"))),
            "text": str(mark.get("text") or ""),
            "by": "host", "date": _minute(mark.get("ts")).split(" ")[0], "target": display_text(_mark_target(target)), "quote": "",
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
    """Who spoke in the chat rows these marks stand on, by the rows' digests, read from each row as it stands now and
    never kept on the mark: a quote can be another agent's, a pressed option cannot be quoted, and an account my human
    confirms later changes whose row it is. ``header`` heads the row as every view does (``memory_row_header``), with
    one name for my human whatever door they came by; ``human`` says the row is theirs; ``parts`` are the texts a quote
    may take as the speaker's own; ``pressed`` is the option they chose, the card's text. A row that cannot be read is
    left out and costs only its own mark its speaker, which that mark says; the marks themselves always stand."""
    from ouroboros.chronicle_import import row_lineage
    from ouroboros.dialogue_provenance import label_under_route, memory_row_header, owner_speech, quote_parts, row_author, transport_facts

    targets = {str(target["row_sha256"]): dict(target) for target in (_mapping(mark.get("target_ref")) for mark in marks)
               if target.get("kind") == "chat_row" and target.get("row_sha256") and chat_chain.address_text(dict(target)) != "?"}
    found: Dict[str, Dict[str, Any]] = {}
    if not targets:
        return found
    try:
        lineage = row_lineage(root) if lineage is None else lineage
        rows = _target_rows(root, targets)
    except Exception:
        log.warning("the rows my marks stand on could not be read", exc_info=True)
        return found
    places = _row_places(root, rows, targets, lineage)
    for digest, row in rows.items():
        try:
            author = row_author(row, pos=places.get(digest), **lineage)
            human = owner_speech(row, author)
            route = transport_facts(_mapping(row.get("transport")))  # its ids are the address's to tell, not the name's
            label = label_under_route(row, author, route) if route else str(author.get("label") or "")
            if not human and label.casefold().startswith("my human"):  # a name anybody can give themselves outside
                label = f"someone named {label!r}"
            author = {**author, "label": _my_human(label, row) if human else label}
            found[digest] = {"header": memory_row_header(targets[digest], row, author=author), "human": human,
                             "parts": [part for part in quote_parts(row, root) if part.strip()],
                             "pressed": _pressed(row, root) if human else ""}
        except Exception:
            log.warning("the row of a mark could not be named", exc_info=True)
    return found


def _target_rows(root: Any, targets: Mapping[str, Mapping[str, Any]]) -> Dict[str, Mapping[str, Any]]:
    """The rows at these addresses, read together; where one of them breaks that read, each by itself."""
    try:
        return dict(chat_chain.read_by_address(root, targets.values()))
    except (ValueError, StoreError):  # a malformed digest, or one row of a history still being imported
        rows = {}
        for digest, target in targets.items():
            try:
                row = chat_chain.resolve_row(root, dict(target))[0]
            except (ValueError, StoreError):
                continue
            if row is not None:
                rows[digest] = row
        return rows


def _row_places(root: Any, rows: Mapping[str, Mapping[str, Any]], targets: Mapping[str, Mapping[str, Any]],
                lineage: Mapping[str, Any]) -> Dict[str, Optional[int]]:
    """The stream positions of the rows whose place says whose they are (``named_by_place``), with the results of the
    tasks behind those from before the lineage epoch read at once (``warm_lineage``). A place that cannot be read costs
    only its own row its name; a result that breaks the common read leaves each task to its own."""
    from ouroboros.dialogue_provenance import named_by_place, warm_lineage

    places: Dict[str, Optional[int]] = {}
    for digest, row in rows.items():
        try:
            if lineage.get("lineage_epoch") is not None and named_by_place(row):
                places[digest] = chat_chain.stream_position_of(root, targets[digest])
        except Exception:
            log.warning("the place of a mark's row could not be read", exc_info=True)
    try:
        warm_lineage(lineage, ((rows[digest], pos) for digest, pos in places.items()))
    except Exception:
        log.warning("the tasks behind the rows of my marks could not be read together", exc_info=True)
    return places


def _my_human(label: str, row: Mapping[str, Any]) -> str:
    """``My human``, with what the row's own label adds: an outside account, a route, a sender not recorded."""
    if row.get("type") == "quiz_closed":
        return "My human, closing a question"
    for own in ("my human: ", "Owner", "User"):  # the names their doors are recorded under (``row_author``)
        if label.startswith(own):
            rest = label.removeprefix(own)
            return "My human" + (": " + rest if own.endswith(" ") else rest)
    return f"My human: {label}"


def _pressed(row: Mapping[str, Any], root: Any) -> str:
    """The option my human pressed in this row, on a question or a card that lives on; "" for none recorded."""
    from ouroboros.answer_facts import living_card_input, pressed_index
    from ouroboros.owner_words import answered_card_source

    if living := living_card_input(row, root):
        return str(_mapping(living.get("reply_to")).get("pressed_label") or "")
    if row.get("type") != "quiz_answer" and not row.get("late_answer"):
        return ""
    quiz = _mapping(answered_card_source(row, root)[0])
    index, options = pressed_index(quiz), quiz.get("options")
    return str(options[index]) if index is not None and isinstance(options, list) and 0 <= index < len(options) else ""


def mark_entry(mark: Mapping[str, Any], label: Callable[..., str], sources: Mapping[str, Mapping[str, Any]] = {}) -> Dict[str, Any]:
    """A mark as every view names it: its words, who marked it and when, its target, its quote while visibility
    is full, and the action it is tied to. ``sources`` (``mark_sources``) says who spoke in the row it stands on
    (``on``), what they pressed there and how long the text is that the quote is a part of (``of``). Words of theirs
    that I did not quote are never brought here: the address reads them."""
    author, target, full = _mapping(mark.get("author")), _mapping(mark.get("target_ref")), mark.get("visibility", "full") == "full"
    row, quote = str(target.get("row_sha256") or "") if target.get("kind") == "chat_row" else "", str(mark.get("quote") or "") if full else ""
    source, place = sources.get(row, {}) if row else {}, _mark_target(target)
    holds = next((part for part in source.get("parts", ()) if quote and quote in part), "")
    place, shown = display_text(place), display_text(quote)
    foreign = bool(source and quote and not holds)  # a thread recorded with the row: words of someone it does not name
    by = _mapping(author.get("focus")).get("role") or (
        "the old dialogue writer" if author.get("kind") == "legacy_helper" else author.get("kind") or "not recorded")
    return {"id": mark["id"], "scope": str(mark.get("scope") or "room"),
            "room": display_text(label(mark.get("room_id"))), "text": str(mark.get("text") or ""), "by": str(by),
            "date": _minute(mark.get("ts")).split(" ")[0], "target": place, "quote": shown,
            **({"quote_chars": len(quote)} if shown != quote else {}),
            "on": (f"[recorded with {place}, speaker not named]" if foreign else source.get("header")
                   or (f"[speaker not read; {place}]" if row and place != "?" else place)),
            "human": bool(source.get("human")) and not foreign, "of": len(holds) if len(holds) > len(quote) else 0,
            "pressed": display_text(source.get("pressed", "")) if full and not foreign else "", "wrote": bool(source.get("parts")),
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
    return None, [], _capture_marks(store, spec, label, acting, sources={}), waiting, acting, unread_dialogue(
        exc, "marks", *(["story"] if story is not None else []))


def name_alone(spec: ViewSpec, label: Callable[..., str]) -> str:
    """The name that is all a helper's view holds of its room, where it draws neither that room nor my other
    conversations (a declared request's). "" for every other view, and where no inbound row names the room: then only
    its own rows can, and its marks print that name."""
    if spec.role not in DELEGATED_FOCUS_ROLES or spec.other_conversations or spec.draws_room or spec.room_id is None:
        return ""
    name = label(spec.room_id)
    return "" if name.startswith("Unknown room") else name


def marks_alone(store: ChronicleStore, root: Any, spec: ViewSpec, label: Callable[..., str],
                lineage: Mapping[str, Any]) -> Optional[tuple]:
    """``memory_view._capture_live``'s answer for a helper's view that holds its room by ``name_alone``: its marks, and the
    room by id and name. No row, note or count of that room is read for it (a Project's rows are read for my human's words
    alone, ``owner_words``), nor which rows are closed there (``memory_inventory.view_capture_args``), and where that room
    names a chat, a dialogue that cannot be read still says so (``StoreError``). ``None`` for every other view."""
    if not (name := name_alone(spec, label)):
        return None
    from ouroboros import dialogue_store
    from ouroboros.chronicle_import import legacy_frontier
    from ouroboros.dialogue_positions import position_window

    # Check exactly the suffix open_room_rows would read. An older unimported segment may precede it.
    start = legacy_frontier(store).get("pos")
    if type(start) is not int:
        return None
    if str(spec.room_id).lstrip("-").isdigit():  # a room that names no chat has no rows (``_room_entries``)
        lower, upper = position_window(root, start)
        dialogue_store.require_imported(root, "chat", lower=lower, upper=upper)
    acting = store.active_marks(None) if spec.marks != "none" else None
    return ({"room_id": str(spec.room_id), "label": name, "lane1": []}, [],
            _capture_marks(store, spec, label, acting, lineage), {}, acting, {})


def _capture_marks(store: ChronicleStore, spec: ViewSpec, label: Callable[..., str], marks=None, lineage=None,
                   sources=None) -> List[Dict[str, Any]]:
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
    sources, entries = mark_sources(store.data_root, marks, lineage) if sources is None else sources, []
    for mark in marks:
        if is_late_review_mark(mark):
            if str(mark.get("room_id")) == spec.room_id:
                entries.append(late_review_entry(mark, label))
            continue
        entries.append(mark_entry(mark, label, sources))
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


MARKS_HEAD = ("Each mark is my own text. Quoted words before it were said by the one named there; what follows Mine: is what I "
              "make of them. Each ends with its id; I release marks with memory_mark(release_ids=['<id>', …], reason=…).")


def said_there(mark: Mapping[str, Any]) -> str:
    """What stands before my own text: the option my human pressed, the words I quoted and how much of the message
    they are. "" for a mark that quotes nothing. Straight quotation marks: «…» is how a finished work's own summary is
    drawn, and a copy of one counts as that work read (``memory_reading``)."""
    quote, pressed = str(mark.get("quote") or ""), str(mark.get("pressed") or "")
    beside = " and wrote" if quote else " and wrote words beside it, not quoted" if mark.get("wrote") else ""
    return ((f' pressed "{_indented(pressed).lstrip()}" (the option is the card\'s text){beside}' if pressed else "")
            + (f': "{_indented(quote).lstrip()}"' if quote else "")
            + (f" ({mark.get('quote_chars', len(quote)):,} of {mark['of']:,} characters)" if mark.get("of") else ""))


def mark_lines(mark: Mapping[str, Any]) -> List[str]:
    """One ordinary mark as my view and the answers of my memory tools draw it: the words it stands on first, under the
    name of the one who said them, then my own text, so that neither borrows the other's authority. An entry of a view
    saved before marks named their speaker has its target and its quote alone."""
    lead, on, first = f"- [{mark['scope']}; {mark['room']}] ", _indented(mark.get("on") or mark["target"]).lstrip(), said_there(mark)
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
    label, sources, space = room_labeler(root), mark_sources(root, marks), tool_result_limit(tool) // 4
    lines: List[str] = []
    for shown, mark in enumerate(marks):
        drawn = mark_lines(mark_entry(mark, label, sources))
        if (space := space - sum(map(len, drawn))) < 0:
            return [*lines, f"- {len(marks) - shown} more, whole in my view, by id: " + ", ".join(str(each["id"]) for each in marks[shown:])]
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
