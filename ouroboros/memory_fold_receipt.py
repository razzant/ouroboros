"""What a fold returns to its writer (the gate's telling by kind at a start: ``context_view_facts.start_facts``).

A fold's receipt prints only what the committed record holds or a typed fact the store returned: the outcome, what
the record covers, its own words beside its members' or sources' own words, then what later integrating starts hold
of my story and where the effect is read. It measures nothing of the writer's view, which was captured before the
write. It reads chronicle records by id, one lookup each; it stores nothing and calls no model. Measures only: no
threshold, no verdict, no advice.
"""
from __future__ import annotations

import json
from collections import Counter
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from ouroboros import memory_floor as floor, memory_view as mv

_HELD = ("each telling in place of what it tells at the form their mode and window allow; originals remain readable by "
         "address; this task's own view was captured before this write; memory_read(story=true) shows my story as it "
         "stands now; an integrating start whose gate prices a shortest telling shows it in its facts.")
CLOSE = "Later integrating starts hold my story with this write's effect, " + _HELD
# The latest selection of an account acts, and another can land after any read: one its readback found acting holds
# its effect while it acts; one found superseded, or not read back, claims no effect of its own.
ACTING = "Later integrating starts hold my story with this write's effect while this selection acts, " + _HELD
UNCONFIRMED = ("Later integrating starts hold my story with the effect of the account's selection acting at their "
               "capture, " + _HELD)


UNMARKED = ("written without a verified lead mark: the host could not verify that the request that wrote it carried "
            "the lead instruction (in the tool's schema, or in its entry of my connections map), so this record stays "
            "whole where a marked one would stand as its first sentence, and its opening can stand for it only as an "
            "emergency form")


def unmarked_fact(record: Mapping[str, Any]) -> List[str]:
    """The fact line of a record that can stand as its first sentence (a telling, page, part, note or account) and
    carries no ``metadata.lead_rule`` (``chronicle_lead``). Else none."""
    meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    can = record.get("kind") in ("telling", "page", "part", "note", "account")
    return [UNMARKED] if can and "lead_rule" not in meta else []


def told(record: Optional[Mapping[str, Any]]) -> Mapping[str, Any]:
    """What a record made of my human's words (``metadata.told``: ``memory_coverage.owner_words``); {} for none."""
    return ((record or {}).get("metadata") or {}).get("told") or {}


def told_lines(record: Optional[Mapping[str, Any]]) -> List[str]:
    """My human's messages under a record, from its own fact: how many it quotes whole, names and leaves open, where,
    then each thing its writer could not see otherwise. A message that stays open is the ordinary state, not a debt."""
    fact, spans = told(record), told(record).get("open") or {}
    if not fact:
        return []
    count = sum(span["count"] for span in spans.values())
    lines = [f"my human's messages here: {fact.get('quoted', 0)} quoted whole, {len(fact.get('named') or ())} named as told, "
             f"{count} open in their own words" + "".join(f"; room {room}: {span['count']}, {span['from']} to {span['to']}"
                                                          for room, span in spans.items())]
    if fact.get("unsure"):
        lines.append(f"the list of my human's accounts could not be read, so messenger rows of {fact['unsure']} people's "
                     "messages stay open with them")
    if fact.get("unconfirmed"):
        lines.append(f"rows of people not confirmed as my human's own words, taken as any row is: {fact['unconfirmed']}")
    if fact.get("ignored"):
        lines.append("names that closed nothing: " + "; ".join(f"{name} ({why})" for name, why in fact["ignored"].items()))
    if fact.get("kept"):
        lines.append(f"whole quotes of theirs that stay in view beside this record from what it takes: {len(fact['kept'])}")
    if fact.get("partial"):
        lines.append("messages of theirs whose last quote in view held only a part, now read by address: " + ", ".join(fact["partial"]))
    if count:
        lines.append("a later telling of what became of one closes it wherever it stands: chronicle_write(kind='telling', "
                     f"text=…, told=['{next(iter(spans.values()))['from']}']), without over; the address is an example")
    return lines


def open_messages(root: Any, records: Iterable[Mapping[str, Any]], room: int) -> Tuple[List[str], int]:
    """``(lines, how many more)``: my human's messages open now where these records left them, newest first, each by
    address, size and opening, as many as ``room`` characters of JSON hold. A read that fails never fails the write."""
    from ouroboros import chat_chain, memory_coverage as coverage
    from ouroboros.chronicle_import import row_lineage
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.dialogue_provenance import render_row_text

    spans, found, lines = [item for record in records for item in (told(record).get("open") or {}).items()], {}, []
    try:
        for where, span in spans:
            sealed, lineage = ChronicleStore(root).sealed_row_refs(where), row_lineage(root)
            found.update({address["row_sha256"]: (pos, address, row) for address, row, pos in chat_chain.iter_room_rows(
                root, where, from_addr=span["from"], to_addr=span["to"])
                if address["row_sha256"] not in sealed and coverage.whose(row, pos, lineage) in coverage.STAND})
        for _pos, address, row in sorted(found.values(), key=lambda item: -item[0]):
            text = render_row_text(row, root=root, addressed=True).strip()
            line = f"{chat_chain.format_address(address)} ({len(text)} chars): {text.partition(chr(10))[0][:120]}"
            room -= len(json.dumps(line, ensure_ascii=False)) + 2
            if room < 0:
                break
            lines.append(line)
    except Exception as exc:
        return [f"their openings could not be read back ({type(exc).__name__})"], 0
    return lines, len(found) - len(lines)


def fold_receipt(saved: Optional[Mapping[str, Any]], build: Callable[[], List[str]],
                 close: Callable[[], str] = lambda: CLOSE) -> str:
    """The receipt of a saved write: ``build``'s lines (every read the receipt needs happens inside it), what the
    committed record made of my human's words, its unmarked fact, then ``close()``, asked after ``build``: what later
    starts hold and where the effect is read.
    A receipt that cannot be read back still answers saved, with the record's id."""
    try:
        lines = build()
    except Exception as exc:  # the write is saved: its receipt says so, never an error
        saved = saved or {}
        lines = [f"saved: {saved.get('kind') or 'record'} {saved.get('id')}; the rest of this receipt could not be read "
                 f"back ({type(exc).__name__})"]
    return "\n".join([*lines, *told_lines(saved), *unmarked_fact(saved or {}), close()])


def _n(count: int, noun: str) -> str:
    return f"{count} {noun}{'' if count == 1 else 's'}"


def by_room(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{room} ({n})" for room, n in sorted(counts.items())) or "none"


def _read(store: Any, refs: Iterable[Tuple[str, Optional[str]]]) -> Dict[str, Tuple[Any, ...]]:
    """Each record's room, own words in tokens (at the cited revision where one is named) and lead sentence alone in
    tokens (None without a ``metadata.lead_rule``: no lead sentence can stand for it), read by id, one lookup each
    (never a capture of the whole index), its words as the record reader takes them (``memory_reader._words``: the
    text as corrected, else a decision's or selection's reason), its lead from its own original words, never a
    correction beside them (as the view draws it, ``memory_view._page_label``); ``(None, None, None)`` if not found."""
    from ouroboros.memory_reader import _words

    out: Dict[str, Tuple[Any, ...]] = {}
    for ident, revision in refs:
        record = store.get(ident)
        if record is None:
            out[ident] = (None, None, None)
            continue
        read = store.interpret([record], revision=revision, sources=False)[0]
        marked = "lead_rule" in (record.get("metadata") if isinstance(record.get("metadata"), dict) else {})
        out[ident] = (str(record.get("room_id")), floor.view_tokens(_words(read)),
                      floor.view_tokens(mv.first_sentence(str(read.get("text") or ""))) if marked else None)
    return out


def _own_size(record: Mapping[str, Any], noun: str = "", read: Optional[Mapping[str, Tuple[Any, ...]]] = None) -> str:
    """The record's own words in tokens (as corrected, where corrections changed its text), its lead sentence alone
    where its writer was shown the rule, and its members' or sources' own words ("size not read" for a failed lookup)."""
    text = str(record.get("current_text") or record.get("text") or "")
    meta = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
    parts = [f"the {record.get('kind') or 'record'}'s own words: {floor.view_tokens(text):,} tokens"
             + (" (its text as corrected)" if record.get("corrections") else "")]
    if "lead_rule" in meta and text.strip():
        parts.append(f"its lead sentence alone {floor.view_tokens(mv.first_sentence(text)):,} tokens")
    if read is not None:
        sizes = [tokens for _room, tokens, *_lead in read.values()]
        missing = sum(tokens is None for tokens in sizes)
        whose = _n(len(sizes), noun) + ("'s" if len(sizes) == 1 else "'")
        parts.append(f"its {whose} own words: " + (
            f"{sum(t for t in sizes if t is not None):,} tokens" if len(sizes) > missing else "size not read")
            + (f", {missing} size not read" if missing and len(sizes) > missing else ""))
    return "; ".join(parts)


def _row_words(row: Mapping[str, Any], *, root: Any = None) -> Optional[int]:
    """A read row's own words in tokens as its reader shows them (``dialogue_provenance.render_row_text``, the one
    home of a row's text: a program's note is its body); a row that holds no body at all: its recorded size, else None."""
    from ouroboros.dialogue_provenance import render_row_text

    text = render_row_text(row, root=root)
    if text or "text" in row:  # a row read whole that has no words is zero tokens, not an unread size
        return floor.view_tokens(text)
    return floor.tokens_of(int(row["text_chars"])) if isinstance(row.get("text_chars"), int) else None


def page_lines(record: Mapping[str, Any], rows: Iterable[Any], *, root: Any) -> List[str]:
    """A page: the rows and notes its committed covers hold, by room; the distinct works among the rows read (by
    ``root_task_id or task_id``); its own size beside its rows' own words, from the ``(address, row, position)`` the
    write read (no read of its own; a notes-only page has none)."""
    covers, room, rows = record["covers"], str(record["room_id"]), list(rows)
    room_of = {str(sha): str(r) for r, shas in (covers.get("rooms") or {}).items() for sha in shas}
    shas = [str(sha) for sha in covers["rows"] if not str(sha).startswith("note:")]
    works = {str(row.get("root_task_id") or row.get("task_id")) for _a, row, _p in rows
             if row.get("root_task_id") or row.get("task_id")}
    read = {str(a["row_sha256"]): (None, _row_words(row, root=root)) for a, row, _p in rows} if shas else None
    gist = covers.get("through_gist") or {}
    return [f"this page covers rows by room: {by_room(Counter(room_of.get(sha, room) for sha in shas))}; "
            f"{_n(len(covers.get('note_ids') or ()), 'note')}; {_n(len(works), 'work')} among its rows",
            *([f"{_n(gist['count'], 'row')} of them taken through the gist of their finished work, not as rows read: "
               + ", ".join(f"task {task}" for task in gist.get("task_ids") or ())] if gist.get("count") else []),
            _own_size(record, "row", read)]


def part_lines(store: Any, record: Mapping[str, Any], action: str = "this part folds") -> List[str]:
    """A part: its committed members by their rooms, its size beside theirs, their lead sentences alone and how many of
    the members read carry no lead mark (the record's own two facts, ``_own_size``, for each member); a member not read
    is named as such, never a zero."""
    read = _read(store, [(str(m), None) for m in record["covers"]["member_ids"]])
    rooms = Counter(room or "room not read" for room, _t, _lead in read.values())
    leads = [lead for room, _t, lead in read.values() if room is not None]
    unread = len(read) - len(leads)
    return [f"{action} {_n(len(read), 'record')} by room: {by_room(rooms)}", _own_size(record, "member", read)
            + "; their lead sentences alone: " + (
                f"{sum(lead or 0 for lead in leads):,} tokens" + (f", {unread} size not read" if unread else "")
                + f"; {sum(lead is None for lead in leads)} of {len(leads)}{' read' * bool(unread)} carry no lead mark"
                if leads else "size not read")]


OFFERED = ("This offer takes nothing until the integrating mind accepts it: it seals no row and holds no record, and my "
           "story and every record read as they did. Its room's head moved with it and a wake is told of it; "
           "memory_read(node_id=…) reads it.")


def telling_sizes(store: Any, rows: Iterable[Any], refs: Iterable[Tuple[str, Optional[str]]], *, root: Any) -> Dict[str, int]:
    """The words a telling stands over, in tokens, as the write read them: its rows' own words (``_row_words``) and
    its records' (``_read``, each at the revision taken); ``unsized`` counts those whose size could not be read."""
    sizes = [_row_words(row, root=root) for _address, row, _pos in rows]
    sizes += [tokens for _room, tokens, _lead in _read(store, refs).values()]
    return {"over_tokens": sum(size for size in sizes if size is not None), "unsized": sum(size is None for size in sizes)}


def _left_lines(left: Mapping[str, Any]) -> List[str]:
    """What a telling left where it stood, by reason: counts, first and last address, the holder, the exact reader."""
    lines = []
    for reason, label in (("unread", "not shown to me whole nor read"), ("held", "held by another acting record"),
                          ("running", "running work"), ("not_acting", "not acting"), ("empty", "named nothing")):
        for item in left.get(reason) or ():
            what = (f"{item['kind']} {item['id']}" if item.get("id") else
                    f"{_n(item['count'], item.get('unit', 'row'))} of room {item['room']}" if item.get("count") else
                    f"selector {item.get('selector')}")
            span = f", {item['from']} to {item['to']}" if item.get("from") else ""
            more = "".join(f"; {key}: {item[key]}" for key in ("holder", "why", "reader") if item.get(key))
            lines.append(f"left where it stood ({label}): {what}{span}{more}")
    return lines


def telling_lines(record: Mapping[str, Any]) -> List[str]:
    """A telling, from its committed record alone (``over``, ``cite``, ``metadata.coverage_facts``), so a repeat of the
    write prints the same receipt: what it stands over by room, the works taken through their gist, what it left
    and why with the exact readers, the facts about my human's words under it, and its own words beside the words it
    stands over. Facts only: no verdict and no advice. An offer says first that it takes nothing yet."""
    over, facts = record["over"], (record.get("metadata") or {}).get("coverage_facts") or {}
    rows = {room: sum(not str(ref).startswith("note:") for ref in refs) for room, refs in over["rooms"].items()}
    notes = sum(str(ref).startswith("note:") for refs in over["rooms"].values() for ref in refs)
    held = Counter(str(ref.get("room_id")) for ref in over["tellings"])
    offer = bool((record.get("metadata") or {}).get("candidate"))
    lines = [f"an offer, not yet a telling that acts: put its id {record['id']} in my report; the integrating mind takes "
             "it by a decision (accepted=true) or by naming it in accept of its own telling"] if offer else []
    lines.append(f"this {'offer names' if offer else 'telling stands over'} rows by room: "
                 f"{by_room({room: n for room, n in rows.items() if n})}; {_n(notes, 'note')}; "
                 f"{_n(sum(held.values()), 'record')} by room: {by_room(held)}"
                 + (f"; it cites {_n(len(record['cite']), 'record')} that keep their place" if record.get("cite") else ""))
    gist = over.get("through_gist") or {}
    if gist.get("count"):
        lines.append(f"{_n(gist['count'], 'row')} of them taken through the gist of their finished work, not as rows read: "
                     + ", ".join(f"task {task}" for task in gist.get("task_ids") or ())
                     + "; a work's rows: memory_read(room_id=…, rows=true, task_id=…)")
    lines += _left_lines(over.get("left") or {})
    if facts:
        waiting = facts.get("last_human") or ()
        lines.append(f"marks whose target is under it: {facts.get('marks', 0)} (they stay in view)"
                     + (f"; rooms whose last taken row is my human's with no reply of mine after it: {', '.join(waiting)}"
                        if waiting else ""))
        unsized = facts.get("unsized", 0)
        lines.append(_own_size(record) + f"; the words it stands over: {facts.get('over_tokens', 0):,} tokens"
                     + (f", {unsized} size not read" if unsized else ""))
    return lines


def account_lines(store: Any, record: Mapping[str, Any]) -> List[str]:
    """An account: its frozen sources by their rooms, its size beside theirs."""
    sources = record.get("sources") or ()
    read = _read(store, [(str(src["id"]), src.get("revision")) for src in sources])
    return [f"wrote an account over {_n(len(sources), 'record')} by room: "
            f"{by_room(Counter(str(src.get('room_id')) for src in sources))}; it tells nothing in their place until a "
            "selection shows it", _own_size(record, "source", read)]


def selection_lines(store: Any, selection: Mapping[str, Any], back: Mapping[str, Any]) -> List[str]:
    """A selection, from its one typed readback ``back`` (``state`` acting with ``facts``, superseded with ``acting``,
    or failed with ``error``): no claim about what the account tells unless this selection acts; then its flag before
    and now, what the account tells and what this selection names directly (two counts), and its size beside its
    frozen sources'."""
    account = str(selection["target_id"])
    if back["state"] == "superseded":
        return [f"superseded: selection {back['acting']} acts now, not this one"]
    if back["state"] != "acting":
        return [f"saved: selection {selection['id']}; what the account tells now could not be read back ({back.get('error')})"]
    facts = back["facts"]
    earlier = []
    for each in store.targeting(account, ("selection",)):
        if each["id"] == selection["id"]:
            break
        earlier.append(each)
    before = ("shown" if earlier[-1].get("shown") else "not shown") if earlier else "none"
    head = (f"account {account}: {'no selection before this one' if before == 'none' else 'the one before had it ' + before}; "
            f"this one has it {'shown' if selection.get('shown') is not False else 'not shown'}; it tells "
            f"{_n(len(facts['tells']), 'record')} by room: {by_room(Counter(facts['rooms'].values()))}; this selection "
            f"names {len(facts['named'])} of them directly")
    if selection.get("shown") is False:
        return [head]
    record = store.interpret([store.get(account)], sources=False)[0]
    read = _read(store, [(str(src["id"]), src.get("revision")) for src in record.get("sources") or ()])
    return [head, _own_size(record, "source", read)]


def selection_receipt(store: Any, selection: Mapping[str, Any],
                      readback: Callable[[], Tuple[str, Mapping[str, Any]]]) -> Tuple[str, str]:
    """``(effect, receipt)`` of a saved selection: ``readback`` (the tool's one typed readback and its receipt text)
    and the formatting of both run inside the receipt's guard, so a saved selection never answers as an error. Only
    one the readback found acting closes on this write's effect, while it acts (``ACTING``); one found superseded or
    not read back closes on the account's selection acting at each later capture (``UNCONFIRMED``)."""
    held = {"receipt": f"Selection saved as {selection.get('id')}; its readback could not be read.",
            "close": UNCONFIRMED}

    def build() -> List[str]:
        held["receipt"], back = readback()
        held["close"] = ACTING if back["state"] == "acting" else UNCONFIRMED
        return selection_lines(store, selection, back)
    return fold_receipt(selection, build, lambda: held["close"]), held["receipt"]


def decision_lines(store: Any, decision: Mapping[str, Any]) -> List[str]:
    """A decision's committed outcome from its target's own record and the decisions before it in the log, which is
    what the store's rule checked: its kind, signer and prior status, its status now, and what its record released."""
    from ouroboros.chronicle_store import ChronicleStore, draft_signer

    target = store.get(str(decision["target_id"]))
    earlier = []
    for each in store.targeting(target["id"], ("decision",)):
        if each["id"] == decision["id"]:
            break
        earlier.append(each)
    prior = (("accepted" if earlier[-1].get("accepted") else "rejected") if earlier else
             ChronicleStore.undecided(target))
    kind, ident, by = target["kind"], target["id"], draft_signer(target.get("author"))
    head = f"the {kind} {ident} by {by} (it was {prior})"
    if decision.get("accepted"):
        return [f"accepted: {head} is accepted", *told_lines(target)]
    covers = target.get("covers") if isinstance(target.get("covers"), dict) else {}
    over = target.get("over") if kind == "telling" and isinstance(target.get("over"), dict) else {}
    # A telling keeps what it stands over in ``over`` (rows and notes by ref a room, records by id); a page in ``covers``.
    refs = [ref for held in (over.get("rooms") or {}).values() for ref in held] if over else list(covers.get("rows") or ())
    notes = len([ref for ref in refs if str(ref).startswith("note:")])
    rows = len(refs) - notes
    members = len(covers.get("member_ids") or ())
    records = len(over.get("tellings") or ())
    released = (f"its {_n(members, 'member')} {'is' if members == 1 else 'are'} released" if kind == "part" else
                f"as an offer it took none of the {_n(rows, 'row')}, {_n(notes, 'note')} and {_n(records, 'record')} it named"
                if prior == "candidate" and kind == "telling" else
                f"as a candidate it sealed none of its {_n(rows, 'row')}" if prior == "candidate" else
                f"the {_n(rows, 'row')} and {_n(notes, 'note')} it sealed are released"
                # Released, never "stands again": a record freed here may stand under another holder, be withdrawn
                # itself, or be an account no selection shows.
                + (f", and the {_n(records, 'record')} it stood over {'is' if records == 1 else 'are'} released from it "
                   f"(another holder, or that record's own withdrawal, may still keep it from the top)" if records else ""))
    status = "rejected" if prior in ("draft", "candidate") else "withdrawn"
    return [f"{status}: {head} is {status}; {released}"]
