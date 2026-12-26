"""Memory tools over the chronicle: ``chronicle_write``, ``memory_read``, ``memory_mark``.

The mind writes its own records; the host signs them (``focus_signature``), expands
what a page covers, stamps its tasks and checks its quotes (``tools.chronicle_coverage``).
A refusal names the current revision or room head and the conflicting ids, never
their text. What each kind is and claims: ``chronicle_store``.

``memory_read`` of an account names its writer, the source versions behind it and what
changed in them since. A selection's receipt counts the teller relations read after it.

A delegated child or nanny is not the integrating mind: the host signs its
page or part as a helper's draft carrying its own focus, which acts at once until
the mind's ``decision``; its note, correction, decision, account or selection is
refused ``not_integrator`` before anything is read or written, and so is its part
over records other than legacy sections and its own drafts.

One read floor binds every writer of every kind, and one filter for my human's messages
behind it (``memory_coverage``): a page leaves the rest open and names it with exact readers;
a part, an account and a shown selection are refused ``not_read`` with the readers when they
name a record their author has not read. Hiding an account and every withdrawal need no re-read.

A ``telling`` stands in place of what it retells, rows of any rooms and earlier records
alike: ``tools.chronicle_telling`` says what it takes and when it is an offer.

``memory_read`` answers in text, one header line per record or row, and never
JSON. Every mode bounds itself at the source to ``tool_result_limit`` and names
its continuation on the second line (``next_after_seq``, ``next: from=…`` or
``next_start``); a single record or row larger than one page is reached by its
own address. Once the chronicle is active, reading writes nothing to disk.

Each tool first makes sure the chronicle is activated (``memory_read`` of a
retained source, or of my human's words for this work with ``owner_words=true``,
reads them where they are without it): the first call on an
install imports the legacy dialogue memory once (``chronicle_import``, no model
call), and every later call finds the receipt and goes straight on. A call that
meets another importer waits for it; when the import still has not completed
the tool answers ``memory_not_activated`` and reads and writes nothing, because
without the receipt a room would look empty and old rows would lose their
lineage epoch.

``memory_mark`` places a bookmark in my own words on a chronicle record, a chat
row, a task or a retained source; an optional quote must be an exact substring
of that target.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from ouroboros import chat_chain, memory_inventory, memory_members
from ouroboros.chronicle_import import LEGACY_ROOM_ID, row_lineage
from ouroboros.chronicle_quotes import SPEAKERS
from ouroboros.chronicle_lead import LEAD_RULE
from ouroboros.chronicle_store import (DELEGATED_FOCUS_ROLES, STORY_KINDS, ChronicleStore, ChronicleWriteUnconfirmed,
                                       PublishResult, capture)
from ouroboros.dialogue_provenance import (memory_row_header, quote_parts, quote_words, recorded_finality, render_row_text,
                                          row_author, stamp_summary, wordless_reaction)
from ouroboros.knowledge import focus_signature
from ouroboros.mark_anchors import anchor_problem, describe as describe_anchor
from ouroboros import memory_fold_receipt as receipts
from ouroboros.memory_coverage import RUNNING_LEFT, NotShown, bound, foldable, owner_words, untold
from ouroboros.memory_reading import note_listed, note_node, note_read, record_of, row_window_fingerprint
from ouroboros.memory_sealing import with_answered
from ouroboros.memory_view_account import kept_quotes, quote_line, selection_facts, source_change_lines, told_by
from ouroboros.store import StoreError
from ouroboros.tool_capabilities import result_window, tool_result_limit
from ouroboros.tool_call_log import chronicle_lead_metadata
from ouroboros.tools.arg_feedback import with_argument_notes
from ouroboros.tools.chronicle_coverage import (  # noqa: F401  (the tool's import surface: the fallback writer, tests)
    HIDES_UNTOLD, _NotActivated, _activated, _arg_error, _existing_store, _expand, _failure, _not_activated, _page_covers_hint,
    _published, _quote_resolver, _refused, _reply, _room, _root, check_quotes, host_stamp, opening_refs, page_covers,
    page_room_label, record_left)
from ouroboros.tools.chronicle_telling import write_telling
from ouroboros.tools.registry import ToolEntry
from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, completed_local_read
from ouroboros.unanswered_owner_mail import unanswered_row_facts

_ORDER = "older to newer"
_ROW_ORDER = "stored order"  # chat rows by address (``_read_rows``), whatever order their room reads in

# The room a call addresses, the rows its selectors name, the host's stamp and quote check and the typed reply are
# shared with the telling writer and the Light fallback writer: ``tools.chronicle_coverage``.


# --- chronicle_write ------------------------------------------------------------------------------

def publish_covered_page(root: Path, store: ChronicleStore, author: Dict[str, Any], room: str, text: str,
                         covers_arg: Dict[str, Any], *, quotes: Iterable[Any] = (), expected_sequence: Optional[int] = None,
                         closes_project: str = "", closure_delivery: str = "", lead_rule: Optional[int] = None,
                         reader: Any = None, told: Iterable[Any] = (), open_left: Optional[List[Any]] = None,
                         ) -> Tuple[PublishResult, Dict[str, Any], Dict[str, Any], Dict[str, Any], List[Any]]:
    """Expand a page's covers (``_expand``) and publish it: ``(result, covers, coverage facts, host stamp, the rows read)``, as
    ``chronicle_write(kind='page')`` and ``close_project`` (its closing note, ``closes_project``: the notice it posts
    after the page, ``closure_delivery``, is linked below it) write one. An unresolved bound raises
    ``chat_chain.RowAddressError``; covers that name nothing open raise ``ValueError``. A writer's covers
    (``reader``: its tool context, whose reading record is read) keep only the rows and notes it was shown whole or
    read (``memory_coverage.bound``; a delegated writer's, no running work): ``coverage_facts.left_open`` names the
    rest, ``open_left`` receives my human's messages it leaves (``metadata.told``), and none left is ``NotShown``."""
    from contextlib import nullcontext

    from ouroboros.store_bindings import one_read  # D15->D17 is lazy-only

    lineage = row_lineage(root)
    scope = one_read() if covers_arg.get("task_ids") is not None else nullcontext()
    with scope:  # use the task page's current binding map through its final room-position read
        covers, facts, rows = _expand(root, room, lineage, from_addr=covers_arg.get("from"), to_addr=covers_arg.get("to"),
                                      task_ids=covers_arg.get("task_ids"), note_ids=covers_arg.get("note_ids"),
                                      conversation=covers_arg.get("conversation") is True)
        if reader is not None:
            covers, rows, left, (standing, quotes, spoken) = bound(root, record_of(reader), author, room, covers, rows, lineage,
                                                                   opening_refs(reader), quotes, list(told))
            (open_left if open_left is not None else []).extend(standing)
            facts = {**facts, "rows": len(rows), "notes": len(covers["note_ids"]), "left_open": left,
                     **({"rooms": len(covers["rooms"])} if covers.get("rooms") else {}),
                     "by_author": dict(sorted(Counter(row_author(r, pos=p, **lineage)["kind"] for _a, r, p in rows).items()))}
        stamp = host_stamp(root, covers["task_ids"], rows=rows)
        resolver = _quote_resolver(root, lineage, {address["row_sha256"]: pos for address, _r, pos in rows})
        label = page_room_label(root, room, rows)
        if covers.get("rooms"):  # a conversation page names the conversation it retells, not one of its rooms
            from ouroboros.memory_view import room_labeler
            from ouroboros.memory_view_conversations import conversation_label, conversation_of

            place = conversation_of(room, rows, [], memory_inventory.membership_facts(root).project_chat_ids)[1]
            label = (conversation_label(room_labeler(root), place, [row for _a, row, _p in rows]) if place else label) + (
                f" (whole conversation, {len(covers['rooms'])} rooms)")
        terminal_after_pos = -1 if room == LEGACY_ROOM_ID else chat_chain.last_room_position(root, room)
    result = store.publish_page(room_id=room, text=text, covers=covers, author=author, quotes=quotes or (), host_stamp=stamp,
                                metadata={"coverage_facts": facts, "room_label": label,
                                          **({"lead_rule": lead_rule} if lead_rule is not None else {}),
                                          "terminal_after_pos": terminal_after_pos,
                                          **({"told": spoken} if reader is not None else {}),
                                          **({"closes_project": closes_project, "closure_delivery": closure_delivery}
                                             if closes_project else {})},
                                quote_resolver=resolver, expected_sequence=expected_sequence)
    return result, covers, facts, stamp, rows


def _write_page(ctx: Any, root: Path, store: ChronicleStore, author: Dict[str, Any], a: Dict[str, Any]) -> str:
    room = _room(ctx, root, a["room_id"])
    covers_arg = a["covers"]
    if not isinstance(covers_arg, dict) or not covers_arg:
        return _arg_error(ctx, "No page was written: supply covers. " + _page_covers_hint(room))
    open_left: List[Any] = []
    try:
        result, covers, facts, stamp, rows = publish_covered_page(root, store, author, room, a["text"],
                                                            covers_arg, quotes=a["quotes"] or (), told=a.get("told") or (),
                                                            expected_sequence=a["expected_sequence"], open_left=open_left,
                                                            reader=ctx, **chronicle_lead_metadata())
    except NotShown as exc:  # a read changes only what is unread: running work stays open even when read
        said = receipts.owner_lines(exc.standing, {"author": author, "metadata": {"told": exc.told}})
        if not exc.left:
            return _refused(ctx, "only_my_humans_words", "No page was written: covers holds my human's own words alone, and "
                            "a page takes those it quotes whole or names in told; a telling over them stands beside them", told=said)
        return _refused(ctx, "not_read", "No page was written: a page seals what its author was shown whole or read, "
                        "its own work's rows, and a finished work's rows through its gist when that gist was shown "
                        "whole; no row or note named here can be sealed, and left_open says why for each"
                        + ("; what was not read is read with memory_read(rows=true) (rows) or memory_read(node_id=…) "
                           "(notes)" if set(exc.left) - {RUNNING_LEFT} else "")
                        + "; a delegated writer leaves running work open, read or not, and its notes too",
                        left_open=exc.left, told=said)
    except chat_chain.RowAddressError as exc:
        return _refused(ctx, "target_missing", f"a covers bound does not resolve: {exc.resolution.get('status')}. "
                        + _page_covers_hint(room))
    if not result.ok:
        return _published(ctx, result)
    statuses = Counter(entry["status"] or "unknown" for entry in stamp["tasks"])
    return _published(ctx, result, rows=covers["count"], notes=len(covers["note_ids"]), coverage_facts=facts,
                      through_gist=covers.get("through_gist"),
                      rooms=sorted(covers["rooms"]) if covers.get("rooms") else None,
                      first=chat_chain.format_address(covers["first"]) if covers["first"] else None,
                      last=chat_chain.format_address(covers["last"]) if covers["last"] else None,
                      stamp=dict(sorted(statuses.items())), effect=receipts.fold_receipt(
                          result.record, lambda: [
                              *receipts.page_lines(result.record, rows, root=root), *receipts.owner_lines(open_left, result.record)]))


def _unread(store: ChronicleStore, reading: Dict[str, Any], author: Dict[str, Any], refs: Iterable[Any]) -> List[Dict[str, Any]]:
    """Of the records a part, an account or a selection names (ids, or ``{id, revision}``), those its author does
    not know under the read floor (``record_left``), each with its exact reader. One the chronicle does not hold is
    left to the store's own refusal."""
    named = [(str(ref.get("id") or ""), ref.get("revision")) if isinstance(ref, dict) else (str(ref), None) for ref in refs]
    return [left for ident, wanted in named if (found := store.get(ident)) is not None
            and (left := record_left(store, reading, author, found, wanted)) is not None]


def _write_part(ctx: Any, root: Path, store: ChronicleStore, author: Dict[str, Any], a: Dict[str, Any]) -> str:
    members = a["member_ids"]
    if not isinstance(members, list) or not members:
        return _arg_error(ctx, "a part needs member_ids: adjacent records of one lower level of one room")
    reading = record_of(ctx)
    foreign = foldable(store, author, members, reading)[0] if author["kind"] == "helper" else []
    if foreign:  # the mind's pages and other writers' records are folded by the integrating mind
        return _refused(ctx, "not_integrator",
                        f"a delegated {author['focus']['role']} folds into its draft part only legacy sections and "
                        "its own drafts; folding other records is the integrating mind's to do, so put it in your "
                        "report. Nothing was written", conflict_ids=foreign)
    unread = _unread(store, reading, author, members)
    if unread:  # its members are adjacent, so an unread one is never dropped silently: the part is the next call
        return _refused(ctx, "not_read", "No part was written: a part folds only records its author wrote in this "
                        "work or was shown whole or read; read them with memory_read(node_id=…) first",
                        conflict_ids=[item["id"] for item in unread], left={"unread": unread})
    room = a["room_id"]
    if room is None or str(room).strip() == "":
        first = store.get(str(members[0]))  # the members' own room unless one is named
        room = first["room_id"] if first else _room(ctx, root, None)
    lineage, members = row_lineage(root), [str(m) for m in members]
    *_rows, quotes, told = owner_words(root, author, lineage, quotes=a["quotes"] or (), held=members)
    result = store.publish_part(room_id=room, text=a["text"], member_ids=members, author=author,
                                expected_sequence=a["expected_sequence"], quotes=quotes,
                                quote_resolver=_quote_resolver(root, lineage), metadata={**chronicle_lead_metadata(), "told": told})
    return _published(ctx, result, effect=receipts.fold_receipt(
        result.record, lambda: receipts.part_lines(store, result.record)) if result.ok else None)


def _write_note(ctx: Any, root: Path, store: ChronicleStore, author: Dict[str, Any], a: Dict[str, Any]) -> str:
    result = store.write_note(room_id=_room(ctx, root, a["room_id"]), text=a["text"], author=author,
                              task_id=str(a["task_id"] or author.get("task_id") or ""), metadata=chronicle_lead_metadata())
    return _published(ctx, result, effect="\n".join(receipts.unmarked_fact(result.record or {})) or None)


def _write_correction(ctx: Any, root: Path, store: ChronicleStore, author: Dict[str, Any], a: Dict[str, Any]) -> str:
    if not a["target_id"]:
        return _arg_error(ctx, "a correction needs target_id (a page, part, telling, account, note, legacy or gap record)")
    return _published(ctx, store.correct(str(a["target_id"]), a["text"], author,
                                         expected_revision=a["expected_revision"] or None,
                                         expected_sequence=a["expected_sequence"]))


def _write_decision(ctx: Any, root: Path, store: ChronicleStore, author: Dict[str, Any], a: Dict[str, Any]) -> str:
    several = a.get("target_ids")
    if several is not None and (a["target_id"] or not isinstance(several, list) or not several
                                or len({str(t) for t in several}) != len(several)):
        return _arg_error(ctx, "target_ids is a list of distinct record ids decided together, in place of target_id")
    if not (a["target_id"] or several) or not isinstance(a["accepted"], bool):
        return _arg_error(ctx, "a decision needs target_id (a page, part or telling) or target_ids, accepted "
                               "true/false and a reason")
    if a["accepted"]:
        # An offer is drawn in no view: accepting one puts records under words its decider must have read, as taking
        # it through one's own telling does (``chronicle_telling``). A draft that already acts stands in the story.
        pending = [found for target in several or [a["target_id"]] if (found := store.get(str(target))) is not None
                   and store.interpret([found], sources=False)[0].get("status") == "candidate"]
        unread = _unread(store, record_of(ctx), author, [found["id"] for found in pending if found["kind"] == "telling"])
        if unread:
            return _refused(ctx, "not_read", "Nothing was decided: an offer takes what it names once accepted, and it "
                            "is accepted only by a focus that read it; read it with memory_read(node_id=…) first",
                            conflict_ids=[item["id"] for item in unread], left={"unread": unread})
        if hidden := [each for found in pending for each in untold(root, found, row_lineage(root))]:
            return _refused(ctx, "hides_untold", HIDES_UNTOLD, untold=hidden)
    if not several:
        result = store.decide(str(a["target_id"]), a["accepted"], author, str(a["reason"] or ""))
        return _published(ctx, result, effect=receipts.fold_receipt(
            result.record, lambda: receipts.decision_lines(store, result.record)) if result.ok else None)
    targets = [store.get(str(target)) for target in several]
    if None in targets:
        return _refused(ctx, "target_missing", "Nothing was decided: a target is not in this chronicle",
                        conflict_ids=[str(t) for t, found in zip(several, targets) if found is None])
    decisions = [{"kind": "decision", "room_id": target["room_id"], "target_id": target["id"], "author": author,
                  "accepted": a["accepted"], "reason": str(a["reason"] or "")} for target in targets]
    result = store.publish(decisions)  # one transaction: every target decided, or none
    if not result.ok:
        return _published(ctx, result)
    written = [each for target in targets for each in store.targeting(target["id"], ("decision",))[-1:]]
    return _published(ctx, result, decided=[each["target_id"] for each in written], effect=receipts.fold_receipt(
        result.record, lambda: [line for each in written for line in receipts.decision_lines(store, each)]))


def _write_account(ctx: Any, root: Path, store: ChronicleStore, author: Dict[str, Any], a: Dict[str, Any]) -> str:
    sources = a["sources"]
    if not isinstance(sources, list) or not sources:
        return _arg_error(ctx, "an account needs sources: the records it is based on, each {id, revision?} or an id")
    reading = record_of(ctx)
    unread = _unread(store, reading, author, sources)
    if unread:
        return _refused(ctx, "not_read", "No account was written: an account is based on the exact versions its author "
                        "read; read each source with its reader first", conflict_ids=[item["id"] for item in unread],
                        left={"unread": unread})
    read_at = reading.get("revisions") or {}  # a source named without a revision stands at the one its author read
    unversioned = [each if isinstance(each, str) else each.get("id") if isinstance(each, dict) and not each.get("revision")
                   else None for each in sources]
    sources = [{"id": ident, "revision": read_at[ident]} if ident and read_at.get(ident) else each
               for each, ident in zip(sources, unversioned)]
    result = store.publish_account(room_id=_room(ctx, root, a["room_id"]), text=a["text"], sources=sources, author=author,
                                   metadata=chronicle_lead_metadata(), quotes=a["quotes"] or (),
                                   quote_resolver=_quote_resolver(root, row_lineage(root)))
    return _published(ctx, result, sources=len(sources) if result.ok else None, effect=receipts.fold_receipt(
        result.record, lambda: receipts.account_lines(store, result.record)) if result.ok else None)


def _write_selection(ctx: Any, root: Path, store: ChronicleStore, author: Dict[str, Any], a: Dict[str, Any]) -> str:
    if not a["target_id"]:
        return _arg_error(ctx, "a selection needs target_id (an account), replaces (record ids, may be empty), "
                              "shown (default true) and a reason")
    replaces = a["replaces"] if a["replaces"] is not None else []
    if not isinstance(replaces, list):
        return _arg_error(ctx, "replaces is a list of record ids the account tells in its place")
    shown = True if a["shown"] is None else a["shown"]
    unread = _unread(store, record_of(ctx), author, replaces) if shown else []
    if unread:  # hiding an account needs no re-read; showing it in place of a record does
        return _refused(ctx, "not_read", "No selection was written: an account is shown in place of records its author "
                        "wrote in this work or was shown whole or read; read them with memory_read(node_id=…) first",
                        conflict_ids=[item["id"] for item in unread], left={"unread": unread})
    said = (store.get(str(a["target_id"])) or {}).get("quotes") or ()
    told = owner_words(root, author, row_lineage(root), quotes=said, held=map(str, replaces))[3] if shown else {}
    result = store.select_account(str(a["target_id"]), replaces=[str(r) for r in replaces], author=author,
                                  reason=str(a["reason"] or ""), shown=shown, metadata={"told": told})
    if not result.ok:
        return _published(ctx, result)
    effect, receipt = receipts.selection_receipt(store, result.record,
                                                 lambda: _selection_receipt(root, store, result.record))
    return _published(ctx, result, replaces=len(replaces), shown=shown, receipt=receipt, effect=effect)


def _selection_receipt(root: Path, store: ChronicleStore, selection: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """After the write, one typed readback from one capture: ``state`` acting (its ``facts``, ``selection_facts``),
    superseded (the ``acting`` selection) or failed (the ``error``); and the receipt rendered from it: what the account
    tells then, their rooms, how many a version its sources cite holds, and the exact readers; never their words,
    never a claim about display or about what this write displaced."""
    account = selection["target_id"]
    try:
        with capture(root, tail="none"):
            current = store.interpret([store.get(account)], sources=False)[0].get("selection") or {}
            back = ({"state": "acting", "facts": selection_facts(store, account)} if current.get("id") == selection["id"]
                    else {"state": "superseded", "acting": current.get("id")})
    except (OSError, TimeoutError, ValueError, StoreError) as exc:
        back = {"state": "failed", "error": type(exc).__name__}
    if back["state"] == "superseded":
        return ("Selection saved; another selection is now acting, so its displacement is not attributed to this "
                f"write. Read the current choices with memory_read(node_id='{account}')."), back
    if back["state"] == "failed":
        return (f"Selection saved; its post-write composition could not be read ({back['error']}). Do not repeat the "
                f"write; memory_read(node_id='{account}') reads its recorded choices."), back
    facts = back["facts"]
    now, named, changes = facts["tells"], len(facts["named"]), facts["uncited_changes"]
    where = ", ".join(f"{room} ({n})" for room, n in sorted(Counter(facts["rooms"].values()).items())) or "none"
    readers = ", ".join(f"memory_read(room_id='{room}')" for room in sorted({*facts["rooms"].values()}))
    return ("counted from the chronicle as read after this write: teller relations only, never display or what this "
            "write displaced (a later choice by any account changes them; what my story and a room hold after it is "
            "read there: memory_read(story=true) lists my story's entries, memory_read(room_id=…) a room's records "
            "with their words, each told one with its teller or the part it is folded into); the account tells "
            f"{len(now)} record{'' if len(now) == 1 else 's'}, {named} named "
            f"by this selection and {len(now) - named} through accounts it tells and parts' members (rooms: {where}); "
            f"{len(now) - len(facts['uncited'])} at a version its sources cite and {len(facts['uncited'])} at none, with my "
            f"{changes} signed change{'' if changes == 1 else 's'} to those beside it"
            + (f"; the account itself is told in my story by account {facts['teller']}" if facts["teller"] else "")
            + (f". Each record with its words and its teller or part: {readers}" if readers else "")
            + f"; composition, source versions and selections: memory_read(node_id='{account}')"), back


_WRITERS = {"telling": write_telling, "page": _write_page, "part": _write_part, "note": _write_note,
            "correction": _write_correction, "decision": _write_decision,
            "account": _write_account, "selection": _write_selection}
# A delegated focus is not the integrating mind: it drafts tellings, pages and parts under its own
# signature (a part over legacy sections and its own drafts only, ``_write_part``; a telling over any other
# record is an offer, ``chronicle_rules.offers``), and the mind accepts or rejects them; notes,
# corrections and decisions stay the mind's.
_DRAFTING_ROLES = DELEGATED_FOCUS_ROLES
_DRAFT_KINDS = frozenset({"telling", "page", "part"})
_ROOM_KINDS = (*STORY_KINDS, "telling")  # what a room's listing holds: the story kinds the view filters by, and tellings


def _signed_author(ctx: Any, kind: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """``(author, "")`` as the host signs this write, or ``(None, role)`` when this focus may not write ``kind``.

    The root, Main and consciousness write as the mind. A delegated child or nanny
    publishes a telling, page or part as a helper's draft carrying its own focus, task and
    route, which the model never chooses.
    """
    author = focus_signature(ctx)
    role = author["focus"]["role"]
    if role not in _DRAFTING_ROLES:
        return author, ""
    if kind not in _DRAFT_KINDS:
        return None, role
    return {**author, "kind": "helper"}, ""


def _chronicle_write(ctx: Any, kind: str = "", room_id: Any = None, text: str = "", covers: Any = None,
                     member_ids: Any = None, quotes: Any = None, task_id: str = "", target_id: str = "",
                     expected_revision: Optional[str] = None, expected_sequence: Optional[int] = None,
                     accepted: Optional[bool] = None, reason: str = "", sources: Any = None, replaces: Any = None,
                     shown: Optional[bool] = None, over: Any = None, cite: Any = None, accept: Any = None,
                     target_ids: Any = None, told: Any = None) -> str:
    writer = _WRITERS.get(str(kind or ""))
    if writer is None:
        return _arg_error(ctx, "kind is telling, page, part, note, correction, decision, account or selection")
    author, role = _signed_author(ctx, str(kind))
    if author is None:
        return _refused(ctx, "not_integrator",
                        f"a delegated {role} publishes tellings, pages and parts only as drafts in its own name, which "
                        f"the integrating mind accepts or rejects; a {kind} is the integrating mind's to write, so put "
                        "it in your report. Nothing was written")
    args = {"room_id": room_id, "text": text, "covers": covers, "member_ids": member_ids, "quotes": quotes,
            "task_id": task_id, "target_id": target_id, "expected_revision": expected_revision,
            "expected_sequence": expected_sequence, "accepted": accepted, "reason": reason, "sources": sources,
            "replaces": replaces, "shown": shown, "over": over, "cite": cite, "accept": accept,
            "target_ids": target_ids, "told": told if not told or isinstance(told, list) else [told]}
    try:
        root = _root(ctx)
        return writer(ctx, root, _activated(root), author, args)
    except _NotActivated as exc:
        return _not_activated(ctx, exc)
    except ChronicleWriteUnconfirmed as exc:
        return _unconfirmed_write(ctx, str(kind), exc)
    except ValueError as exc:
        return _arg_error(ctx, str(exc))
    except (OSError, TimeoutError) as exc:
        return _failure(ctx, exc)


# --- memory_read: rendering ----------------------------------------------------------------------

def _span(span: Any) -> str:
    span = span if isinstance(span, dict) else {}
    if not span.get("start") and not span.get("end"):
        return "period unknown"
    return f"{span.get('start')}–{span.get('end')}" + (" (incomplete)" if span.get("incomplete") else "")


def _periods(store: ChronicleStore, root: Path, records: List[Dict[str, Any]]) -> Dict[str, memory_inventory.Period]:
    """Each listed part's, account's or telling's period as read from its members' rooms (``memory_inventory.record_period``)."""
    parts = [record for record in records if record.get("kind") in ("part", "account", "telling")]
    units = {unit.record_id: unit for unit in memory_inventory.legacy_units(store, root)} if parts else {}
    known: Dict[str, memory_inventory.Period] = {}  # one walk for the listing: a chain's periods are computed once
    return {record["id"]: memory_inventory.record_period(store, record, units, memo=known) for record in parts}


def _covers_summary(record: Dict[str, Any], period: Optional[memory_inventory.Period]) -> str:
    covers = record.get("covers") if isinstance(record.get("covers"), dict) else {}
    kind = record.get("kind")
    if kind == "page":
        notes = len(covers.get("note_ids") or [])
        return (f"covers {_span(covers.get('ts_span'))}, {covers.get('count', 0)} rows"
                + (f" + {notes} notes" if notes else ""))
    if kind == "part":  # the period its members' rows give, the same the view prints; never the recorded aggregate
        dated = _span(period.span) + period.note() if period is not None else "period unknown"
        return f"folds {len(covers.get('member_ids') or [])} records, {dated}"
    if kind == "account":  # the sources' span (not every event in it); how many changed since the account was written
        dated = _span(period.span) + period.note() if period is not None else "period unknown"
        sources = record.get("sources") or []
        changed = sum(1 for src in sources if isinstance(src, dict) and (
            src.get("missing") or src.get("later_corrections") or src.get("folded_into")
            or (src.get("status_now") and src.get("status_now") != src.get("status"))))
        return f"based on {len(sources)} sources, {dated}" + (f"; {changed} changed since" if changed else "")
    if kind == "telling":  # what it stands in place of, by the refs and versions it recorded
        over = record.get("over") if isinstance(record.get("over"), dict) else {}
        refs = [str(ref) for held in (over.get("rooms") or {}).values() for ref in held]
        dated = _span(period.span) + period.note() if period is not None else "period unknown"
        # An offer and a withdrawn telling take nothing: the exact reader hands their status here (``_node_document``).
        verb = {"candidate": "offers to stand over", "rejected": "named"}.get(record.get("status"), "stands over")
        return (f"{verb} {sum(not ref.startswith('note:') for ref in refs)} rows of {len(over.get('rooms') or {})} rooms "
                f"and {len(over.get('tellings') or [])} records, {dated}")
    if kind == "selection":
        return (f"replaces {len(record.get('replaces') or [])}; " + ("shown in the common view" if record.get("shown")
                                                                     else "withdrawn from the common view"))
    if kind in ("legacy", "gap"):
        raw = covers.get("raw_range") if isinstance(covers.get("raw_range"), dict) else {}
        meta = record.get("metadata") or {}
        where = f"raw_range {raw['pos'][0]}–{raw['pos'][1]}" if raw.get("status") == "exact" and raw.get("pos") else (
            "raw_range unknown" if raw else "")
        moved = bool(meta.get("transfer"))  # the words a transfer brought are data here (memory_inventory.quoted)
        label, told = (memory_inventory.quoted(value) if moved and value else str(value or "") for value in (
            meta.get("label") or meta.get("legacy_type"), meta.get("legacy_range_text")))
        # the period its source states in the view's minutes (memory_inventory.period_text); stored dates stay whole
        stated = ("" if not moved else f"stated period {memory_inventory.period_text(meta['stated_period'])}"
                  if meta.get("stated_period") else "period not stated by its source")
        return "; ".join(part for part in (label, where, told, stated, memory_inventory.transfer_words(record)) if part)
    if kind == "note":
        return f"task {record.get('task_id') or ''}"
    return ""


def _stamp_finality(entry: Dict[str, Any], before: str, after: str = "") -> str:
    """The finality and authority one stamp entry copied from its source, framed for its reader (a host
    facts entry without one is unknown); '' when the entry recorded neither."""
    finality = recorded_finality(entry.get("outcome_final"), entry.get("outcome_authority"),
                                 host_facts=entry.get("source") == "host_task_facts")
    return f"{before}{finality}{after}" if finality else ""


def _target_label(target: Any) -> str:
    target = target if isinstance(target, dict) else {}
    kind = target.get("kind")
    if kind == "chronicle":
        return f"node {target.get('id')}"
    if kind == "chat_row":
        try:
            return chat_chain.format_address(target)
        except (KeyError, TypeError, ValueError):
            return "chat row"
    if kind == "task":
        return f"task {target.get('task_id')}"
    location = f" at {target['location']}" if target.get("location") else ""
    return f"source {target.get('path') or target.get('kind') or '?'}{location}"


def _record_header(record: Dict[str, Any], period: Optional[memory_inventory.Period] = None, told: str = "") -> str:
    parts = [f"{record.get('kind')} {record.get('id')}", f"room {record.get('room_id')}",
             memory_inventory.record_byline(record)]
    if record.get("kind") == "mark":
        parts += [f"scope {record.get('scope')}", f"target {_target_label(record.get('target_ref'))}",
                  f"visibility {record.get('visibility')}"]
        if isinstance(record.get("anchor"), dict):
            parts.append(f"tied to {describe_anchor(record['anchor'])}")
    # The stamp as counts (``stamp_summary``, the view's form): the header repeats on every page, so it lists no task.
    for part in (record.get("status"), _covers_summary(record, period), stamp_summary(record.get("host_stamp"))):
        if part:
            parts.append(str(part))
    if record.get("target_id"):
        parts.append(f"target {record['target_id']}")
    if record.get("folded_into"):
        parts.append(f"folded into {record['folded_into']}")
    if record.get("held_by"):  # a telling stands in its place (the store's one holder: before an account's selection)
        parts.append(f"under my telling {record['held_by']}")
    elif told:  # the common view shows the account's words in its place: memory_view_account.told_map
        parts.append(f"told in my story by account {told}")
    fixes = record.get("corrections") or []
    if fixes:  # the acting revision is the last correction's, signed by its own author, not the record's
        parts.append(f"revision {record.get('revision')} (corrected by {memory_inventory.author_byline(fixes[-1].get('author'))})")
    elif record.get("revision"):
        parts.append(f"revision {record['revision']}")
    parts.append(f"seq {record.get('sequence')}")
    return "[" + "; ".join(parts) + "]"


def _listed(record: Dict[str, Any], periods: Dict[str, memory_inventory.Period], told: Optional[Dict[str, Any]] = None) -> str:
    """One record as listed in its room: the header, then the text that acts."""
    header = _record_header(record, periods.get(record["id"]), (told or {}).get(record["id"]) or "")
    if record.get("kind") == "mark":
        quote = record.get("quote") if record.get("visibility") == "full" else None
        return header + "\n" + str(record.get("text") or "") + (f"\nquote: {quote}" if quote else "")
    return header + "\n" + str(record.get("current_text", record.get("text")) or "")


def _row_line(address: Dict[str, Any], row: Dict[str, Any], pos: int, lineage: Dict[str, Any], *,
              root: Path | None = None, addressed: bool = False) -> Tuple[str, str]:
    """``(header, text)`` of one chat row: the one memory-row header and its words without JSON."""
    from ouroboros.tools.plan_dialogue import late_act

    return (memory_row_header(address, row, author=row_author(row, pos=pos, **lineage)),
            render_row_text(late_act(row, addressed=addressed), root=root, addressed=addressed))


def _fit(head: str, items: List[str], exhausted: bool, continuation: Callable[[int, bool], str],
         limit: int) -> Tuple[str, int]:
    """The longest prefix of ``items`` that fits ``limit`` with ``head`` and its continuation line."""
    used = len(head) + 1
    sizes = [used]
    for item in items:
        sizes.append(sizes[-1] + 1 + len(item))
    for k in range(len(items), -1, -1):
        if sizes[k] > limit:
            continue
        cont = continuation(k, exhausted and k == len(items))
        if sizes[k] + len(cont) <= limit:
            return head + "\n" + cont + "".join("\n" + item for item in items[:k]), k
    return head + "\n" + continuation(0, False), 0


def _collect(source: Iterator[Any], render: Callable[[Any], str], limit: int) -> Tuple[List[Any], List[str], bool]:
    """Render items until the page is certainly full (and at least two are seen), or the source ends."""
    kept, texts, total = [], [], 0
    for value in source:
        kept.append(value)
        texts.append(render(value))
        total += len(texts[-1]) + 1
        if total > limit and len(kept) >= 2:
            return kept, texts, False
    return kept, texts, True


def _window(head: str, text: str, start: int, limit: int, resume: Callable[[int], str]) -> str:
    """A character window of one record or list, read older to newer (``tool_capabilities.result_window``)."""
    return result_window(head, text, start, limit, resume, _ORDER)


# --- memory_read: modes --------------------------------------------------------------------------

def _active_marks(store: ChronicleStore, room: str, after_seq: int) -> List[Dict[str, Any]]:
    """The acting marks placed in this room: every view already holds every global mark (``memory_view.ROLE_DEFAULTS``,
    a session start's memory delivery), so a room's read counts them in its head instead of delivering them again."""
    active = {mark["id"]: mark for mark in store.active_marks(room, include_global=False)}
    return [{**active[record["id"]], "sequence": record["sequence"]}
            for record in store.records(kinds=["mark"], after_seq=after_seq) if record["id"] in active]


def _read_records(root: Path, room: str, after_seq: int, limit: int) -> Tuple[str, List[Tuple[str, str, str]]]:
    """``(the page, the records on it whole)``: each of those as ``(id, its text as printed, the revision printed)``
    for the read floor (``memory_reading.note_listed``). The stub of a record larger than a page is none of them."""
    store = _existing_store(root)
    head = f"room {room}; head {store.room_head(room) if store is not None else 0}"
    entries: List[Dict[str, Any]] = []
    periods: Dict[str, memory_inventory.Period] = {}
    if store is not None:
        if in_force := sum(1 for mark in store.active_marks(None) if mark.get("scope") == "global"):
            head += f"; global marks in force: {in_force} (in the marks I keep in view; each listed where it was placed)"
        entries = sorted(store.room_records(room, after_seq=after_seq, kinds=_ROOM_KINDS) + _active_marks(store, room, after_seq),
                         key=lambda record: record["sequence"])
        periods = _periods(store, root, entries)
    told = told_by(store, [record["id"] for record in entries if record["kind"] in _ROOM_KINDS]) if entries else {}
    kept, texts, exhausted = _collect(iter(entries), lambda record: _listed(record, periods, told), limit)

    def continuation(k: int, done: bool) -> str:
        last = kept[k - 1]["sequence"] if k else after_seq
        if done:
            return f"complete: no records after seq {last} ({_ORDER})"
        return f"next_after_seq={last}: more records follow ({_ORDER})"

    text, shown = _fit(head, texts, exhausted, continuation, limit)
    if shown or not kept:
        return text, [(record["id"], listed, str(record.get("revision") or ""))
                      for record, listed in zip(kept[:shown], texts) if record["kind"] in _ROOM_KINDS]
    big = kept[0]  # one record larger than a page is read through its own address
    size = len(str(big.get("current_text", big.get("text")) or ""))
    stub = (f"{_record_header(big, periods.get(big['id']), told.get(big['id']) or '')}\n(text of {size} chars does not fit this page: "
            f"memory_read(node_id={big['id']}) pages it)")
    return f"{head}\n{continuation(1, exhausted and len(kept) == 1)}\n{stub}", []


def _read_rows(root: Path, room: str, bounds: Dict[str, Any], start: int, limit: int, ctx: Any = None,
               fingerprint: str = "") -> str:
    """One room's chat rows by address in stored order: from/to and ``next: from=`` bound stored positions
    (``chat_chain.iter_room_rows``). A room holding imported earlier messages reads by send time in its
    view and ``chat_history``; here they stand where they were stored, and every page names the order.
    One row asked by itself (from = to, no task or period) that this room's selection does not hold is named as
    not returned by this reading, never lost or held elsewhere: its ``row:`` address names the chat it was written
    in, not always a room showing it (``memory_view_work.row_reader``); a range keeps its positions, a known gap its own fact."""
    try:
        int(room)
    except ValueError as exc:
        raise ValueError("rows are read from a chat room: room_id is its numeric chat id") from exc
    lineage = row_lineage(root)
    task_id = str(bounds.get("task_id") or "")
    gaps: set = set()  # what a Project's rows read so may lack (``chat_chain.room_rows``): never "complete" unsaid
    source = chat_chain.iter_room_rows(root, room, from_addr=bounds.get("from") or None,
                                       to_addr=bounds.get("to") or None, task_ids=[task_id] if task_id else None,
                                       period=bounds.get("period") or None, gaps=gaps)
    filters = [f"{key} {bounds[key]}" for key in ("from", "to", "task_id") if bounds.get(key)]
    if bounds.get("period"):
        filters.append(f"period {_span({'start': bounds['period'].get('from'), 'end': bounds['period'].get('to')})}")
    head = f"room {room}; rows" + ("; " + "; ".join(filters) if filters else "")
    offset = max(int(start or 0), 0)
    alone = bool(bounds.get("from") and bounds.get("from") == bounds.get("to") and not (task_id or bounds.get("period")))
    first_header = first_words = first_fingerprint = ""

    def render(entry: Any) -> str:
        nonlocal first_header, first_words, first_fingerprint
        header, body = _row_line(*entry, lineage, root=root, addressed=alone)
        if not first_header:
            first_header, first_words = header, body
            if offset or fingerprint:
                first_fingerprint = row_window_fingerprint(room, entry, header + " " + body)
                if fingerprint != first_fingerprint:
                    raise ValueError("row text or fingerprint changed; restart this row from start=0 without fingerprint")
            if offset:
                body = f"(chars {min(offset, len(body))}–{len(body)} of {len(body)}) " + body[offset:]
        return header + " " + body

    kept, texts, exhausted = _collect(source, render, limit)
    texts = unanswered_row_facts(root, kept, texts)  # #5099: the host fact beside my human's words
    if not kept and (offset or fingerprint):
        raise ValueError("row window no longer resolves; restart from start=0 without fingerprint")
    if gaps:
        from ouroboros.room_appearances import GAP_DETAILS

        head += "".join(f"; incomplete: {GAP_DETAILS[kind]}" for kind in sorted(gaps))
    if alone and not kept:  # one row asked by itself, absent from this room's selection (not from the page)
        head += f"; this reading of room {room} did not return that row"

    def continuation(k: int, done: bool) -> str:
        if done:
            return f"complete: no further rows ({_ROW_ORDER})"
        return f"next: from={chat_chain.format_address(kept[k][0])} (same room and filters; {_ROW_ORDER})"

    text, shown = _fit(head, texts, exhausted, continuation, limit)
    total = len(first_words)
    note_read(ctx, room, [(*kept[i], texts[i]) for i in range(bool(offset), shown)],
              window=(kept[0], offset, total, total, texts[0], first_fingerprint) if offset and shown else None)
    if shown or not kept:
        return text
    address = kept[0][0]  # one row larger than a page: its words by character window
    first_fingerprint = first_fingerprint or row_window_fingerprint(room, kept[0], first_header + " " + first_words)
    after = continuation(1, exhausted and len(kept) == 1)
    resume = f"next: from={chat_chain.format_address(address)} start="
    suffix = f" fingerprint={first_fingerprint} (same room and filters; {_ROW_ORDER})"
    marker = f"(chars {total}–{total} of {total}) "
    room_left = max(limit - len(head) - max(len(resume + str(total) + suffix), len(after)) - len(first_header) - len(marker) - 3, 0)
    begin = min(offset, total)
    end = min(begin + room_left, total)
    cont = f"{resume}{end}{suffix}" if end < total else after
    piece = f"{first_header} (chars {begin}–{end} of {total}) {first_words[begin:end]}"
    note_read(ctx, room, [], window=(kept[0], begin, end, total, piece, first_fingerprint))
    return f"{head}\n{cont}\n{piece}"


def _source_section(src: Dict[str, Any], of: str = "account", cited: bool = False) -> str:
    """One source of an account, or one record a telling stands over or cites (``of``, ``cited``): the version it
    read, what changed since, and how to read the original."""
    head = (f"{'cited ' if cited else ''}source {src.get('kind')} {src.get('id')} (room {src.get('room_id')}): "
            f"revision {src.get('revision')} used")
    if src.get("status") and src.get("status") != "final":  # a draft's state then; my own record has none to tell
        head += f", {src['status']} then"
    if src.get("missing"):
        return head + "; NOT in this chronicle: its words cannot be read here"
    facts = []
    if not src.get("revision_known"):
        facts.append(f"that revision is not in this chronicle; current revision {src.get('current_revision')}")
    if src.get("later_corrections"):
        facts.append(f"later corrections not in this {of}: " + ", ".join(src["later_corrections"]))
    if src.get("status_now") and src.get("status_now") != src.get("status"):
        facts.append(f"now {src['status_now']}")
    if src.get("folded_into"):
        facts.append(f"since folded into part {src['folded_into']}")
    read = f"memory_read(node_id={src.get('id')}, revision={src.get('revision')}) reads that version; without revision, as it acts now"
    return "\n".join(["; ".join([head, *facts, read]), *source_change_lines(src, of)])


def _node_document(store: ChronicleStore, record: Dict[str, Any], revision: str = "") -> Tuple[Dict[str, Any], str]:
    """The record as it acts (interpreted when it is a story record), or as of ``revision``, and its full text
    document with the author's words first: what identifies it (counts, not lists), ``text:``, what acts on it, its
    quotes, then the host's lists once (a stamp line per task, sources, the accounts it informs)."""
    room, kind = record["room_id"], record["kind"]
    read = store.interpret([record], revision=revision or None)[0]  # the store's one composition at every revision
    shown = read if revision or kind in _ROOM_KINDS and read.get("status") not in ("rejected", "candidate") else record
    idle = read.get("status") if kind == "telling" and read.get("status") in ("rejected", "candidate") else None
    if idle and shown is record:  # its body as written, and the fact that it takes nothing: a pending offer, a withdrawn one
        shown = {**record, "status": idle}
    later: List[str] = read.get("later_corrections") or []
    if kind == "mark":
        shown = next((m for m in store.active_marks(room) if m["id"] == record["id"]), None) or record
        shown = {**shown, "sequence": record["sequence"]}
    sections: List[str] = []
    covers = record.get("covers") if isinstance(record.get("covers"), dict) else {}
    stamped = [entry for entry in (record.get("host_stamp") or {}).get("tasks") or [] if isinstance(entry, dict)]
    if kind == "page":
        task_ids, held = [str(task) for task in covers.get("task_ids") or []], {str(e.get("task_id")) for e in stamped}
        unstamped = [task for task in task_ids if task not in held]  # the ids no stamp line after the text names
        sections.append(f"covers ({covers.get('mode')}): {covers.get('count')} rows, "
                        f"{chat_chain.address_text(covers.get('first'))} – {chat_chain.address_text(covers.get('last'))}; "
                        f"tasks: {len(task_ids)}" + (" (one stamp line each, after the text)" if stamped else "")
                        + (f", without a stamp: {', '.join(unstamped)}" if unstamped else "") + "; "
                        f"notes: {', '.join(covers.get('note_ids') or []) or 'none'}")
    elif kind == "part":
        sections.append("members: " + ", ".join(covers.get("member_ids") or []))
    elif kind == "telling":  # what it stands over, cites and left, with every id and reader it recorded
        told = record.get("over") or {}
        by_room = {room: sum(not str(ref).startswith("note:") for ref in refs) for room, refs in (told.get("rooms") or {}).items()}
        notes = sum(str(ref).startswith("note:") for refs in (told.get("rooms") or {}).values() for ref in refs)
        claim = {"candidate": "an offer that takes nothing until accepted; it would stand over",
                 "rejected": "withdrawn, it takes nothing now; it named"}.get(idle, "stands over")
        sections.append(f"{claim} rows by room: " + receipts.by_room({room: n for room, n in by_room.items() if n})
                        + f"; notes: {notes}; records: " + (", ".join(
                f"{ref.get('kind')} {ref.get('id')} (revision {ref.get('revision')})" for ref in told.get("tellings") or ()) or "none"))
        sections += ["cites, each keeping its place: " + ", ".join(
            f"{ref.get('kind')} {ref.get('id')} (revision {ref.get('revision')})" for ref in record["cite"])] if record.get("cite") else []
        sections += [f"{name}: {json.dumps(told[name], ensure_ascii=False, sort_keys=True)}"
                     for name in ("through_gist", "left") if told.get(name)]
    elif kind == "account":
        sections.append(f"written {str(record.get('ts') or '')[:10]} by {memory_inventory.author_byline(record.get('author'))} over "
                        f"{len(record.get('sources') or [])} sources (each after the text); nothing sealed or folded; "
                        "shown in the common view only by my selection (chronicle_write kind=selection)")
    elif kind == "selection":
        sections.append(f"account: memory_read(node_id={record.get('target_id')}); replaces: "
                        + (", ".join(record.get("replaces") or []) or "nothing") + f"; shown={record.get('shown')}")
    elif covers.get("raw_range"):
        raw = covers["raw_range"]
        sections.append(f"raw_range {raw.get('status')}: positions {raw.get('pos')}; rows: memory_read(rows=true, "
                        f"room_id={record['room_id']}, from={chat_chain.address_text(raw.get('first'))}, "
                        f"to={chat_chain.address_text(raw.get('last'))})")
    if kind == "mark":
        target = record.get("target_ref")
        source = isinstance(target, dict) and target.get("kind") == "task_source"
        if source:  # the author's own read recipe resolves in the author's drive only
            target = {key: value for key, value in target.items() if key != "read"}
        sections.append(f"target: {json.dumps(target, ensure_ascii=False, sort_keys=True)}")
        if source:
            from ouroboros.memory_view import source_reader

            sections.append("source: " + source_reader(target, (record.get("review") or {}).get("source_read")))
        if record.get("quote"):
            sections.append(f"quote: {record['quote']}")
    if revision:
        sections.append(f"as of revision {revision}: " + ("the original alone" if revision == record["id"]
                                                          else "the original and its corrections up to that one")
                        + (f"; later corrections not shown: {', '.join(later)}" if later else "; none later"))
    sections.append("text:\n" + str(record.get("text") if record.get("text") is not None else record.get("reason") or ""))
    for other in store.targeting(record["id"], ("correction", "decision", "mark_view", "mark_release", "selection")):
        if revision and other["kind"] == "correction" and other["id"] not in (fix["id"] for fix in shown.get("corrections") or ()):
            continue  # a later correction is named above, not shown as that version
        body = other.get("text") if other["kind"] == "correction" else (
            f"accepted={other.get('accepted')}; " if other["kind"] == "decision" else
            f"shown={other.get('shown')}; replaces {len(other.get('replaces') or [])}: "
            + (", ".join(other.get("replaces") or []) or "nothing") + "; " if other["kind"] == "selection"
            else "") + str(other.get("reason") or "")
        sections.append(f"{other['kind']} {other['id']} by {memory_inventory.author_byline(other.get('author'))} (seq {other['sequence']}):\n"
                        f"{body}")
    [said] = with_answered(store.data_root, [{"quotes": [*(record.get("quotes") or ()), *kept_quotes(store, record)]}], whole=True)
    sections += [quote_line(quote).removeprefix("- ") for quote in said["quotes"]]
    sections += receipts.owner_lines((), record)
    if stamped:  # the host's facts about each covered task, once, after the words; the header counted them
        sections.append(f"host stamp, one line per task ({len(stamped)}):")
    for entry in stamped:
        verdict = f"; verdict: {entry['review_verdict']}" if entry.get("review_verdict") else ""
        finality = _stamp_finality(entry, "; ")
        sections.append(f"stamp {entry.get('task_id')}: status={entry.get('status')}; outcome={entry.get('outcome')}; "
                        f"phase={entry.get('outcome_phase')}{verdict}{finality}; from {entry.get('source')}; "
                        f"result: get_task_result(task_id={entry.get('task_id')})")
    if kind == "account":
        sections += [_source_section(src) for src in (shown.get("sources") or record.get("sources") or [])]
    elif kind == "telling":  # each record it holds and cites, as it froze it and as it changed since (``read``: interpreted)
        sections += [_source_section(src, "telling") for src in (read.get("over") or {}).get("tellings") or ()]
        sections += [_source_section(src, "telling", cited=True) for src in read.get("cite") or ()]
    meta = record.get("metadata") or {}
    if meta.get("legacy_source_ref") and meta.get("transfer"):  # its source's own address, not a retelling read here
        sections.append("recorded legacy_source_ref of its source, not read here: "
                        + json.dumps(meta["legacy_source_ref"], sort_keys=True))
    elif meta.get("legacy_source_ref"):
        sections.append("retelling source: memory_read(source_ref="
                        + json.dumps(meta["legacy_source_ref"], ensure_ascii=False, sort_keys=True) + ")")
    for ref in record.get("source_refs") or []:
        sections.append("retained source: memory_read(source_ref=" + json.dumps(ref, ensure_ascii=False, sort_keys=True) + ")")
    for account in store.records(kinds=("account",)):  # the accounts this record informs, with the frozen version read
        for src in account.get("sources") or ():
            if src.get("id") == record["id"]:
                sections.append(f"informs account {account['id']} (revision {src.get('revision')} read; seq {account['sequence']}): "
                                f"memory_read(node_id={account['id']})")
    return shown, "\n".join(sections)


def _read_node(root: Path, node_id: str, start: int, limit: int, revision: str = "") -> Tuple[str, str]:
    """``(text, revision read)``: the record as of ``revision``, else as it acts now, whose revision the read keeps."""
    store = _existing_store(root)
    record = store.get(node_id) if store is not None else None
    if record is None:
        raise ValueError(f"memory node {node_id} not found")
    shown, document = _node_document(store, record, revision)
    read_at = revision or str(store.interpret([record], sources=False)[0].get("revision") or "")
    from ouroboros import memory_sealing as sealing, memory_view as mv
    rooms = sealing.covered_rooms(root, record, make_label=mv.room_labeler)
    if rooms:  # a conversation page: each room it sealed, with the exact reader of its rows there
        document += "\n\nRooms this page covers:\n" + "\n".join(
            f"- {name}: memory_read(room_id='{room}', rows=true, from='{first}', to='{last}')"
            for room, name, first, last in rooms)
    acts = not (shown.get("kind") == "telling" and shown.get("status") in ("rejected", "candidate"))
    links = (sealing.terminal_links(root, shown) if acts else []) + sealing.closure_link(root, shown)  # no work links for inactive tellings
    if links:
        document += "\n\nHost-linked terminal facts (outside page coverage):\n" + "\n".join(links)
    told = told_by(store, [shown["id"]]).get(shown["id"]) if shown.get("kind") in _ROOM_KINDS else None
    header = _record_header(shown, _periods(store, root, [shown]).get(shown["id"]), told or "")
    at = f", revision={revision}" if revision else ""
    return _window(header, document, start, limit, lambda end: f"memory_read(node_id={node_id}{at}, start={end})"), read_at


def _source_bytes(ctx: Any, root: Path, ref: Any) -> Tuple[bytes, str]:
    """A retained source's exact bytes and its header facts; a chat row's address reads the context recorded
    with that row (``chat_chain.recorded_context``), its provider thread whole. Reads and quote checks
    share source admission; a reference grants no rights."""
    from ouroboros.tools.recent_tasks import read_scoped_actor_source  # D15->D05 is lazy-only

    if not isinstance(ref, dict):
        raise ValueError("source_ref is a retained source reference object")
    if ref.get("kind") == "chat_row":
        address, raw = chat_chain.recorded_context(root, ref)
        return raw, (f"[source {chat_chain.format_address(address)}; recorded with this chat row; {len(raw)} bytes; "
                     f"sha256 {hashlib.sha256(raw).hexdigest()[:12]}]")
    raw = read_scoped_actor_source(ctx, root, ref)
    location = f"; location {ref['location']}" if ref.get("location") else ""
    return raw, (f"[source {ref.get('path')}; task {ref.get('task_id')}; {len(raw)} bytes; "
                 f"sha256 {str(ref.get('sha256') or '')[:12]}{location}]")


def _read_source(ctx: Any, root: Path, ref: Any, start: int, limit: int) -> str:
    raw, head = _source_bytes(ctx, root, ref)
    return _window(head, raw.decode("utf-8", errors="replace"), start, limit,
                   lambda end: f"memory_read(source_ref=<same>, start={end})")


def _groups(root: Path, store: ChronicleStore) -> List[Dict[str, Any]]:
    """Every conversation with an open room, as the block of a focus without a room captures it."""
    from ouroboros import memory_view as mv, memory_view_conversations as conversations
    from ouroboros.projects_registry import list_projects

    with capture(root, view_plan=memory_inventory.tail_read_plan()):
        notes, projects = mv._notes_by_room(store), list_projects(root)
        collected = dict(gaps={}, quiet={}, sealed={}, ordered_seals=set())
        rows = memory_inventory.open_rows_by_room(root, sealed_rooms=memory_inventory.conversation_seal_rooms(notes, projects), **collected)
        return conversations.capture(store, root, mv.ViewSpec("integrator"), mv.room_labeler(root), rows, notes,
                                     row_lineage(root), projects=projects, **collected)


def _read_owed(root: Path, store: ChronicleStore, start: int, limit: int) -> str:
    """The conversations whose words no page holds (``memory_waiting.owed_listing``), oldest first."""
    from ouroboros.memory_waiting import owed_listing

    return _window(*owed_listing(_groups(root, store)), start, limit, lambda n: f"memory_read(room_id='conversations', start={n})")


def _read_rooms(root: Path, store: ChronicleStore, start: int, limit: int) -> str:
    """Every open room, by conversation: the block's own capture (``memory_view_conversations``), one line a room."""
    from ouroboros.memory_view_events import catalogue_lines

    groups = _groups(root, store)
    lines = [line for group in groups for line in catalogue_lines(group)]
    count = sum(len(group["rooms"]) for group in groups)
    return _window(f"Open rooms: {count} in {len(groups)} conversations", "\n".join(lines), start, limit,
                   lambda n: f"memory_read(room_id='*', start={n})")


def _read_story(root: Path, store: ChronicleStore, start: int, limit: int) -> str:
    """My story's pages, parts, accounts and tellings by the room and kind they already carry, the heaviest room first: each
    with its id, revision, period, the tokens the full view draws for it (``memory_floor.drawn_tokens``, the measure
    of ``unfolded_pages`` and the start's Max room) and its reader; the records accounts tell are counted, not drawn.
    Facts for the mind's choice of what to fold, never a choice."""
    from ouroboros import memory_view as mv
    from ouroboros.memory_floor import story_measure

    with capture(root, tail="terminal", view_plan=memory_inventory.tail_read_plan()):
        story, status, refusals = mv.capture_story(store, root, mv.room_labeler(root))
        entries = [entry for entry in story if entry.get('kind') != 'legacy' and not entry.get('told_by')]
        found = [record for entry in entries if (record := store.get(str(entry["id"]))) is not None]
        revisions = {record["id"]: record.get("revision") for record in store.interpret(found, sources=False)} if found else {}
    measure = story_measure(story, status, refusals)
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for entry in entries:
        groups.setdefault((str(entry.get('room_id')), str(entry.get('label') or entry.get('room_id'))), []).append(entry)
    weight = {key: sum(measure["drawn"].get(str(entry["id"]), 0) for entry in group) for key, group in groups.items()}
    lines = []
    for key in sorted(groups, key=lambda key: (-weight[key], key[1])):
        kinds = Counter(entry["kind"] for entry in groups[key])
        lines.append(f"## {key[1]} [room {key[0]}]: ~{weight[key]:,} tokens; " + ", ".join(
            f"{n} {kind}{'' if n == 1 else 's'}" for kind, n in sorted(kinds.items())) + f"; memory_read(room_id='{key[0]}')")
        for entry in groups[key]:
            revision = revisions.get(entry["id"]) or "not recorded"
            lines.append(f"{mv._page_pointer(entry)}; revision {revision}; ~{measure['drawn'].get(str(entry['id']), 0):,} tokens")
    unfolded, told = measure["unfolded"], sum(1 for entry in story if entry.get('told_by'))
    kinds, tellers = (("pages, parts, accounts and tellings", "accounts or held by tellings") if status.get("tellings")
                      else ("pages, parts and accounts", "accounts"))  # a story without a telling reads as before
    head = (f"My story: {len(entries)} {kinds}; drawn whole ~{measure['tokens']:,} tokens, "
            f"{unfolded['pages']} pages no part or account holds yet ~{unfolded['tokens']:,}; {told} records told by "
            f"{tellers}, not drawn")
    return _window(head, '\n'.join(lines), start, limit, lambda n: f'memory_read(story=true, start={n})')


_UNRESOLVED_ROW = {  # why an address names no stored row; never which rows stand there, they may be another room's
    "row_missing": "no row is stored under that chat id and time",
    "row_mismatch": "the row stored under that chat id and time has another hash",
    "row_ambiguous": "it fits more than one stored row",
    "row_unreadable": "part of the stored conversation cannot be read, so whether the row exists is unknown",
}


def _asks(value: Any) -> bool:
    """Whether an argument asks for something: a blank text, and a mapping of nothing else, is a filler."""
    if isinstance(value, dict):
        return any(map(_asks, value.values()))
    return bool(value.strip() if isinstance(value, str) else value)


@completed_local_read
def _memory_read(ctx: Any, node_id: str = "", room_id: Any = None, after_seq: int = 0, rows: Optional[bool] = None,
                 task_id: str = "", period: Any = None, source_ref: Any = None, start: int = 0, revision: str = "",
                 story: bool = False, fingerprint: str = "", owner_words: bool = False,
                 source: Any = None, version: Any = None, members: bool = False, words: Any = None, **bounds: Any) -> str:
    unknown = sorted(set(bounds) - {"from", "to"})
    if unknown:
        return _arg_error(ctx, f"unknown argument(s): {', '.join(unknown)}")
    from ouroboros.memory_texts import version_door  # a memory text's versions, read without the chronicle

    door, notes = version_door(ctx, source, version, start, fingerprint, {  # each selector by its own omission rule
        "node_id": node_id, "room_id": room_id, "after_seq": after_seq or None, "rows": rows or None, "task_id": task_id,
        "period": period, "source_ref": source_ref or None, "revision": revision, "story": story or None,
        "owner_words": owner_words or None, "members": members or None, "words": words, **bounds})
    if door is not None:
        return door
    asked = [name for name, value in {"task_id": task_id, **bounds, "period": period}.items() if _asks(value)]
    if asked and not rows:  # only rows take these, so a call that names one and no other reading asks for rows
        if rows is None and not (node_id or source_ref or story or owner_words or members or words is not None or after_seq
                                 or str(room_id) in {"*", "conversations", "late_reviews", "notes", LEGACY_ROOM_ID}):
            rows = True
        else:  # an explicit false stands, a place's grant may bind it, and so does another reading: both are said
            notes = [*notes, f"{', '.join(asked)} ignored: only rows=true takes them"]
    if (sum(bool(mode) for mode in (node_id, source_ref, rows, story, owner_words)) > 1
            or (story or owner_words) and room_id is not None):
        return _arg_error(ctx, "choose one mode: node_id, source_ref, rows=true, story=true, owner_words=true, "
                               "members=true (with room_id or node_id), or a room's records")
    if revision and not node_id:
        return _arg_error(ctx, "revision reads one record (node_id) as of that revision")
    if fingerprint and (not isinstance(fingerprint, str) or not rows):
        return _arg_error(ctx, "fingerprint continues a row window or a source's list of versions")
    if type(after_seq) is not int or after_seq < 0 or type(start) is not int or start < 0:
        return _arg_error(ctx, "after_seq and start are non-negative integers")
    limit = tool_result_limit("memory_read")
    from ouroboros.tools.recent_tasks import RetainedFocusForbidden  # D15->D05 is lazy-only

    try:
        root = _root(ctx)
        # A retained source is verified on read, and my human's words are read where they are, without the chronicle.
        store = None if source_ref or owner_words or members or words is not None else _activated(root)
        if members or words is not None:  # what stands under a room or a record (memory_members): passive, never activating
            text = memory_members.members_text(root, members, words, start, limit, room_id=room_id, node_id=node_id, others={
                "rows": rows, "story": story, "owner_words": owner_words, "source_ref": source_ref, "after_seq": after_seq,
                "revision": revision, "task_id": task_id, "period": period, **bounds})
        elif source_ref:
            text = _read_source(ctx, root, source_ref, start, limit)
        elif owner_words:  # this work's set exactly as its reviewers and plan council read it (owner_words.work_words)
            from ouroboros.owner_words import work_words_text

            text = _window(f"my human's words for task {getattr(ctx, 'task_id', '') or 'not recorded'}",
                           work_words_text(ctx), start, limit, lambda n: f"memory_read(owner_words=true, start={n})")
        elif story:
            text = _read_story(root, store, start, limit)
        elif str(room_id) == "*":
            text = _read_rooms(root, store, start, limit)
        elif str(room_id) == "conversations":
            text = _read_owed(root, store, start, limit)
        elif str(room_id) in {"late_reviews", "notes"}:
            from ouroboros.late_review_marks import mark_landing, mark_outcome
            from ouroboros.memory_view import _notes_by_room, room_labeler
            from ouroboros.memory_waiting import listing

            with capture(root, tail="none"):  # a mark older than its outcome facts: its review record as it reads now
                head, body = listing(str(room_id), store.active_marks(None) if room_id == "late_reviews" else (),
                                     _notes_by_room(store) if room_id == "notes" else {},
                                     label=room_labeler(root) if room_id == "late_reviews" else None,
                                     outcome=lambda mark: mark_outcome(mark, root),
                                     landing=lambda mark: mark_landing(mark, root))
            text = _window(head, body, start, limit, lambda n: f"memory_read(room_id='{room_id}', start={n})")
        elif node_id:
            text, read_at = _read_node(root, str(node_id), start, limit, str(revision or ""))
            note_node(ctx, node_id, text, start, read_at)
        elif rows:
            text = _read_rows(root, _room(ctx, root, room_id), {**bounds, "task_id": task_id, "period": period},
                              start, limit, ctx, fingerprint)
        else:
            text, listed = _read_records(root, _room(ctx, root, room_id), after_seq, limit)
            note_listed(ctx, listed)  # each record this page holds whole is read once the page is delivered
    except _NotActivated as exc:
        return _not_activated(ctx, exc)
    except chat_chain.RowAddressError as exc:
        status = str(exc.resolution.get("status"))
        why = _UNRESOLVED_ROW.get(status, "no stored row answers it")
        return _arg_error(ctx, f"a row address does not resolve ({status}): {why}. An address is copied whole as memory_read "
                               "or owner_quote_handles prints it; rows=true with period={from, to} reads a room by time "
                               "without one")
    except RetainedFocusForbidden as exc:
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=str(exc)))
    except ValueError as exc:
        return _arg_error(ctx, str(exc))
    except (OSError, TimeoutError) as exc:
        return _failure(ctx, exc)
    return with_argument_notes(ctx, _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=text)), notes)


# --- memory_mark ----------------------------------------------------------------------------------

def _source_texts(ctx: Any, root: Path, ref: Dict[str, Any]) -> List[str]:
    """A retained source as text, plus every string inside it when it is JSON."""
    text = _source_bytes(ctx, root, ref)[0].decode("utf-8", errors="replace")
    texts = [text]
    try:
        stack = [json.loads(text)]
    except ValueError:
        return texts
    while stack:
        value = stack.pop()
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, dict):
            stack.extend(value.values())
        elif isinstance(value, list):
            stack.extend(value)
    return texts


def _task_final_quote_parts(root: Path, task_id: str) -> tuple[str, ...]:
    """The task's last own words, a quiz's fields apart; skip known host cards, not quizzes of unknown authorship."""
    from ouroboros.answer_facts import question_parts  # D15->D09 is lazy-only

    final = ()
    for _address, row, _pos in chat_chain.iter_rows(root):
        if (str(row.get("task_id") or "") == task_id and str(row.get("direction") or "") in ("out", "outgoing")
                and not wordless_reaction(row)):
            if row.get("type") != "quiz":
                final = (quote_words(row, root),)
            elif (parts := question_parts(row, root)) != ():
                final = parts or ()
    return final


def _mark_target(ctx: Any, root: Path, store: ChronicleStore, a: Dict[str, Any]) -> Tuple[Any, Optional[str], str]:
    """``(target_ref, default room or None, refusal reason or "")``; the quote is checked here or by the store."""
    quote = a["quote"]
    if a["node_id"]:
        record = store.get(str(a["node_id"]))
        if record is None:
            return None, None, "target_missing"
        return {"kind": "chronicle", "id": record["id"]}, record["room_id"], ""
    if a["address"]:
        row, found = chat_chain.resolve_row(root, a["address"])
        if row is None:
            return None, None, str(found.get("status") or "row_missing")
        if quote and not any(quote in part for part in quote_parts(row, root)):
            return None, None, "quote_mismatch"
        return found["address"], None, ""
    if a["task_id"]:
        if quote and not any(quote in part for part in _task_final_quote_parts(root, str(a["task_id"]))):
            return None, None, "quote_mismatch"
        return {"kind": "task", "task_id": str(a["task_id"])}, None, ""
    ref = a["source_ref"]
    if not isinstance(ref, dict):
        raise ValueError("source_ref is a retained source reference object")
    if quote and not any(quote in text for text in _source_texts(ctx, root, ref)):
        return None, None, "quote_mismatch"
    return ref, None, ""


def _unconfirmed_write(ctx: Any, operation: str, exc: ChronicleWriteUnconfirmed, **fields: Any) -> str:
    return _reply(ctx, {"ok": False, "operation": operation, "reason": "write_unconfirmed", "detail": str(exc),
                        "record_ids": exc.record_ids, **fields}, code="TOOL_REPORTED_FAILURE",
                  meta={"operation_outcome": "unknown"})


def _release_marks(ctx: Any, store: ChronicleStore, author: Dict[str, Any], ids: Any, reason: str) -> str:
    if (not isinstance(ids, list) or not ids or any(not isinstance(item, str) or not item.strip() for item in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("release_ids is a non-empty array of distinct mark ids")
    released, refused, unconfirmed = [], [], []
    for mark in ids:
        try:
            result = store.release_mark(mark, author, reason)
        except ChronicleWriteUnconfirmed as exc:
            unconfirmed.append({"id": mark, "record_ids": exc.record_ids, "detail": str(exc)})
            continue
        except (OSError, TimeoutError) as exc:
            refused.append({"id": mark, "reason": "unavailable", "detail": str(exc)})
            continue
        if result.ok:
            released.append(mark)
        else:
            refused.append({"id": mark, "reason": result.reason, "detail": result.detail})
    issue = "write_unconfirmed" if unconfirmed else refused[0]["reason"] if refused else ""
    return _reply(ctx, {"ok": not issue, "operation": "mark_release", "released_ids": released, "refused": refused,
                        "unconfirmed": unconfirmed, "reason": ("partial" if released else issue) if issue else "saved",
                        "resident_marks": _resident_marks(ctx)},
                  code="TOOL_REPORTED_FAILURE" if issue else "OK",
                  meta={"memory_mark_ids": released, "memory_mark_operation": "mark_release",
                        **({"operation_outcome": "unknown"} if unconfirmed else {})})


def _memory_mark(ctx: Any, text: str = "", node_id: str = "", address: str = "", task_id: str = "",
                 source_ref: Any = None, quote: Optional[str] = None, room_id: Any = None, scope: str = "room",
                 mark_id: str = "", visibility: str = "", release_ids: Any = None, reason: str = "",
                 anchor: Any = None) -> str:
    from ouroboros.tools.recent_tasks import RetainedFocusForbidden  # D15->D05 is lazy-only

    try:
        root = _root(ctx)
        store, author = _activated(root), focus_signature(ctx)
        if release_ids is not None:
            if any((mark_id, visibility, node_id, address, task_id, source_ref, text, quote, anchor)):
                return _arg_error(ctx, "release_ids takes only one reason, without a mark target or view change")
            return _release_marks(ctx, store, author, release_ids, str(reason or ""))
        if mark_id:
            result = store.set_mark_view(str(mark_id), str(visibility or ""), author, str(reason or ""))
        else:
            if sum(bool(target) for target in (node_id, address, task_id, source_ref)) != 1:
                return _arg_error(ctx, "a mark names exactly one target: node_id, address, task_id or source_ref")
            if quote is not None and (not isinstance(quote, str) or not quote):
                return _arg_error(ctx, "quote is an exact non-empty substring of the target")
            if anchor is not None and (problem := anchor_problem(anchor)):
                return _arg_error(ctx, problem)
            target, room, refusal = _mark_target(ctx, root, store, {
                "node_id": node_id, "address": address, "task_id": task_id, "source_ref": source_ref, "quote": quote})
            if refusal:
                return _refused(ctx, refusal, "the target does not resolve" if refusal != "quote_mismatch"
                                else "the quote is not an exact substring of the target")
            if room_id is not None and str(room_id).strip() != "":
                room = str(room_id).strip()
            result = store.mark(target, str(text or ""), author, room_id=room or _room(ctx, root, None),
                                scope=str(scope or "room"), quote=quote, anchor=anchor)
    except _NotActivated as exc:
        return _not_activated(ctx, exc)
    except RetainedFocusForbidden as exc:
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=str(exc)))
    except ChronicleWriteUnconfirmed as exc:
        return (_unconfirmed_write(ctx, "mark_view", exc, mark_id=str(mark_id)) if mark_id
                else _unconfirmed_write(ctx, "mark", exc))
    except ValueError as exc:
        return _arg_error(ctx, str(exc))
    except (OSError, TimeoutError) as exc:
        return _failure(ctx, exc)
    if not result.ok:
        return _published(ctx, result)
    record = result.record or {}
    mark = str(record.get("target_id") or record.get("id") or "")
    return _reply(ctx, {"ok": True, "reason": result.reason, "operation": record.get("kind"), "mark_id": mark,
                        "room_id": record.get("room_id"), "scope": record.get("scope"),
                        "visibility": record.get("visibility"), "sequence": record.get("sequence"),
                        "resident_marks": _resident_marks(ctx)},
                  meta={"memory_mark_id": mark, "memory_mark_operation": str(record.get("kind") or "")})


def _resident_marks(ctx: Any) -> Dict[str, Any]:
    from ouroboros.context_view_facts import resident_marks  # what this focus's marks cost after the change

    return resident_marks(_root(ctx), getattr(ctx, "context_fit_plan", None))


# --- schemas ---------------------------------------------------------------------------------------

def chronicle_tools() -> List[ToolEntry]:
    string = {"type": "string"}
    room = {"type": "string", "description": "Room address: its chat id as text (1 is Main). Default: this task's own room."}
    address = {"type": "string", "description": "Chat row address as printed: r<seq>#<hex> in my view, elsewhere row:<chat_id>@<ts>#<sha12>."}
    source = {"type": "object", "description": "A retained source reference exactly as a record or reader returned it."}
    quotes = {"type": "array", "description": "Optional decisive words I cite (telling, page, part or account). Each must be an exact substring of the row at its address, spoken by that class; the host checks and never inserts words itself. My human's message quoted whole (line breaks and indent aside) is told by that quote, which then stays in view beside whatever takes this record.",
              "items": {"type": "object", "additionalProperties": False, "required": ["address", "text", "speaker"],
                        "properties": {"address": address, "text": string,
                                       "speaker": {"type": "string", "enum": sorted(SPEAKERS)}}}}
    write = {
        "kind": {"type": "string", "enum": ["telling", "page", "part", "note", "correction", "decision", "account", "selection"],
                 "description": "telling is one text of mine standing in place of what it retells: rows of any rooms and earlier records (over), each still readable by address below it; page seals one or more closed arcs of a room; part folds adjacent records of one lower level (pages, legacy sections or parts); note is a separate record for my future self; correction stands under the record's words wherever the record is shown, signed and dated — it adds and never replaces them, so to say a record anew I write a telling over it; decision lets me accept a helper draft or offer, or withdraw a draft, my own telling, page or part, or a draft I accepted; account is my own text over records of one room or many, as I read them (sources), sealing nothing; selection shows an account in my story in place of the records it names (replaces), shortened after all my other texts, or withdraws it."},
        "room_id": room,
        "text": {"type": "string", "description": "The record in my own words. No length limit; it is read back through memory_read pages."},
        "covers": {"type": "object", "additionalProperties": False,
                   "description": "page: {from, to} row addresses (inclusive), {to} alone (this room's still-open rows up to it), {to, conversation: true} (the still-open rows up to it of every room of that row's conversation — a repository, a channel, a group — each sealed in its own room), {task_ids} (those tasks' rows and bound owner words), or {note_ids} (selected notes of this room, even without open rows). The host expands the exact coverage (by the same read and work credits as over) and stamps each covered task with its recorded outcome; a page names what it did not re-read. Already sealed members are refused. Pages never release marks.",
                   "properties": {"from": address, "to": address, "conversation": {"type": "boolean"},
                                  "task_ids": {"type": "array", "items": string},
                                  "note_ids": {"type": "array", "items": string, "minItems": 1, "uniqueItems": True}}},
        "over": {"type": "array", "description": "telling: what it stands over. Each item is a record id or {id, revision} (an earlier page, part, legacy section, account or telling), {tellings_of: {room_id}} (that room's records nothing holds), or a row selector for any room as covers takes them: {room_id, to}, {room_id, from, to}, {room_id, to, conversation: true}, {room_id, task_ids}, {room_id, note_ids}. The host takes what I was shown whole or read (my own work's rows; a finished work's rows through its gist when I was shown it whole) and no other record holds; the receipt names what it left, why and each reader. To take what is held I stand over its holder.",
                 "items": {"anyOf": [string, {"type": "object"}]}},
        "cite": {"type": "array", "items": {"anyOf": [string, {"type": "object"}]},
                 "description": "telling: records I read that inform it and keep their place: ids or {id, revision}."},
        "accept": {"type": "array", "items": string, "description": "telling: helpers' offers taken with it in the same write, with reason."},
        "told": {"type": "array", "items": string, "description": "telling, page: my human's messages it tells, one by one, by their row addresses: rows over or covers reaches; in a telling without over any, closing each wherever it stands. The text says what became of them. One I neither name nor quote whole stays open in their own words, as it should. A card's choice closes only by name. A helper's draft names none."},
        "member_ids": {"type": "array", "items": string, "description": "part: adjacent unfolded records of one kind in one room; default room is theirs."},
        "quotes": quotes,
        "task_id": {"type": "string", "description": "note: the task it belongs to (default: this task)."},
        "target_id": {"type": "string", "description": "correction: the record corrected; decision: the helper's draft or offer, or my own telling, page or part; selection: the account."},
        "target_ids": {"type": "array", "items": string, "description": "decision: several targets with one reason, all or none."},
        "sources": {"type": "array", "description": "account: the records it is based on, each {id, revision?} (revision: the one I read, and the default) or a bare id: any telling, page, part, note, legacy record, gap or account of any room, neither sealed nor folded by it. Later corrections of a source enter only a new account that cites the corrected revisions and is then selected; an old one keeps the versions it froze.",
                    "items": {"anyOf": [string, {"type": "object", "additionalProperties": False, "required": ["id"],
                                                 "properties": {"id": string, "revision": string}}]}},
        "replaces": {"type": "array", "items": string, "description": "selection: the records of my story the account tells in its place. Their words leave my story and their room's page (a replaced part's members too); their count and period stay, their room's page names the account, whose memory_read lists their ids, each one read away. My later corrections and rejections of them and my human's whole quotes on them stay beside the account. Citing a record in sources does not replace it. An earlier account is superseded by its id here, or withdrawn. Empty shows the account beside everything."},
        "shown": {"type": "boolean", "description": "selection: true (default) shows the account, false withdraws it."},
        "expected_revision": {"type": "string", "description": "correction: the target's current revision when it already has a correction (memory_read node_id shows it)."},
        "expected_sequence": {"type": "integer", "minimum": 0, "description": "The room head my text is based on (memory_read room's first line). Required for a part; optional for a page or correction. A newer head is refused with the current head and the newer record ids."},
        "accepted": {"type": "boolean", "description": "decision: I accept an undecided helper draft or offer (true), or withdraw a draft, my own telling, page or part, or a draft I accepted (false), with my reason and its acting part first; the original stays readable, its rows reopen, what it held is released."},
        "reason": {"type": "string", "description": "decision, selection, or a telling's accept: why."},
    }
    read = {
        "members": {"type": "boolean"},
        "words": {"type": "array", "items": string, "description": "Only with members=true; matches any item (word prefixes, any order; quotes exact)."},
        "story": {"type": "boolean", "description": "true: each current telling, page, part and selected account by id and reader."},
        "owner_words": {"type": "boolean", "description": "true: my human's words for this work, verbatim and dated (rows that marks in force target among them); an unreadable store is named as a gap, else the host's marker when none are recorded. No objective, plan, brief or schedule text."},
        "fingerprint": {"type": "string", "description": "rows=true, start>0: the fingerprint after start= on the previous long-row page. Source versions: the read header's fingerprint."},
        "source": {"type": "string", "description": "identity, world, workpad (this task's project) or workpad:<project id>."},
        "version": {"type": "string", "description": "Revision of the source, not a chronicle record's."},
        "node_id": {"type": "string", "description": "One record, as it acts now: coverage as counts, decisions under it, the stamp one line per task, and its sources."},
        "room_id": {**room, "description": room["description"].removesuffix(".") + ", not always its view's This room; name the room_id its readers print. '*' lists all open rooms by conversation (label, period, counts, reader); 'conversations' lists the conversations whose words no page holds, with the act that seals each; 'late_reviews' lists unreleased host review marks; 'notes' lists unsealed mind notes. Lists name ids, rooms, dates and exact readers, oldest first."},
        "after_seq": {"type": "integer", "minimum": 0, "description": "Room records and marks after it (e.g. the previous page's next_after_seq)."},
        "rows": {"type": "boolean", "description": 'true: verbatim room chat, one header per row; from/to, task_id and period filter stored order. Imported earlier rows appear by send time in the room view and chat_history but retain stored positions here.'},
        "from": {"type": "string", "description": "rows: the first row's address as printed; a time goes into period."},
        "to": {"type": "string", "description": "rows: the last row's address."},
        "task_id": {"type": "string", "description": "rows: only rows of this task (its own, parent or root lineage)."},
        "period": {"type": "object", "additionalProperties": False, "description": "rows: inclusive ISO-8601 bounds.",
                   "properties": {"from": string, "to": string}},
        "source_ref": source,
        "start": {"type": "integer", "minimum": 0, "description": "Character position in a record, source, long row, story or owner_words (the previous page's next_start or start)."},
        "revision": {"type": "string", "description": "With node_id: the original and the corrections up to this revision (its own or a correction id, as an account's sources name them); later ones are named, not shown."},
    }
    mark = {
        "text": {"type": "string", "description": "What matters, in my own words."},
        "node_id": {"type": "string", "description": "Target: a chronicle record."},
        "address": address,
        "task_id": {"type": "string", "description": "Target: a task (a quote is checked against its final words in chat)."},
        "source_ref": source,
        "quote": {"type": "string", "description": "Optional exact substring of the target, kept beside the mark."},
        "room_id": {**room, "description": "Room address: its chat id as text (1 is Main). Default: the record's room for a node_id target, else this task's own room."},
        "scope": {"type": "string", "enum": ["room", "global"]},
        "mark_id": {"type": "string", "description": "Change an active mark's visible detail with visibility and reason."},
        "visibility": {"type": "string", "enum": ["full", "meaning"]},
        "release_ids": {"type": "array", "items": string, "minItems": 1, "uniqueItems": True,
                        "description": "Release active marks with one reason. Returns confirmed releases, refusals and unconfirmed writes separately. History stays."},
        "reason": string,
        "anchor": {"type": "object", "additionalProperties": False,
                   "description": "Optional action this mark is tied to: {tool, text?} is a tool name, optionally with text its call's arguments must contain; {path} is a file or directory path a call names. Once per task the host shows its words with the schema enable_tools opens ({tool} alone), else after the first matching call (a room mark: that room's work only); it compares literally and refuses nothing.",
                   "properties": {"tool": string, "text": string, "path": string}},
    }

    def schema(name: str, description: str, properties: Dict[str, Any], required: List[str]) -> Dict[str, Any]:
        return {"name": name, "description": description,
                "parameters": {"type": "object", "properties": properties, "required": required,
                               "additionalProperties": False}}

    return [
        ToolEntry("chronicle_write", schema(
            "chronicle_write",
            LEAD_RULE + "\n\n" + "Write my own chronicle record: tell in one text, in their place, what rows of any rooms and earlier records hold (telling: over, cite), seal a page over a room's closed arcs, fold adjacent records into a part, keep a note for my future self, correct a record, accept a helper draft or offer or withdraw a draft, my own telling, page or part, or a draft I accepted, write an account over records of one room or many at the exact versions I read (sources), or select an account for the common view, where it is shortened after all my other texts, in place of the records it names (replaces; the latest selection acts, shown=false withdraws). A delegated child or nanny publishes pages and parts only as drafts signed in its own name for the integrating mind to accept or reject, tellings too; its part folds only legacy sections and its own drafts, and its telling over any other record is an offer until the mind takes it (its note, correction, decision, account or selection, or a part over other records, is refused: not_integrator). Records are never rewritten. A refusal returns the current revision or room head and the conflicting ids; read them with memory_read.",
            write, ["kind"]), _chronicle_write),
        ToolEntry("memory_read", schema(
            "memory_read",
            "Read memory by address, as text: a room's records and the marks placed in it (first line: room, head and how many global marks are in force — they are in my view, not repeated), one record: what identifies it, its text, then its corrections, quotes and stamp (node_id; an account also names each source's version, what changed in it since, and the accounts a record informs), a room's chat rows verbatim (rows=true), a retained source (source_ref), or my human's words section for this work which its reviewers and plan council render (owner_words=true; their packets append the run's schedule text). members=true with room_id lists the room's tellings in publication order, then its untold rows as runs; with node_id, what that record seals, folds, cites, replaces or retells. Each record line shows its opening and readers. With members=true, words keeps the records whose own text or one correction matches; runs of rows are not filtered, and chat_history finds words in messages. A memory text's versions (source=identity, world, workpad or workpad:<project id>; version=<revision> reads one exactly, the current one too; without it, the list newest first, each line naming the version its write replaced) need no chronicle. Every page fits one tool result and its second line names the continuation (next_after_seq, next: from=…, or next_start): records older to newer. I choose the depth myself.",
            read, []), _memory_read),
        ToolEntry("memory_mark", schema(
            "memory_mark",
            "Mark one target in my own words: chronicle node_id, chat address, task_id or retained source_ref. A quote must match an exact target substring. An optional anchor ties the mark to an action (see anchor). A room mark (the default scope) is in view of every integrating focus and of that room's helpers and session starts, a global one of every focus, helper and session start: each view, mine included, gets the mark text, quote in full visibility and target address; a mark adds nothing to my human's chat. A mark on a chat row of my human's own words also carries that row, verbatim and dated, among my human's words for the work to every helper, session, plan council and reviewer (never to a Safety check) of each work in the mark's room (a Main mark: each work outside the Projects; a global mark: every work). A mark, a change of its visible detail and its release also reach the works already running in its room (a global one: in every room) at their next round of the loop: roots, Main turns, wakes, Presence turns, helpers and nannies; the work that made one has it in its own result. A work parked in a wait reads it when it resumes; a mark wakes nobody. An external session a nanny supervises and the realtime live conversation do not receive them. Change a mark's visible detail (mark_id, visibility full/meaning, reason) or release marks (release_ids, one reason) when they no longer hold. If I release a mark on my human's row, it stops bringing the row when the host next gathers their words for a work; other sources may still carry it, and I can read the row and the mark by address. Only a chat-row target carries one of my human's rows, a source addressed by a row included; a mark on a task or a record carries none. A later word of my human's changes an earlier one only where it actually does; what still holds, where and why, is my judgment.",
            mark, []), _memory_mark),
    ]
