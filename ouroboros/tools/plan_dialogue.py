"""Fits the conversation of the room into a plan question for each reviewer's window, newest first.

Bind full room evidence to the existing plan request and source-handle custody."""
from __future__ import annotations

import copy
import json
import logging
import pathlib
import re
import sqlite3
import subprocess
from bisect import bisect_right
from functools import cached_property
from itertools import accumulate
from typing import Any, Iterator, Mapping

from ouroboros.dialogue_evidence import EvidenceRooms, WorkRoom, read_room_source, task_room_record, work_room
from ouroboros.owner_words import owner_words_text
from ouroboros.projects_registry import reserved_rooms, RoomResolver
from ouroboros.store import StoreError
from ouroboros.store_bindings import one_read
from ouroboros.task_results import load_plan_review_state
from ouroboros.tool_access import canonical_data_root

log = logging.getLogger(__name__)


def _project_maps(root: pathlib.Path) -> tuple[dict, dict]:
    """Main's implicit mirrors need every reservation, including proof of first use on a miss."""
    from ouroboros.room_membership import HistoryReservations
    from ouroboros.store_bindings import history_index, room_address

    def checked_rows():
        for row in reserved_rooms(root):  # identities only, including closed rooms and legacy addresses
            if not room_address(row["chat_id"]):
                raise ValueError("Project chat is outside the dialogue store's address range")
            yield row

    # Lend the checked map to the chat and progress probes. An enclosing read may
    # already hold a display map, which can have skipped a damaged reservation.
    index = HistoryReservations(checked_rows())
    held = history_index(root, lambda: index)
    if held is not index and (len(held.by_chat) != len(index.by_chat) or any(
            (held.room(chat) or {}).get("id") != row["id"] for chat, row in index.by_chat.items())):
        raise ValueError("Project reservations do not match the history addresses")
    return index.by_chat, index.by_id


_RELATED_READ_ERRORS = (StoreError, OSError, TypeError, ValueError, OverflowError, RecursionError, sqlite3.Error)


def _related_snapshot(root, task_id, tree_id, relatives, gaps):
    """One binding revision: use the enclosing capture's map or select only these keys.
    A failed candidate search still leaves explicit relatives; a failed ancestry read
    still leaves their direct bindings. Neither failure certifies an empty search."""
    from ouroboros import store_bindings, task_store
    from ouroboros.store import open_store
    from ouroboros.store_binding_rows import lineage_in

    def siblings(rows):
        return tuple(tid for tid, in rows.tuples() if tid != task_id and tid not in relatives)

    pinned = store_bindings.scoped_projection(root)
    direct = selected = None
    candidates = ()
    facts = {}
    try:
        with open_store(root, write=False) as txn:
            # A broken parent path must not hide a readable root, or vice versa.
            for tid in relatives:
                if tid not in facts:
                    try:
                        facts.update(lineage_in(txn, (tid,), False))  # Follow parents. Roots need only binding keys.
                    except _RELATED_READ_ERRORS:
                        if gaps is None or not txn.conn.in_transaction:
                            raise
                        gaps.add("task_record")
            if pinned is None and relatives:
                roots = {row["root_task_id"] for tid in relatives if (row := facts.get(tid))}
                keys = {tid.strip() for tid in facts.keys() | roots} - {""}
                direct = store_bindings.slim_rows_in(txn, relatives | keys)
            rows = task_store.plan_candidates(txn, tree_id)
            if pinned is None and (candidates := siblings(rows)):
                selected = store_bindings.slim_rows_in(txn, candidates)
        if pinned is not None:
            return facts, siblings(rows), pinned
    except _RELATED_READ_ERRORS:
        if gaps is None or (pinned is None and direct is None):
            raise
        gaps.add("task_record")
        candidates = ()
    if pinned is not None:
        return facts, candidates, pinned
    bindings = direct.slim(isolate_errors=True) if direct is not None else {}
    if selected is not None:
        bindings.update(selected.slim(isolate_errors=True))
    return facts, candidates, bindings


def related_rooms(ctx: Any, root: pathlib.Path, own_chat: int | None, *, project_maps=None,
                  gaps: set | None = None) -> list[dict]:
    """Only Main and task-lineage rooms, using existing registry activity facts."""
    from ouroboros.store_binding_rows import InvalidBinding, keyed_address
    from ouroboros.task_results import resolve_task_lineage

    task_id = str(getattr(ctx, "task_id", "") or "")
    task = {**task_room_record(root, task_id, gaps=gaps), **(getattr(ctx, "task_metadata", {}) or {})}
    lineage = resolve_task_lineage(task_id, metadata=task)
    tree_id = lineage["root_task_id"]
    relatives = {lineage["parent_task_id"], lineage["root_task_id"]} - {"", task_id}
    chats = {1}
    try:
        facts, candidates, bindings = _related_snapshot(root, task_id, tree_id, relatives, gaps)
    except _RELATED_READ_ERRORS:
        if gaps is None:
            raise
        gaps.add("address")
        facts, candidates, bindings = {}, (), {}
    # A Project is created before its binding. Capture reservations last when they aren't already lent.
    projects, reserved = project_maps if project_maps is not None else _project_maps(root)
    relatives = {tid for tid in relatives if tid in facts or tid in bindings}
    for tid in relatives:
        if root_id := facts.setdefault(tid, {}).get("root_task_id"):
            facts.setdefault(root_id, {})  # Add keys after filtering so an unread root cannot pass as a known miss.
    rooms = RoomResolver.from_selection(root, lineage=facts, bindings=bindings, reserved=reserved,
                                        history_chats=projects.keys())
    # A second task may independently prove the same registered room.
    deferred = set()
    for tid in relatives:
        try:
            chat = rooms(tid, history=False) or task_room_record(root, tid, gaps=gaps).get("chat_id")
            if chat is not None and (address := int(chat)) in projects:
                chats.add(address)
        except _RELATED_READ_ERRORS as exc:
            if gaps is None:
                raise
            known = reserved.get(exc.project_id) if isinstance(exc, InvalidBinding) else None
            deferred.add((known["chat_id"] if known else None, "address"))
    for tid in candidates:
        if tid not in bindings:
            continue
        project, held = keyed_address(bindings[tid], tid)
        chat = reserved[project]["chat_id"] if project in reserved else None
        if not held or chat is None:
            if gaps is None:
                raise ValueError("Project binding is unavailable")
            deferred.add((chat, "address"))
            continue
        if chat == own_chat or chat in chats:
            continue
        related = task_room_record(root, tid, gaps=None if gaps is None else set())
        if not related:
            if gaps is None:
                raise ValueError("Task identity unavailable")
            deferred.add((chat, "task_record"))
        elif resolve_task_lineage(tid, metadata=related)["root_task_id"] == tree_id:
            chats.add(chat)
    if gaps is not None:
        gaps.update(kind for chat, kind in deferred if chat not in chats and (chat is None or chat != own_chat))
    return [{"locator": f"chat:{chat}", "label": (row := projects.get(chat, {})).get("name") or "Main",
             "last_active_at": row.get("last_active_at"), "message_count": None,
             "count_status": "not_loaded", "delivery": "pointer_only"}
            for chat in sorted(chats - {own_chat})]


def _source_view(root: pathlib.Path, task_id: str, source: dict, ref: dict | None) -> dict:
    from ouroboros.artifacts import task_artifact_dir_path

    view = {key: source[key] for key in ("chat_id", "label", "captured_at", "coverage", "sha256", "bytes", "text", "secrets_redacted") if key in source}
    view["locator"] = f"chat:{source['chat_id']}@{source['sha256']}"
    view["lines"] = source["text"].count("\n")
    if ref:
        view["source_ref"] = ref
        view["file"] = str(task_artifact_dir_path(root, task_id, create=False) / ref["path"])
    return view


def attach_own_dialogue(ctx: Any, root: pathlib.Path, manifest: dict,
                        author_fingerprint: str, *, persist: bool = False) -> dict:
    """Identical author inputs reuse recorded sources, including during replay.

    Room growth is evidence for the next changed author request. It cannot
    itself mint another paid plan envelope. Health/roster/cycle rails stay with
    the existing engine, which still decides whether any dispatch is earned.
    My human's words for the work follow the same rule: a replay takes
    the recorded section (a wave recorded without one stays without), a fresh
    request takes the run's words now (``owner_words_text``).
    """
    from ouroboros.artifacts import read_actor_source_bytes, store_actor_source_bytes

    task_id = str(getattr(ctx, "task_id", "") or "")
    state = load_plan_review_state(root, task_id)
    recorded = next((wave for wave in reversed(state.get("waves") or [])
                     if wave.get("author_request_fingerprint") == author_fingerprint), None)
    if recorded:
        from ouroboros.tools.plan_review_artifacts import authority_wave

        exact = authority_wave(root, task_id, recorded)
        saved = exact.get("evidence_manifest_full") or {}
        previous = saved.get("own_dialogue") or {}
        if recorded.get("dialogue_source_ref"):
            ref = recorded["dialogue_source_ref"]
            raw = read_actor_source_bytes(root, task_id, ref)
            source = {**previous, "text": raw.decode("utf-8"), "sha256": ref["sha256"], "bytes": len(raw)}
            own = _source_view(root, task_id, source, ref)
        else:
            own = dict(previous)  # An explicit missing-room fact also replays exactly.
        pointers = saved.get("related_rooms") or []
        related_gap = saved.get("related_rooms_gap")
        words = saved.get("owner_words") or ""
    else:
        from ouroboros.tools.plan_evidence import SOURCE_READ_ERRORS

        room = WorkRoom(None, None)
        gaps = set()
        # History shares reservations by path spelling. Use the same root as owner_words_text
        # for every live room read. The plan and its saved sources stay under root.
        data_root = canonical_data_root(ctx)
        with one_read():
            try:
                room = work_room(ctx, data_root, strict=True)
                project_maps = _project_maps(data_root)
                if room.project:
                    room = room._replace(history=EvidenceRooms(data_root))
            except SOURCE_READ_ERRORS:
                # Project words would reuse the rejected history map. A proven non-Project still gets Main's marks.
                if room.project:
                    room = WorkRoom(room.chat, None)
                source = pointers = None
            else:
                try:
                    source = (read_room_source(data_root, room.chat, task_id=task_id, mailbox_root=ctx.drive_root,
                                               with_rows=False, projects=project_maps[0], resolver=room.history)
                              if room.chat is not None else None)
                except SOURCE_READ_ERRORS:
                    source = None
                try:
                    pointers = related_rooms(ctx, data_root, room.chat, project_maps=project_maps, gaps=gaps)
                except SOURCE_READ_ERRORS:
                    pointers = None
            words = owner_words_text(ctx, audience="plan", room=room)
        related_gap = pointers is None or bool(gaps)
        if source is None:
            own = {"chat_id": room.chat, "gap": "own_room_unavailable", "text": ""}
        else:
            ref = store_actor_source_bytes(
                root, task_id, category="context_checkpoints", source_id=f"plan-dialogue-{room.chat}",
                data=source["text"].encode("utf-8"), extension="jsonl", loose=True,
            ) if persist else None
            own = _source_view(root, task_id, source, ref)
    return {**manifest, "author_request_fingerprint": author_fingerprint,
            "own_dialogue": own, "related_rooms": pointers or [], **({"related_rooms_gap": related_gap} if related_gap else {}),
            **({"owner_words": words} if words else {})}


def _copy_gap(exc: BaseException, *, reading: bool = False) -> str:
    """Why a session seat has no copy where the work engine reads, in words that name no path of this computer (an
    error's own text may hold one; this computer's log keeps it whole)."""
    from ouroboros import work_domain

    log.warning("A plan source has no copy where the work engine reads: %s: %s", type(exc).__name__, exc)
    why = ("its retained source no longer verifies" if reading and isinstance(exc, ValueError) else
           "its retained source could not be read" if reading else
           "the work engine refused the copy before starting it" if isinstance(exc, work_domain.WorkDomainRefused) else
           "the work engine did not confirm the copy" if isinstance(exc, work_domain.WorkDomainUnsettled) else
           "placing the copy timed out" if isinstance(exc, subprocess.TimeoutExpired) else
           "the copy could not be placed")
    return f"no copy where the work engine reads: {why} ({type(exc).__name__})"


def session_copies(root: pathlib.Path, task_id: str, manifest: dict, session_root: str, slots: Any,
                   books: dict | None = None) -> tuple[dict, dict]:
    """``(manifest, placed)`` for the session seats among ``slots`` (an admitted ask's, which it sends) under a managed
    deployment, whose work engine never reaches this computer's task store. ``manifest`` then names what they read by
    file: the room snapshot, and each retained exhibit when a read-only seat reads it there (a writable one gets them
    through its checking instructions, ``plan_packet.evidence_delivery``). Their stored bytes, verified against their
    refs, go once per distinct file in one placement (``review_session_preparation.plan_work_copy``) with a body plan's
    ``books`` (``plan_body_pack.BodyPack.books``); a copy is named by ``session_file`` and ``placed`` maps each book to
    its own. A source that cannot be read or placed carries ``session_gap`` instead (a book stays out of ``placed``),
    which the seat's reading names. Unmanaged, or with no session seat, ``(manifest, {})``. ``file`` stays this
    computer's address, which other readers name."""
    from ouroboros import work_domain
    from ouroboros.tools.plan_packet import evidence_delivery
    from ouroboros.tools.plan_review_runtime import slot_is_session

    sessions = [slot for slot in slots if slot_is_session(slot)]
    if not sessions or not work_domain.managed():
        return manifest, {}
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.review_session_preparation import PLAN_WORK_COPY_ERRORS, plan_work_copy

    exhibits = any(evidence_delivery(slot) == "session" for slot in sessions)
    own, rows = manifest.get("own_dialogue") or {}, list(manifest.get("attached") or [])
    items = {"own": (own, own.get("source_ref"))} if own.get("file") else {}
    items.update({index: (row, row.get("ref")) for index, row in enumerate(rows) if exhibits and row.get("file")})
    names, members, gaps = {}, dict(books or {}), {}
    for key, (_item, ref) in items.items():
        if not isinstance(ref, dict):
            continue
        try:
            names[key] = pathlib.PurePosixPath(str(ref["path"])).name  # it carries the digest: one file, one copy
            if names[key] not in members:
                members[names[key]] = read_actor_source_bytes(root, task_id, ref)
        except PLAN_WORK_COPY_ERRORS as exc:  # a retained source that no longer verifies is one of them too
            gaps[key] = _copy_gap(exc, reading=True)
    try:
        placed = plan_work_copy(root, task_id, session_root, members)
    except PLAN_WORK_COPY_ERRORS as exc:
        placed, reason = {}, _copy_gap(exc)
        gaps.update({key: reason for key in names if key not in gaps})
    copied, done = dict(manifest), {}
    for key, (item, _ref) in items.items():
        if key in gaps:
            done[key] = {**item, "session_gap": gaps[key]}
        elif names.get(key) in placed:
            done[key] = {**item, "session_file": placed[names[key]]}
    if "own" in done:
        copied["own_dialogue"] = done["own"]
    if rows:
        copied["attached"] = [done.get(index, row) for index, row in enumerate(rows)]
    return copied, {name: placed[name] for name in books or {} if name in placed}


def _recorded_masking(root: pathlib.Path, task_id: str, wave: dict, digest: str, coverage: Any) -> dict:
    """The masking fact an earlier-schema wave recorded for its room snapshot. The retired engine
    kept it in the exact wave (``evidence_manifest_full.own_dialogue.secrets_redacted``), never in
    the snapshot bytes; it is carried only as recorded. A wave record this reader cannot read
    leaves the snapshot, verified by its own ref, readable: whether those bytes were masked is
    then unknown, so no flag is claimed and the coverage names the lost record as a gap."""
    from ouroboros.tools.plan_review_artifacts import read_wave

    manifest = wave.get("evidence_manifest_full")
    if not isinstance(manifest, dict) and isinstance(wave.get("wave_artifact"), dict) and wave["wave_artifact"]:
        try:
            manifest = read_wave(root, task_id, wave["wave_artifact"]).get("evidence_manifest_full")
        except (OSError, ValueError) as exc:
            gap = {"kind": f"masking_record_unavailable:{type(exc).__name__}"}
            return {"coverage": {**(coverage if isinstance(coverage, dict) else {}), "masking": {"gaps": [gap]}}}
    own = manifest.get("own_dialogue") if isinstance(manifest, dict) else None
    recorded = isinstance(own, dict) and own.get("secrets_redacted") is True and own.get("sha256") in (None, digest)
    return {"secrets_redacted": True} if recorded else {}


def plan_chat_reader(root: pathlib.Path, task_id: str, *, ctx: Any = None):
    """Read live chats on the work's data drive and snapshot-qualified ranges only from the plan's store.

    An earlier-schema wave's snapshot keeps the masking flag that wave recorded, or a named
    coverage gap when that wave record is unreadable. An ask's carrier records none, so a
    snapshot an ask captured while room capture still masked may hold masks it never named."""
    from ouroboros.artifacts import read_actor_source_bytes

    def read(locator: str):
        chat, sep, digest = locator.partition("@")
        try:
            chat_id = int(chat)
        except ValueError:
            return None
        if not sep:
            data_root = canonical_data_root(ctx) if ctx is not None else pathlib.Path(root).resolve(strict=False)
            with one_read():
                projects, _ = _project_maps(data_root)
                return read_room_source(data_root, chat_id, with_rows=False, projects=projects)
        from ouroboros import plan_record

        # The organ's asks carry the snapshot each council saw (``dialogue_ref``); an
        # earlier-schema wave carries it as ``dialogue_source_ref``.
        try:
            asks = plan_record.load_plan_record(root, task_id).get("asks") or []
        except Exception:
            asks = []
        for ask in reversed(asks):
            carrier = ask.get("dialogue_ref") if isinstance(ask.get("dialogue_ref"), dict) else {}
            ref = carrier.get("ref") if isinstance(carrier.get("ref"), dict) else None
            if ref and str(carrier.get("sha256") or "") == digest and str(carrier.get("chat_id")) == str(chat_id):
                raw = read_actor_source_bytes(root, task_id, ref)
                return {"text": raw.decode("utf-8"), "coverage": json.loads(raw.split(b"\n", 1)[0]).get("coverage", {})}
        state = load_plan_review_state(root, task_id)
        for wave in reversed(state.get("waves") or []):
            ref = wave.get("dialogue_source_ref") or {}
            if ref.get("sha256") == digest and wave.get("dialogue_chat_id") == chat_id:
                raw = read_actor_source_bytes(root, task_id, ref)  # the snapshot's own failures refuse
                coverage = json.loads(raw.split(b"\n", 1)[0]).get("coverage", {})
                return {"text": raw.decode("utf-8"), "coverage": coverage,
                        **_recorded_masking(root, task_id, wave, digest, coverage)}
        return None
    return read


# Structural producer fields only (BIBLE P5): the streams that carry the two speakers, quiz
# cards and answers, and addressed mailbox rows. Progress rows and host system rows stay in
# the exact snapshot behind the pointer, addressed by the inline line numbers.
_CONVERSATION_STREAMS = frozenset({"chat", "mailbox", "retained_quiz_projection", "retained_origin"})
_ATTACHMENT_NAME_KEYS = ("label", "name", "filename", "original_filename")


def _snapshot_rows(own: dict) -> Iterator[tuple[int, dict]]:
    """``(line_no, row)`` over the recorded snapshot bytes, a line at a time: a long room's snapshot
    is hundreds of megabytes. Line 1 is the JSONL header, so the numbers equal the physical lines a
    ``chat:<id>@<sha256>::lines=A-B`` locator selects."""
    text, start, number = str(own.get("text") or ""), 0, 0
    while start < len(text):
        end = text.find("\n", start)
        end = len(text) if end < 0 else end
        line, start, number = text[start:end], end + 1, number + 1
        if number == 1 or not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            yield number, row


def _is_conversation(row: dict) -> bool:
    # A host note the mailbox delivered (provenance "system": a settled plan ask, a review pause) is
    # a host row like a system chat row: it stays behind the pointer, not among the inline lines.
    system = row.get("direction") == "system" or (row.get("stream") == "mailbox" and row.get("provenance") == "system")
    return str(row.get("stream") or "") in _CONVERSATION_STREAMS and (
        not system or row.get("type") in {"quiz_answer", "quiz_closed"})


def _offered(quiz: dict) -> list[dict]:
    """Each button as its card showed it, ``label — detail`` as the label: a question row keeps both on the
    option itself, an answer keeps labels with ``option_details`` beside them."""
    details = quiz.get("option_details") if isinstance(quiz.get("option_details"), list) else []
    buttons = []
    for index, option in enumerate(quiz.get("options") if isinstance(quiz.get("options"), list) else []):
        button = dict(option) if isinstance(option, dict) else {"label": option}
        detail = str(button.get("detail") or (details[index] if index < len(details) else "") or "").strip()
        label = str(button.get("label") or "").strip()
        buttons.append({**button, "label": f"{label} — {detail}" if detail else label})
    return buttons


def _addressed_choice(row: Mapping[str, Any]) -> str:
    """The exact row's chosen terms and comment, without a second read of the card or its files."""
    from ouroboros.answer_facts import option_answer, pressed_index, quoted_part
    from ouroboros.quiz_input_facts import bound_late_answer

    if row.get("type") == "quiz_answer":
        if row.get("direction") != "system" or row.get("source") != "owner_quiz_answer":
            return ""
        quiz, asker = row.get("quiz"), row.get("task_id")
    elif ref := bound_late_answer(row):
        quiz, asker = ref["answer_snapshot"]["quiz"], ref["task_id"]
    else:
        return ""
    index = pressed_index(quiz)
    if (index is None or quiz.get("state") != "answered" or quiz.get("secret_outcome")
            or not isinstance(options := quiz.get("options"), list) or not 0 <= index < len(options)):
        return ""
    said = f"[answer {str(quiz.get('quiz_id') or '')}] " + option_answer(quiz, index, quiz.get("comment"), asker=asker, model_input=True)
    return "\n".join(filter(None, (said, quoted_part(quiz), _question(quiz, whole=True))))


def _question(quiz: Mapping[str, Any], *, whole: bool = False) -> str:
    """The question of a card beside its answer: the sentence that asks, or the opening of one that asks nothing, as it was
    written, with "…" where more of it stands at the row's address; ``whole``: all of it, in a line of its own. "" where
    none was kept."""
    from ouroboros.answer_facts import host_written_card
    from ouroboros.text_sentences import first_whole_sentence

    text = str(quiz.get("question") or "").strip()
    whose = "the host's question" if host_written_card(quiz) else "my question"
    if whole or not text:
        return text and f"[{whose}] {text}"
    asks = re.search(r"[?？][^\w\s]*(?=\s|$)", text)  # with the bold or the quotes it closes; a link's mark is followed by a word
    start, end = 0, asks.end() if asks else len(first_whole_sentence(text))
    while after := text[start + len(first_whole_sentence(text[start:end])):end].lstrip():
        start = end - len(after)
    return f"{whose} «{'… ' if start else ''}{text[start:end]}{' …' if end < len(text) else ''}»"


def _closing_question(text: str) -> str:
    """What a message asks last, with the line it stands in, or its first sentence where nothing is asked, at most as long
    as a Reply's preview: a message closes with what it asks."""
    from ouroboros.chat_references import _snippet
    from ouroboros.text_sentences import first_whole_sentence

    # A question mark inside a code fence asks nothing, and a link's address would take the whole preview.
    text = re.sub(r"\]\([^)\s]*\)", "]", re.sub(r"```.*?(?:```|$)", " ", text, flags=re.S))
    asks = [found.end() for found in re.finditer(r"[?？][^\w\s]*(?=\s|$)", text)]
    if not asks:
        opening = _snippet(first_whole_sentence(text))
        return opening + (" …" if not opening.endswith("…") and len(opening) < len(" ".join(text.split())) else "")
    before, _break, line = text[:asks[-1]].rpartition("\n")
    line = " ".join(line.split())
    return (("… " if before.strip() or len(line) > 160 else "") + line[-160:].lstrip()
            + (" …" if text[asks[-1]:].strip() else ""))


def _on_card(row: Any) -> str | None:
    """The card ``row`` answers, fills in or closes: its question, or its title, with the option or button they pressed
    and the part of it they quote; "" for a secret request, None for a row about no card."""
    from ouroboros.answer_facts import living_card_input, pressed_index, quoted_part
    from ouroboros.chat_references import _snippet
    from ouroboros.quiz_input_facts import bound_late_answer

    if form := living_card_input(row, embedded_only=True):
        return f"my card «{_snippet(form['reply_to']['text'])}»" if form.get("reply_to") else ""
    late = bound_late_answer(row) if row.get("late_answer") else None
    quiz = late["answer_snapshot"]["quiz"] if late else row.get("quiz") if row.get("type") in ("quiz_answer", "quiz_closed") else None
    if not isinstance(quiz, dict) or quiz.get("secret_request"):
        return "" if isinstance(quiz, dict) else None
    index, options, asked = pressed_index(quiz), quiz.get("options"), _question(quiz)
    chose = isinstance(options, list) and index is not None and 0 <= index < len(options)
    return asked + (f", choosing ({index + 1}) «{' '.join(str(options[index]).split())}»" if asked and chose else
                    ", closing it" if asked and quiz.get("closed_actor") == "owner" else "") + (
                        f" {part}" if asked and (part := quoted_part(quiz)) else "")


def answered(row: Any, replied: Any = None, *, progress: bool = False) -> str:
    """What a row of my human's answered, where it records that: the question of a card, with the option they pressed beside
    their words, or the message they replied to (``replied``: its stored row, ``progress`` one of my running notes), by the
    passage they marked in it, as their client reports it, else by what it asks last or its opening. "" for any other row:
    that it came next proves nothing of what it meant."""
    from ouroboros.chat_references import _snippet, excerpt_source_text, reference_from_row

    if (card := _on_card(row)) is not None:
        return card
    reply = row.get("reply_to") if isinstance(row.get("reply_to"), dict) else {}
    if replied is None:  # a work's card and a letter are no rows of the chat: the Reply keeps what they showed
        kept = {"work_card": "the card of my work", "peer_letter": f"a letter of {reply.get('author_label')}"}.get(reply.get("kind"))
        return f"{kept} «{reply['snippet']}»" if kept and reply.get("snippet") else ""
    if replied.get("type") in ("quiz", "quiz_closed") and isinstance(replied.get("quiz"), dict):
        question = "" if replied["quiz"].get("secret_request") else _question(replied["quiz"])
        return question and ("the closed card of " if replied["type"] == "quiz_closed" else "") + question
    if (card := _on_card(replied)) is not None:
        return card and f"their answer to {card}"
    source, marked = reference_from_row(replied, progress=progress), reply.get("excerpt")
    if source.get("program_source"):
        return "a program's message"  # its words are data, shown at its address alone
    whose = ({"assistant": "my message", "user": "their own words"}.get(source["role"], "the host's message")
             if source.get("author_default") else f"a message of {source['author_label']}")
    words = (_snippet(marked.get("text")) if isinstance(marked, dict) else
             _closing_question(excerpt_source_text(replied) or str(replied.get("content") or "")))
    return f"{'a passage they marked in ' if marked else ''}{whose}" + (f" «{words}»" if words else "")


def late_act(row: Any, *, addressed: bool = False) -> Any:
    """The message that carried a late answer to the work it woke, as my history reads it: the act and its question in the
    place of the button's label, which stood there as if my human had typed it. Any other row as it came."""
    from ouroboros.quiz_input_facts import bound_late_answer, is_late_answer_row

    if not is_late_answer_row(row) or row.get("text_placeholder"):
        return row
    if (late := bound_late_answer(row)) is None:  # its text may be a label or an old host's frame
        return {**row, "text": f"[an answer to a card; its question is not proved from this row] {row.get('text') or ''}"}
    answer = {"type": "quiz_answer", "quiz": late["answer_snapshot"]["quiz"], "task_id": late["task_id"]}
    return {**row, "text": addressed and _addressed_choice(row) or _quiz_text(answer, addressed=addressed)}


def _quiz_text(row: Mapping[str, Any], *, provenance: bool = False, addressed: bool = False) -> str:
    from ouroboros.quiz_input_facts import OWNER_CLOSE_REASON, closing_words

    if addressed and (choice := _addressed_choice(row)):
        return choice
    quiz = row.get("quiz") if isinstance(row.get("quiz"), dict) else {}
    # The council's snapshot holds the question's own row; an addressed read names the card's id and gives the question whole.
    asked, whole = "" if provenance or addressed else _question(quiz), _question(quiz, whole=True) if addressed else ""
    options = [str(o) for o in quiz.get("options") or []] if isinstance(quiz.get("options"), list) else []
    qid = str(quiz.get("quiz_id") or "")
    if row.get("type") == "quiz_closed":
        actor = "owner" if quiz.get("closed_actor") == "owner" else f"task {quiz.get('closed_by_task_id')}"
        what = f"{asked} closed without answer" if asked else f"question closed without answer {qid}"
        reason = str(quiz.get("closed_reason") or "")
        why = ("" if reason.strip() in ("", OWNER_CLOSE_REASON)  # the host's own sentence for a closing without words
               else f': "{reason}"' if closing_words(row) else f": {reason}")
        return "\n".join(filter(None, (f"[{what}] by {actor}{why}. No approval recorded.", whole)))
    if row.get("type") == "quiz_answer" and quiz.get("secret_request") and isinstance(quiz.get("secret_outcome"), dict):
        from ouroboros.owner_quiz import secret_outcome_summary

        return f"[secret request {qid}] {secret_outcome_summary(quiz)}"  # host metadata: plugin and field ids, never a value
    if row.get("type") == "quiz_answer":
        index = quiz.get("answered_index")
        # The council's snapshot also spells out the author and detail; ordinary room views keep their bytes.
        from ouroboros.answer_facts import host_written_card, quoted_part

        host = host_written_card(quiz)
        author = "the host's" if host else "the asking task's"
        label = f" (the choice is my human's; the option's words are {author})" if provenance else ""
        options = [button["label"] for button in _offered(quiz)] if provenance else options
        # The council's view also keeps the answer's attachment facts: a file this work received by
        # its name, a declaration whose file never arrived by the transport's own reason (the
        # chat_uploads shapes: name and reason only, never a stored id, a path, a URL or contents).
        # A reception the recorded facts do not state is never claimed. Every view names files that are
        # the whole answer, else the frame, card included, would stand as my human's own words; an
        # addressed read prints that frame too, as the host's record written to the task that asked.
        received: list[str] = []
        missed: list[str] = []
        pressed = type(index) is int and 0 <= index < len(options)  # a bool is no press
        if provenance or not (pressed or quiz.get("comment")):
            from ouroboros.chat_uploads import DELIVERY_FAILURES, delivery_failure_line

            for ordinal, ref in enumerate(quiz.get("attachments") or []):
                if not isinstance(ref, dict):
                    continue
                name = str(ref.get("name") or "attachment")
                if ref.get("unavailable") in DELIVERY_FAILURES and not ref.get("upload"):
                    missed.append(delivery_failure_line(name, ref["unavailable"], ref.get("ordinal", ordinal), ref))
                elif ref.get("unavailable"):
                    missed.append(f"- {name}: unavailable ({ref['unavailable']})")
                else:
                    received.append(name)
        files_only = bool(received or missed) and not quiz.get("comment") and not pressed
        chosen = (f"chose ({index + 1}) {options[index]}{label}" if pressed
                  # Files alone carry no words: the row's text is then the host's frame, never quoted as theirs.
                  else f"answered with files only, no words and no offered option: {', '.join(received)}"
                  if files_only and received
                  else "answered without words or a choice; attachments unavailable"
                  if files_only
                  else f"chose option {index + 1}, whose label is not recorded" if type(index) is int and not quiz.get("comment")
                  else f'own answer: "{quiz.get("comment") or row.get("text") or ""}"')
        comment = str(quiz.get("comment") or "")
        # Beside a press or written words the answer's files are named by the host, never in owner words.
        note = f"[answer attachments: {', '.join(received)}]" if received and not files_only else ""
        asker, about = row.get("task_id"), []
        if provenance and row.get("mailbox_deliveries"):
            # The work also got this decision as a letter, joined to the row as one more delivery (``dialogue_evidence``).
            # Whose question it was and what that task went on under come from the row's own card, never from the
            # letter's envelope. A snapshot older than the join names no such delivery and keeps its view.
            from ouroboros.owner_quiz import asker_went_on

            about = [f"[question {qid} of task {asker}] {quiz.get('question') or 'not recorded'}"
                     + (" (the question's words are the host's)" if host else "")]
            about += [f"[host record] {went_on}"] if (went_on := asker_went_on(quiz, asker)) else []
        to = f"task {asker}, which asked" if asker else "the task that asked"
        return "\n".join(part for part in (
            # Their words once: beside a press, or as the own answer itself.
            f"[answer {f'to {asked}' if asked else qid}] {chosen}" + (f' — "{comment}"' if comment and pressed else ""),
            "" if addressed and files_only else quoted_part(quiz), note,  # the recorded frame below names the part itself
            *missed, *about, whole,
            f"[recorded by the host, to {to}] {row.get('text')}" if addressed and files_only else "") if part)
    from ouroboros.answer_facts import host_written_card, question_text

    text = question_text(row, {**quiz, "options": _offered(quiz)} if provenance else quiz)
    # The council sees who wrote a card the host published under the asking task, as on its answer.
    host = provenance and host_written_card(quiz)
    return text + " (the question's and the options' words are the host's)" if host else text


def _line(number: int, row: dict) -> str:
    body = _quiz_text(row, provenance=True) if row.get("type") in {"quiz", "quiz_answer", "quiz_closed"} and isinstance(row.get("quiz"), dict) \
        else str(row.get("text") or "")
    reaction = row.get("reaction") if isinstance(row.get("reaction"), dict) else {}
    fact = str(reaction.get("words") or "")  # a reaction's labelled fact, beside the row's own words, never in them
    body = f"{body}\n{fact}" if body and fact else body or fact
    names = [next((str(a[k]) for k in _ATTACHMENT_NAME_KEYS if a.get(k)), "")
             for a in (row.get("attachments") or []) if isinstance(a, dict)]
    body = body.replace("\n", "\n  ") + (f" [attachments: {', '.join(n for n in names if n)}]" if any(names) else "")
    return f"{number} · {row.get('ts') or '-'} · {row.get('author') or '?'} · {body}"


def _gap_counts(own: dict) -> dict[str, int]:
    coverage = own.get("coverage") if isinstance(own.get("coverage"), dict) else {}
    counts: dict[str, int] = {}
    for section in coverage.values():
        if isinstance(section, dict):
            for gap in section.get("gaps") or []:
                kind = str(gap.get("kind") if isinstance(gap, dict) else gap)
                counts[kind] = counts.get(kind, 0) + 1
            if section.get("complete") is False:
                counts["mailbox_incomplete"] = counts.get("mailbox_incomplete", 0) + 1
    for key in ("room_gap", "ordering_gap"):
        if kind := str(coverage.get(key) or ""):
            counts[kind] = counts.get(kind, 0) + 1
    return counts


class RoomReading:
    """One pass over a recorded room snapshot, shared by every seat and every fit of an ask: the conversation as
    its numbered lines, the counts of what stays behind the pointer and the source's identity. It lives in memory
    for that ask; the snapshot itself stays the only stored copy of the room. ``managed``: a session reads the copy
    placed where a managed deployment's work engine runs (``session_copies``), never this computer's file."""

    def __init__(self, own: dict, *, managed: bool = False) -> None:
        self.own, self.managed, self.numbers, self.lines = own, managed, [], []
        self.gaps = _gap_counts(own)
        self.others = self.progress = 0
        for number, row in _snapshot_rows(own):
            if _is_conversation(row):
                self.numbers.append(number)
                self.lines.append(_line(number, row))
            else:
                self.others += 1
                self.progress += row.get("stream") == "progress"
        # Characters the newest k conversation lines take, each with its line break.
        self.newest = [0, *accumulate(len(line) + 1 for line in reversed(self.lines))]

    @cached_property
    def identity(self) -> dict:
        from ouroboros.tools.scope_required_sources import source_text_identity

        return source_text_identity(str(self.own.get("text") or "").encode("utf-8"))

    def located(self, own: dict) -> "RoomReading":
        """This reading for ``own``, the same snapshot as ``session_copies`` returned it, without a second pass."""
        other = copy.copy(self)
        other.own = own
        return other

    def session_file(self) -> str:
        """The file a session reads the whole snapshot from: its copy where a managed work engine runs, none without
        one (its ``session_gap``, or before it is placed), else this computer's file."""
        own = self.own
        if own.get("session_file") or own.get("session_gap") or self.managed:
            return str(own.get("session_file") or "")
        return str(own.get("file") or "")

    def view(self, keep: int | None = None) -> tuple[str, str, dict]:
        """The OWN ROOM DIALOGUE section, the OWN ROOM SNAPSHOT section and their facts.

        The first is the conversation as numbered readable lines and rides the packet's
        cache-stable prefix: its bytes change only when those rows do. The second follows the
        plan and carries what changes with every capture (the locator and its sha, the counts
        host rows grow, the gaps, the capture time, what is not inline and where the whole
        snapshot is read). ``keep`` limits the inline conversation to its NEWEST rows (all
        when None); every omitted row stays addressable by its snapshot line number.
        """
        from ouroboros.chat_chain import ROOM_RULE_GAPS

        own, total = self.own, len(self.lines)
        omitted = 0 if keep is None else total - min(keep, total)
        first = self.numbers[omitted] if omitted < total else None
        locator = str(own.get("locator") or f"chat:{own.get('chat_id')}")
        facts = {"source_sha256": own.get("sha256"), "snapshot_lines": int(own.get("lines") or 0),
                 "conversation_rows": total, "conversation_inline_rows": total - omitted,
                 "conversation_first_inline_line": first, "other_rows": self.others}
        # A placement failure can leave only the header. It still carries the gap and has an exact reader.
        placement_gap = any(kind in ROOM_RULE_GAPS for kind in self.gaps)
        if own.get("gap") or not own.get("text") or not (total or self.others or placement_gap):
            reason = str(own.get("gap") or "no snapshot rows")
            body = f"Explicit gap: own room source unavailable ({ROOM_RULE_GAPS.get(reason, reason)})."
            return ("## OWN ROOM DIALOGUE (exact recorded snapshot)\n\n" + body + "\n"), "", facts
        label = own.get("label") or own.get("chat_id")
        conversation_section = (
            f"## OWN ROOM DIALOGUE (exact recorded snapshot)\n\nRoom {label} · its conversation as numbered snapshot "
            "lines (the snapshot itself — locator, counts, capture time, where to read it whole — follows the plan "
            "under OWN ROOM SNAPSHOT).\n\n"
            + "\n".join(self.lines[omitted:]) + ("\n\n" if first is not None else "")
            + "Every inline line carries its snapshot line number, so a gap in the numbering is a row not shown. Both "
            "speakers keep their source and author; a peer suggestion is not an owner instruction.\n"
        )
        gaps = ", ".join(f"{ROOM_RULE_GAPS.get(kind, kind)}×{n}" for kind, n in self.gaps.items()) or "none"
        header = (f"Room {label} · locator `{locator}` · {facts['snapshot_lines']} snapshot "
                  f"lines, {own.get('bytes', '?')} bytes · {total} conversation rows, {self.others} other rows · "
                  f"gaps: {gaps}")
        cut = (f"; {omitted} earlier conversation rows before line {first} (exact omitted prefix: "
               f"`{locator}::lines=2-{first - 1}`)" if omitted and first is not None else
               f"; all {omitted} conversation rows (nothing fit inline; exact omitted prefix: "
               f"`{locator}::lines=2-{facts['snapshot_lines']}`)" if omitted else "")
        # A managed session reads its copy on the work engine (``session_copies``), or is told why there is none.
        read = self.session_file()
        session = (f"cannot reach it ({own['session_gap']}), so it asks for lines like a participant without tools"
                   if own.get("session_gap") else f"reads `{read}`" if read else
                   "reads a copy placed where the work engine runs when the ask is sent" if self.managed and own.get("file")
                   else "reads `(not persisted for this dry run)`")
        snapshot_section = (
            "## OWN ROOM SNAPSHOT (this ask)\n\n" + header + "\n\n"
            f"Captured {own.get('captured_at') or 'time unavailable'}. "
            f"Not inline: {self.progress} progress rows and {self.others - self.progress} host rows{cut}. The complete "
            f"snapshot `{locator}` ({facts['snapshot_lines']} lines) is in task custody: a session {session}; "
            "a native episode reads "
            f"read_file(root='artifact_store', path='{(own.get('source_ref') or {}).get('path') or ''}'); a participant "
            f"without tools asks for lines in prose, naming them (`{locator}::lines=A-B`) — the mind reads every reply "
            "and can attach them to its next ask. It holds one JSON record per line in time order after a header line, "
            "and the inline numbers are its line numbers. Read earlier ranges for context or contrary evidence. "
            "Later messages are not claimed reviewed by this snapshot.\n"
        )
        return conversation_section, snapshot_section, facts


def dialogue_view(own: dict, keep: int | None = None) -> tuple[str, str, dict]:
    """One view of one room; a caller that needs several takes them from one ``RoomReading``."""
    return RoomReading(own).view(keep)


def render_dialogue(manifest: Any, *, room: RoomReading | None = None, keep: int | None = None) -> tuple[str, str]:
    """The own room in a packet: the conversation (its ``keep`` newest rows, all when None), which precedes the
    plan, and this ask's snapshot facts with the related rooms (their ``last_active_at`` moves too), which follow it."""
    conversation, snapshot, _facts = (room or RoomReading(manifest.get("own_dialogue") or {})).view(keep)
    pointers = json.dumps(manifest.get("related_rooms") or [], ensure_ascii=False, default=str)
    if manifest.get("related_rooms_gap"):
        pointers = ("Explicit gap: the list of related rooms could not be checked in full.\n" + pointers
                    if manifest.get("related_rooms") else "Explicit gap: related rooms could not be checked.")
    related = ("## RELATED ROOMS (pointers only; ask in prose for a room you need — the mind can attach "
               "chat:<id>)\n\n" + pointers + "\n")
    return conversation, "\n".join(part for part in (snapshot, related) if part)


def fit_dialogue_view(packet: str, own: dict, capacity_chars: int, *, measure=len,
                      room: RoomReading | None = None, at: tuple[int, int] | None = None) -> tuple[str, dict]:
    """``packet`` with the largest NEWEST run of whole conversation rows its delivery's actual measure holds, and
    the facts of that final projection. ``at`` holds the offsets where the packet's assembly placed the two room
    sections (``plan_packet.participant_layout``), with no rows, as an ask renders them once for all its seats, or
    with every row. Only those sections are refilled, together, so a cut is named in the snapshot section with its
    exact line range; an objective, plan or evidence quoting an earlier brief's room sections keeps its bytes. A
    packet without verified seams stays as it is, with no row inline. Only the inline conversation yields room:
    governance, the operative inputs and the pointer stay intact, and progress and host rows are never inline.
    When even zero rows do not fit, the zero-row view is returned and the over-capacity core is left untrimmed."""
    room = room or RoomReading(own)
    for embedded in (0, None):
        conversation, snapshot, facts = room.view(embedded)
        if not snapshot or at is None:
            return packet, facts  # an unavailable room has no rows to choose from; a packet without seams takes none
        start, end = at
        if start + len(conversation) <= end and packet.startswith(conversation, start) and packet.startswith(snapshot, end):
            break
    else:
        return packet, room.view(0)[2]
    head, middle, tail = packet[:start], packet[start + len(conversation):end], packet[end + len(snapshot):]

    def shown(keep: int) -> tuple[str, dict]:
        conversation, snapshot, facts = room.view(keep)
        return "".join((head, conversation, middle, snapshot, tail)), facts

    # No measure charges less than one unit a character, so the rows' own length bounds the run worth measuring.
    spare = capacity_chars - measure(head + middle + tail)
    low, high, fitted = 0, max(0, bisect_right(room.newest, spare) - 1), None
    count = high  # the longest first: a conversation that fits whole is measured once
    while low < high:
        candidate = shown(count)
        if measure(candidate[0]) <= capacity_chars:
            low, fitted = count, candidate
        else:
            high = count - 1
        count = (low + high + 1) // 2
    return fitted or shown(0)


def session_input_limits(slots: list) -> dict:
    """Read the work engine's ASK budgets once, never for paid replay. Remote engines do not support plan threads."""
    from ouroboros.execution_domain import native_gateway
    from ouroboros.review_execution import session_route_for_review_slot
    from ouroboros.tools.plan_review_runtime import slot_is_session

    routes = {}
    for slot in slots:
        if slot_is_session(slot):
            try:
                route = session_route_for_review_slot(slot)
            except (ValueError, RuntimeError):
                continue  # The executor still owns the original typed route refusal.
            if not getattr(route, "engine", ""):
                routes[str(slot.slot_id)] = route.route_id
    if not routes:
        return {}
    gateway = None
    try:
        gateway = native_gateway()
        limits = gateway.ask_input_limits()
        return {sid: dict(limits[route]) for sid, route in routes.items() if route in limits}
    except Exception:
        return {}  # Discovery failure cannot invent a limit or remove a working route.
    finally:
        if gateway is not None:
            gateway.close()


def seat_line(seat_id: str) -> str:
    """Each send ends with its own seat, after the cache-stable prefix, so a participant knows which seat it answers as."""
    return f"\n## YOUR PANEL SEAT\n\n`{seat_id}`\n"


def dialogue_slot_inputs(slots: list, *, system_prompt: str, user_content: str,
                         session_task: str, manifest: dict, slot_messages: dict,
                         native_mandatory_chars: int, data_root: Any = "",
                         session_root: str = "", task_id: str = "",
                         session_limits: dict | None = None, output_contract: str,
                         room: RoomReading | None = None, seams: tuple[int, int] | None = None) -> dict:
    """Project one participant set's delivery for an ask.

    ``output_contract`` is the reply contract the request policy and every retrieving
    seat's first send carry (``plan_packet.PLAN_REPLY_CONTRACT``). ``room`` is the ask's one
    reading of ``manifest["own_dialogue"]``, taken here when the caller holds none. ``seams``
    are ``user_content``'s room seams from its assembly; a retrieving seat's task ends with
    that content, so its seams sit as far in as its frame is long. Without them no row is inline.

    Each slot's fit lands in ``dialogue_delivery``; a session slot with an engine bound also
    records ``input_limit`` (the bound, ``prompt_chars``, ``fits``). ``slot_prompt_chars`` and
    ``prompt_chars`` are layout estimates in characters: a packet seat's messages, a native
    seat's first send, a session seat's prompt plus the instruction room it keeps (a writable
    seat's own checking instructions are written at dispatch).
    """
    from ouroboros.tools.plan_review_runtime import (
        PLAN_REVIEW_MAX_TOKENS, ROOM_SNAPSHOT_ROLE, packet_input_limits, slot_retrieves, slot_is_session)
    from ouroboros.tools.review_brief_coupling import SESSION_INLINE_DIFF_CEILING_CHARS
    from ouroboros.tools.review_synthesis import build_plan_review_messages, per_slot_input_token_limits
    from ouroboros.tools.plan_packet import plan_user_stable_len

    contract = str(output_contract)
    from ouroboros.review_native_episode import review_native_transcript_bound, native_landing_at, native_first_send_chars
    from ouroboros.reviewer_window import resolve_reviewer_window, reviewer_window_binding
    from ouroboros.review_execution import _messages_char_count
    from ouroboros.review_session_preparation import (
        ENGINE_POST_BODY_BYTES, render_review_session_prompt, session_instruction_chars, session_post_bytes)
    from types import SimpleNamespace

    own = manifest.get("own_dialogue") or {}
    room = room or RoomReading(own)
    messages, tasks, lengths, coverage, restarted = dict(slot_messages), {}, {}, {}, {}
    limits = packet_input_limits(slots)
    # What each retrieving reviewer may read of the room: the snapshot declared as an OBSERVED
    # source (never a required manifest, which would order multi-MB reads), so the host's or
    # the harness journal's fold records per-reviewer coverage as a fact.
    observed = ([{"root": "artifact_store", "path": own["source_ref"]["path"], "file": own["file"], "observed_role": ROOM_SNAPSHOT_ROLE,
                  **room.identity}]
                if own.get("source_ref") and own.get("file") else [])
    shift = len(session_task) - len(user_content)  # a retrieving seat's task is its frame, then this same content
    task_seams = (seams[0] + shift, seams[1] + shift) if seams and session_task.endswith(user_content) else None
    for slot in slots:
        sid = str(slot.slot_id)
        seat = seat_line(sid)
        if not slot_retrieves(slot):
            capacity = int(limits[sid]) * 4
            existing = messages.get(sid)
            if existing:
                # Continuation history is already exact; only this turn's new
                # automatic source can shrink, never its prior paid inputs.
                total = _messages_char_count(existing)
                view, coverage[sid] = fit_dialogue_view(user_content, own, capacity - total + len(user_content) - len(seat),
                                                        room=room, at=seams)
                continued = [{**m, "content": view + seat} if i == len(existing) - 1 and m.get("role") == "user" else dict(m)
                             for i, m in enumerate(existing)]
                if _messages_char_count(continued) <= capacity:
                    messages[sid] = continued
                else:
                    # The prior transcript plus this packet exceeds this slot's window: the slot
                    # goes out FRESH (disclosed on its row) instead of being dropped as oversize.
                    existing = None
                    restarted[sid] = "prior_transcript_exceeds_slot_window"
            if not existing:
                view, coverage[sid] = fit_dialogue_view(user_content, own, capacity - len(system_prompt) - len(seat),
                                                        room=room, at=seams)
                messages[sid] = build_plan_review_messages(system_prompt, view + seat, plan_user_stable_len(view))
            lengths[sid] = _messages_char_count(messages[sid])
        elif not slot_is_session(slot):
            # Initial layout only: an irreducible brief remains sendable and
            # every omitted dialogue range retains its exact readable source.
            bound = review_native_transcript_bound(slot.model, output_reserve=PLAN_REVIEW_MAX_TOKENS,
                                                   mandatory_read_chars=native_mandatory_chars,
                                                   **reviewer_window_binding(slot))
            governance_read = max(0, native_mandatory_chars - len(session_task))
            def first_send(task):
                return native_first_send_chars(session_root, surface="plan_review", role_hint=slot.role_hint,
                    slot_id=sid, session_task=task, output_contract=contract, task_id=task_id)
            tasks[sid], coverage[sid] = fit_dialogue_view(session_task + seat, own,
                native_landing_at(bound) - governance_read - 1, measure=first_send, room=room, at=task_seams)
        else:
            # Three facts bound this layout, none standing in for another: the model's window, the engine's
            # declared turn text (prompt and instructions) and the bytes its daemon takes in one POST. Only the
            # inline projection yields to them: its complete source stays in task custody.
            bound = (session_limits or {}).get(sid)
            resolved = resolve_reviewer_window(slot.model, **reviewer_window_binding(slot))
            known = resolved.window_record is not None and resolved.window_record.boundary is not None
            if known:
                limit = per_slot_input_token_limits([slot.model], context_window=resolved.sizing_window(), slots=[slot],
                                                    output_reserve=PLAN_REVIEW_MAX_TOKENS, tokenizer_margin=155_000)
                capacity = int(limit[sid]) * 4
            else:
                # No window is guessed for a harness that evidences none: its first send keeps the ceiling a
                # review brief inlines for one, and an over-ceiling core is still sent.
                capacity = SESSION_INLINE_DIFF_CEILING_CHARS
            # The model window alone cannot tell us how much text the harness accepts in one turn.
            capacity = min(capacity, bound["prompt_budget"] if bound else SESSION_INLINE_DIFF_CEILING_CHARS)
            request = SimpleNamespace(surface="plan_review", policy={"output_contract": contract})
            instructions = session_instruction_chars(slot)
            def session_prompt(task):
                return render_review_session_prompt(request, slot, task.strip())
            def session_chars(task):
                return len(session_prompt(task)) + instructions
            def post_bytes(task):
                return session_post_bytes(session_prompt(task), instructions)
            tasks[sid], coverage[sid] = fit_dialogue_view(session_task + seat, own, capacity, measure=session_chars,
                                                          room=room, at=task_seams)
            if post_bytes(tasks[sid]) > ENGINE_POST_BODY_BYTES:  # a wide known window can hold more than one POST
                tasks[sid], coverage[sid] = fit_dialogue_view(session_task + seat, own, ENGINE_POST_BODY_BYTES,
                                                              measure=post_bytes, room=room, at=task_seams)
            # A seat without a copy where it runs is named no file it cannot reach: its gap says why.
            coverage[sid].update(window=resolved.sizing_source if known else "unknown", file=room.session_file(),
                                 **({"session_gap": own["session_gap"]} if own.get("session_gap") else {}))
            if bound:
                coverage[sid]["input_limit"] = {**bound, "prompt_chars": session_chars(tasks[sid]),
                                                "fits": session_chars(tasks[sid]) <= bound["prompt_budget"]}
        if slot_retrieves(slot):
            lengths[sid] = (first_send(tasks.get(sid, session_task)) if not slot_is_session(slot)
                            else session_chars(tasks.get(sid, session_task)))
        if sid in coverage:
            coverage[sid]["delivery"] = ("delegated_session" if slot_is_session(slot) else
                                         "native_retrieving" if slot_retrieves(slot) else "packet")
    return {"slot_messages": messages, "slot_session_tasks": tasks, "slot_prompt_chars": lengths,
            "packet_sizing": {slot.slot_id: (slot, limits[slot.slot_id]) for slot in slots if slot.slot_id in limits},
            "dialogue_delivery": coverage, "continuation_restarted": restarted,
            "native_mandatory_read_chars": native_mandatory_chars,
            "request_policy": {"output_contract": contract,
                               "native_data_root": str(data_root),
                               "native_mandatory_read_chars": native_mandatory_chars,
                               **({"observed_sources": observed} if observed else {})}}
