"""Keep a late answer and its original conversation together across an update or Restart."""

from __future__ import annotations

import logging
import subprocess
from typing import Any

from ouroboros.answer_facts import AFTER_ANSWER, ANSWER_INTERVAL, WAITING_ANSWER_SEQ as WINDOW, waiting_answer_binding

log = logging.getLogger(__name__)
QUIZ_READER = "update_quiz_interval_reader"
_MIRRORS = "_update_quiz_mirrors"
_READER_PATH = "supervisor/update_quiz_turn.py"


def _has_reader(source: bytes | None) -> bool:
    return f'QUIZ_READER = "{QUIZ_READER}"'.encode("ascii") in (source or b"").splitlines()


def target_reads_quiz_interval(repo, commit: str) -> bool:
    """The exact target opts in beside its interval reader, not by version or ancestry."""
    from ouroboros.store_switch import target_file_bytes

    try:
        return bool(commit and _has_reader(target_file_bytes(repo, commit, _READER_PATH)))
    except (OSError, ValueError, subprocess.SubprocessError):
        return False


def landed_quiz_boot(status: str, tx: dict) -> bool:
    from ouroboros.server_process import server_source_baseline

    return (status == "valid" and tx.get("phase") == "pending_boot_smoke"
            and bool(tx.get("attempt_id") and tx.get("merge_commit"))
            and server_source_baseline() == tx["merge_commit"])


def bind_apply_quiz_reader(commit: str) -> None:
    """Add only eligible seeds to this Apply's receipt once the exact next tree is known."""
    from ouroboros.server_control import panic_termination_requested
    from supervisor import git_ops, workers
    from supervisor.restart_retention import name_late_returns

    return_id = workers._repo_writer_return_id
    if return_id and not panic_termination_requested() and target_reads_quiz_interval(git_ops.REPO_DIR, commit):
        name_late_returns(git_ops.DRIVE_ROOT, return_id, quiz_reader=True)


def checkout_reads_quiz_interval(root, repo) -> bool:
    """Attest the code that would start after the checkout, before any shutdown grace.

    A checkout's deferred switch can still refuse at exit. A package always starts its own files again.
    Read the module the next interpreter will import, without starting Git or importing that body.
    """
    from pathlib import Path

    from ouroboros.launch_roots import packaged_body
    from ouroboros.server_control import panic_termination_requested
    from ouroboros.store_switch import INTENT_REL

    try:
        if panic_termination_requested() or not repo:
            return False
        if not packaged_body(repo):
            try:
                (Path(root) / INTENT_REL).lstat()
            except FileNotFoundError:
                pass
            else:
                return False
        source = Path(repo) / _READER_PATH
        if not source.is_file():
            return False
        with source.open("rb") as stream:
            return _has_reader(stream.read(4096))
    except (OSError, ValueError):
        return False


def requires_quiz_reader(task: dict) -> bool:
    from ouroboros.owner_words import FIELD

    if not isinstance(task, dict) or not isinstance(metadata := task.get("metadata"), dict):
        return False
    if WINDOW in metadata:
        return True
    # Continue and children carry the restrictions by value, without the opening sequence.
    continuation = metadata.get("continuation")
    sources = continuation.get("owner_sources") if isinstance(continuation, dict) else None
    sources = sources if isinstance(sources, dict) else {}
    start = sources.get("start")
    return (isinstance(original := sources.get("original"), dict) and bool(original.get(AFTER_ANSWER))
            or any(isinstance(rows, list) and any(isinstance(row, dict) and row.get(AFTER_ANSWER) for row in rows)
                   for rows in (metadata.get(FIELD), metadata.get("owner_corpus"), sources.get("later"),
                                start.get("answers") if isinstance(start, dict) else None)))


def planned_update_quiz_return() -> tuple[str, bool]:
    """Reuse the assisted Apply's return; obtain the actual resolved tree once, before taking the cut."""
    from ouroboros.server_control import panic_termination_requested
    from ouroboros.server_restart import agent_restart_snapshot
    from supervisor import git_ops, restart_retention, workers
    from supervisor.update_merge import assisted_writer_gate_reason, read_update_tx_strict

    if panic_termination_requested():
        return "", False
    batch = restart_retention._update_returns
    batch.pop("assisted_restart", None)  # a failed final snapshot can leave the same request pending
    gate_id = workers._repo_writer_return_id
    try:
        status, tx = read_update_tx_strict()
    except (OSError, RuntimeError, ValueError):
        return gate_id, False
    restart = agent_restart_snapshot()
    if gate_id or status != "absent":
        own = assisted_quiz_return(status, tx, restart)
        # Reuse this verified Apply and ready request. A held gate alone can outlive a failed update.
        if (own and gate_id and batch.get("interrupted_calls")
                and workers._repo_writer_gate_reason == assisted_writer_gate_reason(tx)):
            batch["assisted_restart"] = own
        return gate_id or own, bool(own and checkout_reads_quiz_interval(git_ops.DRIVE_ROOT, git_ops.REPO_DIR)
                                   and target_reads_quiz_interval(git_ops.REPO_DIR, tx.get("merge_commit", "")))
    # The bound adoption lands after this process exits. If arming refuses, the
    # serving checkout remains, so both possible code readers must understand it.
    root, repo = git_ops.DRIVE_ROOT, git_ops.REPO_DIR
    if not checkout_reads_quiz_interval(root, repo) or panic_termination_requested():
        return "", False
    from ouroboros.body_adoption import candidate_file_state

    try:
        state, raw = candidate_file_state(root, _READER_PATH)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
        return "", False
    return "", state in {"none", "untouched"} or state == "changed" and _has_reader(raw)


def assisted_quiz_return(status: str, tx: dict, restart: dict) -> str:
    """A recovered assisted resolver has no local Apply ID. Its exact ready Restart owns the cut."""
    task_id, request_id = restart.get("task_id"), restart.get("request_id")
    return str(request_id) if (task_id and request_id and restart.get("status") == "ready" and status == "valid"
        and tx.get("phase") == "pending_boot_smoke" and tx.get("pre_restart_smoke") == "passed"
        and tx.get("task_id") == task_id and tx.get("attempt_id") and tx.get("merge_commit")) else ""


def _opening(root, task: dict):
    from ouroboros.dialogue_store import accepted_row
    from ouroboros.owner_quiz import late_answer_ref, proven_publication
    from ouroboros.owner_relay import owner_row_source

    ref = task.get("origin_message_ref") or {}
    chat, message = ref.get("chat_id"), ref.get("client_message_id")
    stored = accepted_row(root, chat, message) if message else None
    late = late_answer_ref(task["metadata"].get("late_answer")) or {}
    if (stored is None or not late.get("answer_snapshot") or not ref.get("row_sha256")
            or proven_publication(late["answer_snapshot"]["quiz"]) != chat
            or owner_row_source(stored.row)[0] != ref or late_answer_ref(stored.row.get("late_answer")) != late):
        raise ValueError("the accepted quiz opening does not match")
    if chat != task["chat_id"]:
        from ouroboros.project_placement import applied_placement
        from ouroboros.projects_registry import project_binding_for_task

        binding = project_binding_for_task(root, task["id"], strict=True) or {}
        if (not binding.get("placement_admission") or binding.get("source_ref") != ref
                or binding["bound_at"] != applied_placement(task)
                or (binding["project_id"], binding["project_chat_id"]) != (task.get("project_id"), task["chat_id"])):
            raise ValueError("the quiz turn has no matching Project move")
    return stored


def remember_answer(root, task: dict, opening) -> None:
    """Before publication, outside Q. The task can move to another room before its first step."""
    from ouroboros.owner_relay import source_words

    metadata = task["metadata"]
    if words := source_words(opening.row):
        metadata["origin_message_text"] = words  # the cross-room binding requires the verified original
    metadata[WINDOW] = opening.seq
    # An accepted withdrawal survives the owner turning off the bridge before the next boot.
    try:
        metadata[_MIRRORS] = list(_owner_phone_rooms(root).items())
    except (OSError, RuntimeError, ValueError):
        metadata[_MIRRORS] = None  # still queue the answer; no inference from an incomplete interval


def prepare_quiz_intake(root, task: dict, *, live: bool = False) -> bool:
    """The same interval follows an assisted turn whether a worker takes it here or after Restart."""
    from ouroboros.server_control import panic_termination_requested
    from supervisor.active_activity import reply_expected
    from supervisor.conversation_lane import prepare_waiting_project, stamp_conversation_seed

    opening = None
    try:
        opening = _opening(root, task)
        if not live:
            prepare_waiting_project(root, task)
            task["drive_root"] = str(root)
            stamp_conversation_seed(task, opening.row["client_message_id"], quiet=False,
                                    reply_expected=reply_expected(task), census={})
        remember_answer(root, task, opening)
        return True
    except (OSError, ValueError, RuntimeError, KeyError, TypeError):
        log.warning("Update quiz %s: opening not confirmed", task["id"], exc_info=True)
        if not panic_termination_requested():
            _notice(root, task, verified_opening=opening is not None)
        return False


def defer_quiz_turn(root, task: dict, return_id: str | None) -> None:
    """Enter normal durable queue custody once, never replaying an uncertain save or an already-entered turn."""
    from ouroboros.server_control import panic_termination_requested
    from supervisor import queue

    if not prepare_quiz_intake(root, task) or panic_termination_requested():
        return
    try:
        row = queue.enqueue_with_admission_receipt(task, durable=True, update_return_id=return_id or "")
    except (OSError, ValueError, RuntimeError):
        log.warning("Update quiz %s: queue admission not confirmed", task["id"], exc_info=True)
        row = {"_admission_uncertain": True}
    if row.get("_admission_uncertain"):
        _notice(root, task, "Your answer was saved. It’s unclear whether the task was queued. Check its status after the update.")
    elif row.get("_admission_blocked"):
        _notice(root, task)
    elif not panic_termination_requested():
        # A cut behind this admission normally sees the row itself. If the Update already prepared its cut,
        # extend that same transaction by this one row; never replace a later door's or an acknowledged receipt.
        named = _name_late_row(root, row, return_id) if return_id else False
        if return_id is None:
            message = "Your task is saved and can start once this update finishes."
        elif named is None:
            message = ("Your task is saved. After the update, check whether it needs Resume. "
                       "Do not resume it on an older version.")
        else:
            message = "Your task is saved. After the update, check whether it needs Resume."
        _notice(root, task, "" if named else message, saved=True)


def _name_late_row(root, row: dict, return_id: str) -> bool | None:
    """Confirm this saved row in the same Apply's prepared receipt, extending it if needed.

    An absent pointer proves no return: the first cut may already have left the still-writing row out.
    The Apply's own late selection can name it later, without a second enqueue here.
    """
    from ouroboros import delegate_restart_records as records
    from supervisor.restart_retention import prepare_restart_returns

    try:
        receipt = records.RestartLook(root).decision()
        if (receipt.get("transaction_id"), receipt.get("status")) == (return_id, "prepared"):
            if receipt.get(QUIZ_READER) is False:
                return None  # this Apply has not yet proved a compatible reader
            if row["id"] not in receipt.get("queue_ids", ()):
                prepare_restart_returns(root, {}, [row], transaction_id=return_id, extension_only=True)
            saved = records.RestartLook(root).decision()
            return ((saved.get("transaction_id"), saved.get("status")) == (return_id, "prepared")
                    and row["id"] in (saved.get("queue_ids") or ()))
    except (OSError, ValueError, RuntimeError):
        log.warning("Update quiz %s: late restart return not confirmed", row["id"], exc_info=True)
    # The queue already owns the row. A boot without proof holds it for Resume; no second enqueue.
    return False


def _notice(root, task: dict, template: str = "", *, saved: bool = False, verified_opening: bool = False) -> None:
    """Send the queue receipt; callers may supply only a fixed host-authored English template."""
    from ouroboros.chat_references import TELEGRAM_SOURCE, reply_transport_from_metadata
    from ouroboros.host_notice import carried, phrase
    from ouroboros.task_finalization import host_operation_reply_kwargs
    from supervisor import workers

    meta = task["metadata"]
    try:
        task_id = str(task["id"])
        transport = reply_transport_from_metadata(root, meta, anchor=False)
        block = ((meta.get("late_answer") or {}).get("answer_snapshot") or {}).get("quiz") or {}
        local_only = block.get("answer_source") == TELEGRAM_SOURCE and not transport
        source_verified = verified_opening or WINDOW in meta
        ack = host_operation_reply_kwargs(task.get("origin_message_ref") if source_verified else None,
            client_message_id=str(meta.get("client_message_id") or ""), transport=transport)
        if saved:
            # A real Reply quotes this durable row (including from a mirrored bot message), not its display text.
            ack.setdefault("progress_meta", {}).update(about_work_task_id=task_id,
                                                       row_client_message_id=f"update-quiz-queued:{task_id}")
        if saved or template:
            text, said = phrase("restart_notice" if saved else "task_start_unconfirmed",
                                template or "Your task is queued for after the update.")
            workers.send_with_budget(task["chat_id"], text,
                                     task_id=task_id, role="system", require_write=saved, local_only=local_only,
                                     **carried(ack, said),
                                     system_type="restart_notice" if saved else "task_start_unconfirmed")
        else:
            # The task is only the subject of this refusal. The bus can quote the verified answer without a launch.
            text, said = phrase("task_not_started", "Your answer was saved, but the task was not queued. "
                                "You can write your current instructions in the chat.")
            workers.send_with_budget(task["chat_id"], text,
                                     task_id=task_id if source_verified else "",
                                     role="system", system_type="task_not_started", local_only=local_only,
                                     **carried(ack, said))
    except (OSError, ValueError, RuntimeError):
        log.warning("Update quiz %s: notice not delivered", task["id"], exc_info=True)


def _owner_phone_rooms(root) -> dict[int, str]:
    """The native bridge's current bot and its private chat, even before an owner command reaches the core."""
    import json
    from pathlib import Path

    from ouroboros.chat_references import bundled_bridge
    from ouroboros.contracts.skill_payload_policy import skill_state_dir_path
    from ouroboros.telegram_owner_bot import owner_bridge_bot_id
    from supervisor.state import control_in_copy

    if not bundled_bridge(root) or not (bot := owner_bridge_bot_id(root, strict=True)):
        return {}
    root = Path(root)
    path = skill_state_dir_path(root, "telegram") / "settings.json"
    try:
        settings = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        settings = {}
    if not isinstance(settings, dict):
        raise ValueError("the owner bridge's binding is unreadable")
    pinned = str(settings.get("TELEGRAM_CHAT_ID") or "").strip()
    if pinned.isdigit() and int(pinned) > 0:
        return {int(pinned): bot}
    # Older owner bridges may have bound the owner in the core instead of the skill record.
    state = root / "state" / "state.json"
    return {room: bot for key in ("owner_external_chat_id", "owner_chat_id")
            if (room := control_in_copy(state, key)[1]) and type(room) is int and room > 1}


def _reply_matches(reply, origin, late, linked, notice):
    from ouroboros.chat_chain import _FULL_DIGEST

    target = reply.get("chat_id"), reply.get("row_sha256")
    if type(target[0]) is not int or not isinstance(target[1], str) or not _FULL_DIGEST.fullmatch(target[1]):
        return False
    if target in linked:
        return True  # the chain leads back to a verified anchor, not merely to ambient words
    if target[0] != origin["chat_id"]:
        return False
    return (target[1] == origin["row_sha256"]
            or (reply.get("task_id"), reply.get("quiz_id")) == (late["task_id"], late["quiz_id"])
            or reply.get("kind") == "system" and not reply.get("quiz_id") and notice(reply))


def _linked_owner_pair(state: dict) -> tuple[int, int] | None:
    from ouroboros.server_control import external_owner_binding
    from supervisor.state import control_value

    known, external_user, pair = external_owner_binding(state)
    if not known or external_user is not None or control_value(state, "owner_external_chat_id") != (True, None):
        return pair if known else None
    # A headless owner's first ordinary message can bind the primary pair before any command.
    user_known, user = control_value(state, "owner_id")
    chat_known, chat = control_value(state, "owner_chat_id")
    return (user, chat) if user_known and chat_known and type(user) is type(chat) is int else None


def post_answer_context(root: Any, task: dict) -> list[dict]:
    """Read the published answer's rooms, plus verified Replies from Main, its display Project or a bound transport.

    The interval opens at acceptance (the winner's chat cursor), not at the forwarded row that speaks it:
    a delayed or retried delivery leaves words accepted in between. The row keeps the turn's identity. A row
    accepted but not yet routed is already recorded. `answer_room` attests intake scope for the retained reader, without
    reopening the chat or settings later. The browser's mirrored question uses the original publication row's address.
    Outside the direct rooms, only links to this decision, its saved notice or a chain back to one of them count.
    A message they forwarded holds another author's words and limits nothing.
    """
    from functools import lru_cache

    from ouroboros.chat_chain import row_address
    from ouroboros.chat_references import TELEGRAM_SOURCE, accepted_work_card, proven_address
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.dialogue_store import inbound_since, rows_by_client_id
    from ouroboros.dialogue_provenance import excerpt_citation, row_provenance
    from ouroboros.owner_quiz import accepted_telegram_surface
    from ouroboros.owner_relay import owner_row_source, owner_text
    from ouroboros.owner_words import owner_row
    from ouroboros.places import forwarded_row
    from ouroboros.project_admission import reserved_rooms
    from ouroboros.projects_registry import RoomResolver
    from supervisor.message_origin import _owner_chat

    opening = _opening(root, task)
    if opening.seq != task["metadata"][WINDOW]:
        raise ValueError("the accepted quiz position changed")
    chat = opening.row["chat_id"]
    late = opening.row["late_answer"]
    block = late["answer_snapshot"]["quiz"]
    start = block.get("answer_chat_start")
    if type(start) is not int or not 0 <= start <= opening.seq:
        raise ValueError("the accepted answer has no verified starting position")
    surface = accepted_telegram_surface(block)
    if block.get("answer_source") == TELEGRAM_SOURCE and not surface:
        raise ValueError("the accepted Telegram answer has no verified source chat")
    phone = int(surface["conversation_id"]) if surface else None
    mirrors = task["metadata"].get(_MIRRORS, [])
    if mirrors is None:
        raise ValueError("the queue could not confirm this answer's mirror destinations")
    addresses = set(_owner_phone_rooms(root).items()) | {(room, bot) for room, bot in mirrors}
    owners = {room for room, _ in addresses}
    projects = {row["id"]: row for row in reserved_rooms(root)}
    project_chats = {row["chat_id"] for row in projects.values()}
    main = chat == WEB_UI_CHAT_ID or (chat not in project_chats
                                      and (chat in owners or chat == phone or _owner_chat(root, chat)))
    direct_rooms = {chat, WEB_UI_CHAT_ID} if main else {chat}
    rooms = RoomResolver(root, strict=True, reserved=projects)
    waiting_display = rooms(task["id"])
    displays = {rooms(late["task_id"]), waiting_display} - {0}
    app_rooms = direct_rooms | {WEB_UI_CHAT_ID} | displays
    chats = app_rooms | owners | ({phone} if phone is not None else set())
    linked_owner = None
    if chat == WEB_UI_CHAT_ID:
        from supervisor.state import CURRENT_QUALITIES, read_state

        state = read_state(root)
        if state.quality in CURRENT_QUALITIES and (pair := _linked_owner_pair(state.projection())):
            sender, external_room = pair
            if sender > 0 and external_room > WEB_UI_CHAT_ID and external_room not in project_chats:
                linked_owner = pair
                chats.add(external_room)  # only linked Replies, not that room's ambient text

    @lru_cache(maxsize=1)
    def queued_notice_digest():
        rows = rows_by_client_id(root, f"update-quiz-queued:{task['id']}", chat_id=chat, limit=2)
        if len(rows) == 1 and rows[0].seq >= start:
            row = rows[0].row
            if row.get("type") == "restart_notice" and row.get("about_work_task_id") == task["id"]:
                return row_address(row)["row_sha256"]
        return None

    def notice(reply):
        return reply.get("task_id") == task["id"] and reply["row_sha256"] == queued_notice_digest()

    result, admitted, linked = [], set(), set()
    for stored in inbound_since(root, chats, start):
        row = stored.row
        if (not (row.get("ingress_process") or row.get("dequeued_inject") is True)
                or row.get("late_answer") or row.get("card_press")
                or row.get("execution_transport") or row.get("host_fact") or row.get("ui_control")
                or row_provenance(row) == "place"
                or not owner_row(row, root)):
            continue
        room, transport = row["chat_id"], row.get("source")
        if transport == TELEGRAM_SOURCE:
            address = proven_address(row)
            if not address or row.get("user_id") != room or (
                    address != surface and (room, address["bot_id"]) not in addresses):
                continue
            unquoted = main or address == surface
        elif room in app_rooms and transport == "web" and row.get("user_id") == WEB_UI_CHAT_ID:
            unquoted = room in direct_rooms
        elif isinstance(transport, str) and transport.startswith("skill:") and len(transport) > len("skill:"):
            # Host Service inject qualifies by the existing grant, not the slash-command binding.
            if room not in app_rooms and (row.get("user_id"), room) != linked_owner:
                continue
            unquoted = room in direct_rooms
        else:
            continue
        reply = row.get("reply_to") or {}
        if not isinstance(reply, dict) or reply.get("unresolved"):
            if not unquoted:
                continue  # a different room has no proven link to this answer
            raise ValueError("an accepted Reply in the interval has no verified target")
        exact = bool(reply) and _reply_matches(reply, task["origin_message_ref"], late, linked, notice)
        if not exact and room == waiting_display and room != chat and (card := accepted_work_card(reply)):
            # It is the waiting work's card, not a second row for the original question.
            exact = card["address"] == f"task:{task['id']}" and card.get("chat_id") in (chat, waiting_display)
        local = unquoted and (not reply or (reply.get("chat_id"), reply.get("row_sha256")) in admitted
                              or reply.get("chat_id") == chat and not reply.get("quiz_id")
                              and task["id"] in (reply.get("work_task_id"), reply.get("task_id")))
        if not (exact or local):
            continue
        words = owner_text(row)
        if words:
            source, _ = owner_row_source(row)
            key = room, source["row_sha256"]
            admitted.add(key)
            if exact:
                linked.add(key)
            if forwarded_row(row):
                continue  # another author's words limit nothing; a Reply through this message keeps its link
            result.append({"text": words, "row_sha256": source["row_sha256"], "ts": source["ts"], "chat_id": room,
                           "answer_room": chat, **({"reply_to": {"address": target, "author": reply.get("author_label")}}
                                                   if (target := reply.get("address")) else {}),
                           **({"reply_citation": citation} if (citation := excerpt_citation(reply)) else {})})
    return result


def append_post_answer_context(ctx, messages: list) -> None:
    """Freeze the one live interval on the first decision input, after the ordinary start context was built."""
    from ouroboros.schedule_contract import local_quiz_opening_metadata

    metadata = local_quiz_opening_metadata(getattr(ctx, "task_metadata", None) or {})
    if WINDOW not in metadata:
        return
    from ouroboros.tool_access import canonical_data_root
    from supervisor.worker_chat_lane import ConversationRefusal

    origin = metadata.get("origin_message_ref") or {}
    binding = waiting_answer_binding(ctx.task_id, metadata, origin)
    saved = getattr(ctx, "_update_quiz_post_answer", None) or {}
    if saved.get("binding") == binding and isinstance(saved.get("rows"), list):
        rows = saved["rows"]
    else:
        try:
            rows = post_answer_context(canonical_data_root(ctx), {
                "id": binding["task_id"], "metadata": metadata, "origin_message_ref": origin,
                "chat_id": getattr(ctx, "current_chat_id", None) or origin["chat_id"],
                "project_id": getattr(ctx, "project_id", None),
            })
            ctx._update_quiz_post_answer = _retain_interval(ctx, binding, rows)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            raise ConversationRefusal("update_quiz_context_unavailable",
                "Your answer was saved, but the task could not check for newer words. It did not run. "
                "You can write your current instructions in the chat.") from exc
    metadata["late_answer"] = {**metadata["late_answer"], AFTER_ANSWER: rows}
    if rows:
        from ouroboros.answer_facts import answer_limits_text, waiting_answer_context
        from ouroboros.context_budget import OWNER_WORDS_KIND, bound_host_row

        carried = waiting_answer_context(metadata)
        if len(carried) != len(rows):
            raise ConversationRefusal("update_quiz_context_unavailable", "The saved messages could not be read, so the "
                                      "task did not run. You can write your current instructions in the chat.")
        frame = answer_limits_text({"late_answer": metadata["late_answer"], AFTER_ANSWER: carried})
        protected = bound_host_row(OWNER_WORDS_KIND, "[SYSTEM NOTICE]\n" + frame)
        if protected not in messages:  # reassert once if a previously untyped checkpoint lost the row
            messages.append(protected)


def _retain_interval(ctx, binding: dict, rows: list) -> dict:
    """Publish the observed words (including a proved empty interval) before sending a decision input."""
    from ouroboros.task_store import patch_document
    from ouroboros.task_results import STATUS_RUNNING
    from ouroboros.tool_access import canonical_data_root

    saved = {"binding": binding, "rows": rows}

    def retain(current):
        metadata = current.get("metadata") or {}
        origin = current.get("origin_message_ref") or metadata.get("origin_message_ref")
        # An initial direct carrier has no queue attempt on its input and records physical attempt zero.
        attempt = 0 if ctx.task_attempt is None else ctx.task_attempt
        if (current.get("status") != STATUS_RUNNING or current.get("task_attempt") != attempt
                or WINDOW not in metadata or waiting_answer_binding(ctx.task_id, metadata, origin) != binding):
            raise ValueError("the waiting answer's own task or attempt is not current")
        return None if current.get(ANSWER_INTERVAL) == saved else {**current, ANSWER_INTERVAL: saved}

    current = patch_document(canonical_data_root(ctx), ctx.task_id, retain)
    if current.get(ANSWER_INTERVAL) != saved:
        raise ValueError("the waiting answer interval was not retained")
    return saved
