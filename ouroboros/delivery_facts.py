"""One-shot facts at the finish door and the answer they returned (leaf of ``loop_delivery``).

The pre-delivery notice, a red check, children's results and a result review's outcome each return an answer once.
Like an owner follow-up they leave the next answer fresh: prose after them is a whole answer of its own, without a
selection only ``finish_task`` could make (on the stand Qwen3.5-9B repeated its report instead, and its turn never
ended). Three rules keep that honest for every model:

* the text the model wrote to the person never disappears: when a later final (prose, a selection or a forced
  answer) replaces the answer the facts returned, that answer is shown as an interim message first, unless the new
  answer is it or contains it whole, and the task's result keeps it apart from the final's bytes for its readers
  outside the room (``DISPLACED_ANSWER_KEY``);
* prose after a silent selection inherits silence unless the human is owed a reply and the run has no place
  binding. A new ``finish_task`` without ``silent`` follows normal delivery rules. A records-only place keeps the
  answer without posting it;
* work after the facts (evidence changed) leaves the next prose a fresh answer bound to the new evidence; a selection
  by ``answer_sha256`` names the old answer with its old evidence, so changed evidence returns once and a repeated
  selection then delivers until new work.
Real debts (owner mail, a skill action, handover, plan, services) and an armed episode hold as before; a result
review holds none since Blocking left the product (#3418).
"""
from __future__ import annotations

import json
import logging
import re
from typing import Any, Dict, List

from ouroboros.attachment_access import file_receipt

log = logging.getLogger(__name__)

FACTS_NOTED_CONTROL = "delivery_facts_noted"
FACTS_NOTED_LINE = "Your next answer needs no separate selection: write the whole answer."
FACTS_NOTED_QUIET = (" You chose silence: prose stays quiet unless you owe your human a reply and this run has no "
                     "place binding; finish_task without silent follows normal delivery rules.")
# Trace key of the answers later finals displaced, in order and without repeats: the result keeps each apart from the
# final's bytes, for consumers outside the room (``task_finalization.build_completion_observations``,
# ``displaced_answer_note``).
DISPLACED_ANSWER_KEY = "displaced_answer"
# The host's own notice after a whole held response (``loop_delivery.hold_completion_response``), its digest fields
# captured: only that exact row is the provisional pair's (``_rewrite_held``); owner words naming a digest are not.
_HOLD_NOTICE = re.compile(r"(\[SYSTEM NOTICE\] (?:Selected completion was held|No completion selection was made)\. Use "
                          r".+? to finish or stop, or continue work\. Retained answer_sha256=)([0-9a-f]{64}|)"
                          r"(; latest whole held response answer_sha256=)([0-9a-f]{64})\.")


def _loop():
    from ouroboros import loop

    return loop


def note_delivery_facts(tools: Any, limit_ctx: Any, llm_trace: Dict[str, Any], *, line: str = FACTS_NOTED_LINE) -> None:
    """Leave the next answer fresh outside a control episode. Even beside the record note, name the
    fields read at acceptance by ``accepted_completion`` and ``retain_comparison``. A finish rationale
    belongs to a review decision. A stop's rationale is already on the trace before the record note."""
    from ouroboros.task_finalization import schedule_report_ctx

    candidate = getattr(tools._ctx, "_delivery_candidate", None)
    if candidate is None or candidate.control_episode_seen:
        return _loop()._arm_delivery_control(tools, limit_ctx, llm_trace)
    selected = getattr(tools._ctx, "_completion_selected", None) or {}
    # An older schedule's report stays quiet even on a prose turn with no selection.
    ordinary = selected.get("source", "finish_task") == "finish_task" and not schedule_report_ctx(tools._ctx)
    carried = carried_finish_fields(tools._ctx, selected)
    if carried:
        line = ("[SYSTEM NOTICE]\n"
                "On an ordinary turn, give the whole answer in plain text or in a new finish_task. "
                + plain_answer_field_notice(tools._ctx, selected))
        if selected["action"] == "stop":
            line += (" Plain text keeps your previous stop and its reason. In finish_task, use action=finish "
                     "if the work is complete. Otherwise use action=stop with a rationale explaining what "
                     "remains unfinished and why you are stopping.")
    if line:
        if candidate.quiet and ordinary:
            line += FACTS_NOTED_QUIET
            if carried:
                line += " For another silent finish, set silent=true."
        _loop()._append_or_merge_user_message(limit_ctx.messages, line)
    candidate.finalization_control, tools._ctx._delivery_control_required = FACTS_NOTED_CONTROL, False
    tools._ctx._completion_pair_appended = tools._ctx._completion_pair_private = True  # no hold notice follows
    _loop()._publish_delivery_candidate(tools, candidate, llm_trace)


def noted(candidate: Any) -> bool:
    """Whether ``candidate`` is the answer one-shot facts returned, its next answer still fresh."""
    return getattr(candidate, "finalization_control", "") == FACTS_NOTED_CONTROL and not candidate.control_episode_seen


def answer_quiet(tools: Any, *, explicit: bool = False) -> bool:
    """Whether the answer prepared now stays unspoken: a scheduled report's, a wake's silent selection
    (``explicit``), or prose after one-shot facts that inherits a silent selection, unless my human's reply is owed
    (then it is a fresh visible answer; a place-bound run's final is speech to its place, so it keeps the silence)."""
    from ouroboros.dialogue_provenance import presence_caller_binding
    from ouroboros.loop_messages import owner_reply_owed
    from ouroboros.task_finalization import schedule_report_ctx

    ctx = tools._ctx
    held, selected = getattr(ctx, "_delivery_candidate", None), getattr(ctx, "_completion_selected", None) or {}
    inherited = (not explicit and getattr(held, "quiet", False) and noted(held)
                 and not (owner_reply_owed(ctx) and presence_caller_binding(ctx) is None))
    return bool(schedule_report_ctx(ctx) or inherited or (explicit and selected.get("wake_silent")))


def private_control_body(tools: Any, raw: str) -> bool:
    """A held response that is only a control body of an open episode: kept private, neither shown nor offered."""
    from ouroboros.loop_delivery import _parse_delivery_control_body

    candidate = getattr(tools._ctx, "_delivery_candidate", None)
    parsed, duplicate, embedded = _parse_delivery_control_body(raw)
    return bool(candidate and candidate.control_episode_seen and
                (duplicate or embedded or isinstance(parsed, dict) and "delivery_control" in parsed))


def show_replaced_answer(prior: Any, was_noted: bool, current: Any, emit_progress: Any,
                         llm_trace: Dict[str, Any]) -> None:
    """Show the answer the facts returned once, before the final that replaced it. Not shown: the same answer, one the
    new answer contains whole (it is then shown once, as the final), and a silent selection's words."""
    text = str(getattr(prior, "full_text", "") or "")
    if (not was_noted or prior is current or not text.strip() or getattr(prior, "quiet", False)
            or getattr(current, "quiet", False) or text in str(getattr(current, "full_text", "") or "")):
        return
    if text not in llm_trace.setdefault(DISPLACED_ANSWER_KEY, []):
        llm_trace[DISPLACED_ANSWER_KEY].append(text)
    _loop()._emit_round_progress(text, {"content": text}, emit_progress, llm_trace)


def select_answer(tools: Any, ctx: Any, trace: dict, text: str, request: dict, emit_progress: Any) -> Any:
    """Select the offer before reading its writer or display proof. Only a kept answer or whole held response can
    already have been checked. A new literal is this call's own words. The kept unshown answer can name its own send
    (``_drafted_by``); other hashes select bytes but name no send, so those words are checked without a paid repair. Each offer keeps its own file receipt."""
    from ouroboros.mermaid_repair import written_by as is_authoring_route

    tool_ctx, literal = tools._ctx, "answer" in request
    prior = getattr(tool_ctx, "_delivery_candidate", None)
    was_noted = noted(prior)
    proof, named = getattr(tool_ctx, "_display_checked", None) or {}, request.get("answer_sha256")
    by_hash = not literal and prior is not None and named == prior.content_sha256
    if not literal:
        author = _author_record(tool_ctx, prior.content_sha256).get("route") if by_hash else None
        request["_drafted_by"] = dict(author) if is_authoring_route(author) else {}
    again = not literal and bool(
        offer_checked(tool_ctx, prior) if by_hash  # the resolver takes the kept answer before an equal held response
        else named and named == getattr(tool_ctx, "_completion_held_sha256", "") == proof.get("held"))
    evidence = _loop()._delivery_evidence_state(tools, ctx, trace) if by_hash else None
    if by_hash and prior.finalization_control != evidence_notice_control(*evidence):
        candidate = prior  # selection names the old answer, including its old evidence
        prior.chosen_again(*evidence)
        candidate.finalization_control = "selected"
        tool_ctx._delivery_control_required = False
    else:  # full bytes, or a repeated selection after the changed evidence was shown
        candidate = _loop()._replace_delivery_candidate(tools, ctx, trace, text, control="selected")
    candidate.quiet = bool(request.get("wake_silent"))
    if by_hash:
        candidate.file_receipt = prior.file_receipt
    else:
        candidate.file_receipt = (request.get("_file_receipt") if literal else
                                  getattr(tool_ctx, "_completion_held_file_receipt", None))
        from ouroboros.loop_completion_schema import written_by

        note_author(tool_ctx, candidate.content_sha256, written_by(tool_ctx, request, "answer") if literal else None,
                    route=request.get("_answer_route") if literal else None)
    note_checked(tool_ctx, text, checked=again, kept=True)
    _loop()._publish_delivery_candidate(tools, candidate, trace)
    if emit_progress is not None:
        show_replaced_answer(prior, was_noted, candidate, emit_progress, trace)
    return candidate


def note_author(tool_ctx: Any, answer_sha256: str, attempt: Any, *, route: dict | None = None) -> None:
    """Replace the kept offer's writer, also for another emission with equal bytes. Publication attribution
    (``author_of``) and the unshown words' physical send for Mermaid are separate facts. Both ride same-ID
    continuation with the offer (``owner_wait.continuation_state``); neither says its diagrams were checked."""
    writer: dict[str, Any] = {"attempt": attempt} if type(attempt) is int and attempt >= 0 else {}
    if route:
        writer["route"] = dict(route)
    tool_ctx._delivery_author = {"answer_sha256": answer_sha256, **writer} if writer else None


def forced_selection(tool_ctx: Any, request: dict | None, candidate: Any, *, retained: bool = False) -> None:
    """A forced request that selected ``candidate``'s bytes: its silence travels with them, as
    ``consume_completion_request``'s does, and its writers are named as ``select_answer`` and ``accepted_completion``
    name a staged one's. The forced call is this attempt's own act (``_staged_by``, though nothing was staged), so a
    literal and a summary it carries are its words unless the ceiling fixed them (``written_by``), even when the
    kept answer has the same bytes. Only the kept answer the host returned (``retained``: chosen by its digest, or kept
    where no request selected) keeps the record its candidate left (``loop_delivery._replace_delivery_candidate``). The
    latest whole held response chosen by its digest names no writer, as in ``select_answer``, and neither does fresh
    forced prose without a request, even with the bytes an earlier attempt wrote: equal bytes do not record which send
    wrote them."""
    from ouroboros.loop_completion_schema import written_by

    if not isinstance(request, dict):
        if tool_ctx is not None and not retained:
            note_author(tool_ctx, candidate.content_sha256, None)
        return
    candidate.quiet = bool(request.get("wake_silent"))
    if tool_ctx is None:
        return
    if type(attempt := getattr(tool_ctx, "authoring_attempt", None)) is int:
        request["_staged_by"] = attempt
    if "answer" in request:
        note_author(tool_ctx, candidate.content_sha256, written_by(tool_ctx, request, "answer"))
    elif not retained:  # the latest whole held response, chosen by its digest: nothing recorded which send wrote it
        candidate.file_receipt = getattr(tool_ctx, "_completion_held_file_receipt", None)
        note_author(tool_ctx, candidate.content_sha256, None)


def retained_author(tool_ctx: Any, candidate: Any, *, fresh: bool, quiet: bool = False) -> None:
    """A new candidate's writer: prose this attempt wrote now (``fresh``) is its own, with what this round's request
    received of the owner's files; other bytes keep a record that already names exactly them (a forced or stale
    preserve of the same answer), else none."""
    if fresh:
        from ouroboros import mermaid_check, mermaid_repair

        candidate.file_receipt = file_receipt(tool_ctx)
        unshown_diagram = quiet and mermaid_check.names_mermaid(candidate.full_text)
        route = mermaid_repair.authoring_route(tool_ctx) if unshown_diagram else None
        note_author(tool_ctx, candidate.content_sha256, getattr(tool_ctx, "authoring_attempt", None), route=route)
    elif not _author_record(tool_ctx, candidate.content_sha256):
        tool_ctx._delivery_author = None


def _author_record(tool_ctx: Any, answer_sha256: str) -> dict:
    record = getattr(tool_ctx, "_delivery_author", None)
    return record if isinstance(record, dict) and record.get("answer_sha256") == answer_sha256 else {}


def author_of(tool_ctx: Any, text: Any, *, answer_sha256: str = "") -> int | None:
    """The attempt recorded as the writer of exactly ``text`` (or of the bytes ``answer_sha256`` names): other bytes
    (a host suffix, a repair) have none."""
    attempt = _author_record(tool_ctx, answer_sha256 or _digest(str(text))).get("attempt")
    return attempt if type(attempt) is int and attempt >= 0 else None


SETTLED = "settled_messages"  # usage key: my human's messages that an accepted finish named (``settled``)


def settled(ctx: Any, names: Any) -> List[str]:
    """Of my human's messages this run holds (``owner_quote_handles``), those a finish names as settled
    (``finish_task(told=…)``, by the ``#…`` that ends an address or the whole address), each by that code. Anything else
    in ``names`` closes nothing, and never holds the finish."""
    from ouroboros.owner_citation import opening_address

    if not (said := {str(name).strip() for name in (names if isinstance(names, (list, tuple)) else ())}):
        return []
    held = getattr(ctx, "_held_owner_messages", None)
    codes = {address: "#" + address.rpartition("#")[2] for address in (*(held if isinstance(held, dict) else ()), *opening_address(ctx))}
    return sorted({code for address, code in codes.items() if said & {address, code}})


def _accepts_told(tool_ctx: Any, selected: dict) -> bool:
    from ouroboros.loop_completion_schema import fixed_arguments

    return bool(selected.get("told")) and not fixed_arguments(
        tool_ctx, str(selected.get("source") or "finish_task"), {"action", "summary", "told"})


def carried_finish_fields(tool_ctx: Any, selected: Any) -> List[str]:
    """The fields an ordinary finish's selection stages that a plain answer drops (#6965): only
    ``finish_task`` carries them, and never when the ceiling fixes their names (``_accepts_told``). An
    older schedule's report carries none: its prose stays quiet with no selection."""
    if not isinstance(selected, dict):
        return []
    from ouroboros.task_finalization import schedule_report_ctx

    ordinary = selected.get("source", "finish_task") == "finish_task" and not schedule_report_ctx(tool_ctx)
    carried = []
    if ordinary and selected.get("action") in ("finish", "stop"):
        if selected.get("wake_summary"):
            carried.append("summary")
        if _accepts_told(tool_ctx, selected):
            carried.append("told")
        if selected.get("about_work_task_id"):
            carried.append("about_work")
        if selected.get("fold_read") is True:
            carried.append("fold_read")
        comparison = selected.get("swarm_comparison")
        if isinstance(comparison, str) and comparison.strip():
            carried.append("swarm_comparison")
    return carried


def plain_answer_field_notice(tool_ctx: Any, selected: Any) -> str:
    """What a plain answer leaves behind and how to supply updated values, in the host's own short
    words (``note_delivery_facts``'s list; "" when the selection stages nothing to drop)."""
    carried = carried_finish_fields(tool_ctx, selected)
    if not carried:
        return ""
    return (f"Plain text drops {', '.join(carried)}. To keep these fields, use finish_task and update "
            "the values you control to match your new answer.")


def accepted_completion(tool_ctx: Any, usage: Dict[str, Any]) -> None:
    """What an accepted selection, ordinary or forced, leaves on the run's usage: its gist, with the attempt that
    staged or forced that sentence (``wake_summary_own``, proven own only beside the terminal's owner:
    ``task_finalization``; none for a bound one), the work it answers, its fold and the sends that already spoke."""
    from ouroboros.loop_completion_schema import written_by

    selected = getattr(tool_ctx, "_completion_selected", None) or {}
    for key, value in selected.items():
        if (key in {"wake_summary", "about_work_task_id"} and value) or (key == "fold_read" and value is True):
            usage[key] = value
    usage.pop(SETTLED, None)
    if _accepts_told(tool_ctx, selected):
        usage[SETTLED] = selected["told"]  # the mind's own names, never the ceiling's
    if selected.get("wake_summary"):
        usage.pop("wake_summary_own", None)
        if (by := written_by(tool_ctx, selected, "summary")) is not None:
            usage["wake_summary_own"] = by
    for flag in ("owner_message_sent", "main_message_sent", "main_message_sent_latest"):
        if getattr(tool_ctx, f"_{flag}", False):
            usage[flag] = True


def spoke_elsewhere(root: Any, task_id: Any) -> bool:
    """Whether a run that ends silent here told someone something in another place: a confirmed send or a released reply
    of its own (``consciousness_view.first_reply_at``), one indexed read at its finish. Unread, it claims nothing."""
    from ouroboros.consciousness_view import first_reply_at

    try:
        return first_reply_at(root, str(task_id or "")) is not None
    except Exception:
        log.debug("replies of %s elsewhere unread", task_id, exc_info=True)
        return False


def silence_facts(row: Dict[str, Any]) -> Dict[str, bool]:
    """A settled row's silence as its card, its notices and Main read it (``quiet_finish``) and, beside it, the fact its
    label alone needs: the work answered someone elsewhere, so the label never says that nobody was told."""
    from ouroboros.task_finalization import quiet_finish

    return {"quiet_effective": quiet_finish(row),
            **({"spoke_elsewhere": True} if row.get("spoke_elsewhere") is True else {})}


def told_nobody(row: Dict[str, Any]) -> bool:
    """Whether a settled row's label may say that no one was told (``silence_facts``); page twin: ``toldNobody``."""
    facts = silence_facts(row)
    return facts["quiet_effective"] and "spoke_elsewhere" not in facts


def own_summary(staged_by: Any, prior: Dict[str, Any]) -> Dict[str, Any]:
    """A terminal's proof that its accepted gist's sentence was staged by the attempt it ends: ``True`` beside the
    run's own host-stamped owner (``prior``, its RUNNING row). A sentence carried from another attempt, or one
    whose stager is unknown, proves nothing (never ``False``) and clears an earlier finish's proof."""
    from ouroboros.terminal_time import execution_owner_attempt

    if type(staged_by) is int and staged_by == execution_owner_attempt(prior.get("task_id"), prior.get("execution_owner")):
        return {"wake_summary_own": True}
    return {"wake_summary_own": None} if prior.get("wake_summary_own") else {}


def _digest(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def offer_checked(ctx: Any, answer: Any) -> bool:
    """Whether the kept ``answer`` of this very version showed its words with their diagrams checked (``note_checked``):
    a selection of that offering again, or of the held response that showed them, checks nothing. Another emission of
    equal words (words kept unspoken, a new literal) proves nothing (``loop._finalize_loop_candidate``)."""
    proof = getattr(ctx, "_display_checked", None)
    return (isinstance(proof, dict) and answer is not None
            and [proof.get("revision"), proof.get("sha256")] == [answer.revision, answer.content_sha256])


def note_checked(ctx: Any, text: Any, *, checked: bool = True, kept: bool = False, held: bool = False) -> None:
    """One emission's ``text`` as first shown, its diagrams ``checked`` (False: they were not): the proof of the offers
    its caller says are that emission's, the ``kept`` answer of this version and the latest whole ``held`` response
    (``hold_completion_response``), saved with the delivery map (``owner_wait.continuation_state``). An offer of the
    same words another emission left gains and loses nothing here."""
    answer, proof = getattr(ctx, "_delivery_candidate", None), getattr(ctx, "_display_checked", None)
    proof = dict(proof) if isinstance(proof, dict) else {}
    if kept and isinstance(text, str) and answer is not None and answer.full_text == text:
        proof.update(revision=answer.revision if checked else None, sha256=answer.content_sha256 if checked else None)
    if held and isinstance(text, str) and getattr(ctx, "_completion_held_sha256", "") == _digest(text):
        proof["held"] = _digest(text) if checked else ""
    ctx._display_checked = proof


def unposted_record(tools: Any) -> bool:
    """A place's own focus turn where the place speaks by tool (``place_reply.records_only_now``): its finish is the
    record, never posted (``prepare_focus_reply``), so no diagram repair is bought for it. A root that place handed
    off keeps the final its Project reads."""
    from ouroboros.place_reply import _focus_turn, records_only_now

    return _focus_turn(getattr(tools._ctx, "task_metadata", None)) and records_only_now(tools._ctx)


def note_held(ctx: Any, raw: str, *, private: bool, kept: Any = None) -> None:
    """The latest whole held response a digest can select ("" for a private control body) and what its writer received
    of the owner's files: the ``kept`` answer's own record when these are its words, else this round's."""
    ctx._completion_held_sha256 = "" if private else _digest(raw)
    ctx._completion_held_file_receipt = (None if private else kept.file_receipt
                                         if getattr(kept, "full_text", None) == raw else file_receipt(ctx))


def release_candidate(ctx: Any) -> None:
    """The kept answer leaves the loop; what its writer received of the owner's files stays for the final that sends it
    (``owner_delivery.stamp_final_attachment_receipt``)."""
    ctx._answer_file_receipt = getattr(getattr(ctx, "_delivery_candidate", None), "file_receipt", None)
    ctx._delivery_candidate, ctx._delivery_control_required = None, False


def _rewrite_held(ctx: Any, old: str, new: str) -> None:
    """The latest whole held response offering ``old`` (``loop_delivery.hold_completion_response``), still the
    transcript's last answer with the host's own notice right after it (``_HOLD_NOTICE``), offers ``new``: that row's
    words and the notice's digest fields naming ``old`` (its retained one only while the kept answer now shows ``new``).
    Every other row, owner words naming a digest included, stays verbatim."""
    messages, was = getattr(ctx, "messages", None) or [], getattr(ctx, "_completion_held_sha256", "")
    at = max((at for at, row in enumerate(messages) if row.get("role") == "assistant"), default=-1)
    after = messages[at + 1] if 0 <= at < len(messages) - 1 else {}
    match = (_HOLD_NOTICE.fullmatch(after["content"]) if after.get("role") == "user"
             and isinstance(after.get("content"), str) else None)
    if old == new or was != _digest(old) or not match or match[4] != was or messages[at].get("content") != old:
        return
    answer, now = getattr(ctx, "_delivery_candidate", None), _digest(new)
    retained = now if match[2] == was and getattr(answer, "content_sha256", None) == now else match[2]
    messages[at] = {**messages[at], "content": new}
    messages[at + 1] = {**after, "content": f"{match[1]}{retained}{match[3]}{now}."}
    ctx._completion_held_sha256 = now


def show_repaired(tools: Any, llm_trace: Dict[str, Any], text: str) -> None:
    """The kept answer as its diagram repair's row shows it (``mermaid_repair``): the same answer, owner source and
    evidence binding, named by the bytes it now shows (its display hash). Its author's selection stays as written;
    this version's display answers for it (``selection_names``), a held pair offering the old bytes offers these, and
    a Presence completion delivers them. No repair awaits it now (its saved locator is dropped)."""
    ctx = tools._ctx
    held = ctx._delivery_candidate
    old, was = held.full_text, held.content_sha256
    if text != old:
        held.revision = ctx._delivery_candidate_revision = int(getattr(ctx, "_delivery_candidate_revision", 0) or 0) + 1
        held.full_text = held.model_text = text
        held.content_sha256 = _digest(text)
        held.acceptance_binding = _loop()._unaccepted_delivery_binding(tools, held.content_sha256)
        ctx._display_repaired = [held.revision, was, held.content_sha256]  # this version, from its authored bytes
        completion = getattr(ctx, "_presence_completion", None)
        if isinstance(completion, dict) and completion.get("message") == old:
            ctx._presence_completion = {**completion, "message": text}
        _rewrite_held(ctx, old, text)
        _loop()._publish_delivery_candidate(tools, held, llm_trace)
    note_checked(ctx, text, kept=True)
    ctx._delivery_repair = None


def selection_names(ctx: Any, request: Any, content: str) -> bool:
    """Whether a selection ``request`` names ``content``: its bytes or digest, or the authored bytes the kept answer
    showing ``content`` was repaired from, for that same version only (``show_repaired``)."""
    held, repaired = getattr(ctx, "_delivery_candidate", None), getattr(ctx, "_display_repaired", None)
    digests = {_digest(content)}
    if (isinstance(repaired, list) and len(repaired) == 3 and held is not None and repaired[0] == held.revision
            and repaired[2] == held.content_sha256 == _digest(content)):
        digests.add(repaired[1])
    answer = request.get("answer") if isinstance(request, dict) else None
    return isinstance(request, dict) and (request.get("answer_sha256") in digests
                                          or isinstance(answer, str) and _digest(answer) in digests)


def settle_repair(tools: Any, limit_ctx: Any = None, restored: Any = None) -> None:
    """Restored words whose diagram repair is owed (``loop_delivery.owed_repair``) take what its row left before they
    are offered or shown; nothing is sent again. Its locator names the offer: the kept answer (``show_repaired``), or
    new prose held and offered by its digest beside it (``loop._held_display``: its pair and notice), which leaves a
    kept answer of the same words its own version. Without ``limit_ctx`` (``resume_delivery_candidate``) the row is
    read once and an unreadable one stays owed; the restored loop's first round (``limit_ctx``) reads it until it
    answers, on the Pause rail (``mermaid_repair.kept_text``), and only then retires the ``restored`` working source it
    came from (``working_checkpoint.consume_recovery``)."""
    from ouroboros.mermaid_repair import kept_text

    ctx = tools._ctx
    locator, held = getattr(ctx, "_delivery_repair", None), getattr(ctx, "_delivery_candidate", None)
    if isinstance(locator, dict) and held is not None:
        offered, prose = getattr(ctx, "_completion_held_sha256", ""), bool(locator.get("held"))  # which offer owes it
        rows = [row.get("content") for row in getattr(ctx, "messages", None) or () if row.get("role") == "assistant"]
        old = next((row for row in reversed(rows) if isinstance(row, str) and _digest(row) == offered),
                   "") if prose else held.full_text
        try:
            text = kept_text(ctx, old, locator, owner_pause_context=limit_ctx)
        except Exception:
            if limit_ctx is not None:
                raise
            return  # unreadable now: the first round reads it before anything is offered or shown
        if not prose:
            show_repaired(tools, ctx._execution_trace, text)
        else:
            if old:  # the latest whole held response that offers them
                _rewrite_held(ctx, old, text)
                note_checked(ctx, text, held=True)
            ctx._delivery_repair = None
    if restored and limit_ctx is not None:
        from ouroboros.working_checkpoint import consume_recovery

        consume_recovery(ctx, restored["_working_handoff"])


def evidence_notice_control(revision: int, fingerprint: str) -> str:
    """The evidence returned at the exit door; a new work revision withdraws this acknowledgement."""
    return f"evidence_changed:{revision}:{fingerprint}"


def note_shown_review(tools: Any, limit_ctx: Any, llm_trace: Dict[str, Any], shown: list) -> None:
    """A result review's outcome shown once is a one-shot fact; a hold that showed nothing is noted as nothing."""
    if shown:
        note_delivery_facts(tools, limit_ctx, llm_trace)


def _flat_text(value: Any) -> str:
    if isinstance(value, list):
        return "\n".join(str(b.get("text") or "") for b in value if isinstance(b, dict)).strip()
    return str(value or "").strip()


def _bounded_ask_block(label: str, text: str, page: int, task_id: str, *, source_note: str = "") -> str:
    avail = max(1, page - len(label) - 1)
    if len(text) <= avail:
        return f"{label}\n{text}"
    if source_note:
        trailer = f"\n... ({len(text):,} chars total; remainder in {source_note})."
        keep = max(1, avail - len(trailer))
        return f"{label}\n{text[:keep]}{trailer}"
    reader = ("the opening of this conversation"
              + (f" (and task description via get_task_result(task_id={task_id!r}, include_authority=True))" if task_id else ""))
    return f"{label} ({len(text):,} chars; exceeds one page — read {reader})."


def _work_words_lines(ctx: Any, page: int) -> list[str]:
    """My human's words for this work as its tree holds them (its opening, later words, its cards' answers, what it
    inherited). The rows in force for it that are not its ask (its room's, those marks point at, those held as
    context) are named by the reader of the whole document, its count and size. Store gaps stay visible. Own words
    longer than a page show their first page and go on in that document: where they lead it, else from its start."""
    from ouroboros.owner_words import _ctx_metadata, _tree_words, render_owner_words, work_words
    from ouroboros.tool_capabilities import result_window

    root = str(_ctx_metadata(ctx).get("root_task_id") or getattr(ctx, "task_id", "") or "")
    rows, absent, gaps = work_words(ctx)
    # Same arguments as work_words_text, so memory_read(owner_words=true, start=N) indexes this exact string.
    words = render_owner_words(rows, absent, audience="reviewer", root_task_id=root, gaps=gaps)
    if not rows:
        return [words] if words else []
    own = render_owner_words(_tree_words(ctx, read=True)[0], audience="reviewer", root_task_id=root)
    shown = own if len(own) <= page else result_window(
        "My human's words for this work", own, 0, page,
        lambda n: f"memory_read(owner_words=true, start={n if words.startswith(own[:n]) else 0})")
    if own == words:
        return [shown]
    return [*([shown] if shown else []),
            "All rows in force for this work, with those that are not its ask (its room's, those marks point at, those "
            f"held as context): memory_read(owner_words=true), {len(rows)} row(s), {len(words):,} chars.", *gaps]


def _set_by(ctx: Any) -> list[str]:
    """The line naming who set this work, as the host records it (``objective_author_text``), printed beside the
    ask outside its page allowance; none when it cannot be read, so the ask itself is still shown."""
    try:
        from ouroboros.owner_words import objective_author_text

        phrase = objective_author_text(ctx).strip()
    except Exception:
        log.debug("ask as given: objective author unreadable", exc_info=True)
        return []
    stop = "" if phrase.endswith(".") else "."
    return [f"Who set this work, as the host records it: {phrase}{stop}"] if phrase else []


def ask_as_given_with_digest(ctx: Any, *, prev_ask_sha256: str = "") -> tuple[list[str], str]:
    """Re-read the ask beside the finish-door facts (owner 10.12, 3A) for every focus kind, returning
    ``(lines, digest)``. Deduplicates within one turn only when the ask digest is unchanged, so later
    same-turn steering always reaches the finish door."""
    import hashlib
    from ouroboros.owner_words import render_schedule_text, schedule_items
    from ouroboros.task_results import resolve_ctx_lineage
    from ouroboros.tool_capabilities import DEFAULT_TOOL_RESULT_LIMIT

    page = DEFAULT_TOOL_RESULT_LIMIT
    task_id = str(getattr(ctx, "task_id", "") or "")
    lines = ["The ask this answer must meet, as given:"]
    is_child = False
    set_by = _set_by(ctx)
    try:
        lineage = resolve_ctx_lineage(ctx)
        is_child = bool(lineage.get("parent_task_id")) and not lineage.get("is_root_task")
        rows = [row for row in getattr(ctx, "_owner_directives", None) or [] if isinstance(row, dict)]
        contract = getattr(ctx, "task_contract", None)
        objective = _flat_text(contract.get("objective")) if isinstance(contract, dict) else ""
        expected = _flat_text(contract.get("expected_output")) if isinstance(contract, dict) else ""
        init_row = next((row for row in rows if row.get("source") == "initial_text"), None)
        # Below stand the words of the message that opened this work, or the whole of what it forwarded.
        has_own_owner_open = any(row.get("source") == "initial_user" and not row.get("carried") or row.get("source") == "owner_forward"
                                 and _flat_text(row.get("content")) == objective for row in rows)
        init_txt = _flat_text(init_row.get("content")) if init_row else ""
        place_txt = "\n\n".join(t for row in rows if row.get("source") == "place_confirmed" and (t := _flat_text(row.get("content"))))
        if place_txt:
            lines.append(_bounded_ask_block(
                "Words from my human's confirmed account in a place (said where others can hear; whom they are for is my reading):",
                place_txt, page, task_id, source_note="the confirmed place event (carried in task metadata)"))
        if is_child:
            body = objective + (f"\nExpected output: {expected}" if expected else "")
            body = body or init_txt
            if body:
                lines += [*set_by, _bounded_ask_block("This child task's assignment (not my human's words):", body,
                                                      page, task_id)]
        elif init_txt:
            lines += [*set_by, _bounded_ask_block(
                "The work's opening text (verbatim; not recorded as my human's words):",
                init_txt, page, task_id)]
            if expected:
                lines.append(_bounded_ask_block("Expected output:", expected, page, task_id, source_note="task contract"))
        elif not has_own_owner_open and objective:
            body = objective + (f"\nExpected output: {expected}" if expected else "")
            lines += [*set_by, _bounded_ask_block("This work's stated assignment (not recorded as my human's words):", body,
                                                  page, task_id)]
    except Exception as exc:
        lines.append(f"The assignment could not be re-read here ({type(exc).__name__}); it opens this conversation.")
    audience = "child" if is_child else "root"
    try:
        sched = render_schedule_text(schedule_items(ctx), audience=audience).strip()
        if sched:
            lines.append(_bounded_ask_block("Scheduled assignment text (not my human's words):", sched, page, task_id,
                                            source_note="schedule metadata"))
    except Exception as exc:
        lines.append(f"Schedule text could not be re-read here ({type(exc).__name__}).")
    try:
        lines += _work_words_lines(ctx, page)
    except Exception as exc:
        lines.append(f"My human's words could not be re-read here ({type(exc).__name__}); they remain in the conversation.")
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    if prev_ask_sha256 and prev_ask_sha256 == digest:
        return ["The ask as given stands in the earlier pre-delivery notice above."], digest
    return lines, digest


def started_roots_lines(ctx: Any, task_id: str) -> List[str]:
    """The independent works the published queue lists as started by this task, as one line: a scheduled work by its
    recorded origin (``origin_task_id``, none for a schedule no task made; a later edit changes only its text's
    author), any other by its drafted objective's author (``objective_author``). Children are named by their own line;
    an unreadable queue: none."""
    from ouroboros.queue_observation import load_queue_document
    from ouroboros.task_reads import queue_task_rows
    from ouroboros.tool_access import canonical_data_root

    try:
        listed: Dict[str, str] = {}
        for root_id, (status, task) in queue_task_rows(load_queue_document(canonical_data_root(ctx))):
            meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
            author = meta.get("objective_author") if isinstance(meta.get("objective_author"), dict) else {}
            starter = meta.get("origin_task_id") or (
                author.get("task_id") if author.get("kind") == "task" and not meta.get("schedule_id") else "")
            if (root_id and root_id != task_id and root_id not in listed and not task.get("parent_task_id")
                    and str(starter or "") == task_id):
                title = str(task.get("title") or task.get("suggested_name") or "").strip() or "(untitled)"
                listed[root_id] = f"{root_id} {json.dumps(title, ensure_ascii=False)} ({status})"
    except Exception:
        log.debug("pre-delivery notice: the queue is unreadable for started works", exc_info=True)
        return []
    return [f"Works this task started that the queue still lists: {'; '.join(listed.values())}; what they send to this "
            "task after it ends does not reach it."] if listed else []
