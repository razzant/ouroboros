"""One-shot facts at the finish door and the answer they returned (leaf of ``loop_delivery``).

The pre-delivery notice, a red check, children's results and a result review's outcome each return an answer once.
Like an owner follow-up they leave the next answer fresh: prose after them is delivered as written, without a
selection only ``finish_task`` could make (on the stand Qwen3.5-9B repeated its report instead, and its turn never
ended). Three rules keep that honest for every model:

* the text the model wrote to the person never disappears: when a later final (prose, a selection or a forced
  answer) replaces the answer the facts returned, that answer is shown as an interim message first, unless the new
  answer is it or contains it whole, and the task's result keeps it apart from the final's bytes for its readers
  outside the room (``DISPLACED_ANSWER_KEY``);
* a silent selection stays silent: prose after the facts inherits it, except that it may be sent when its human
  awaits a reply (a run with no place binding), and an explicit ``finish_task`` without ``silent`` speaks;
* work after the facts (evidence changed) leaves the next prose a fresh answer bound to the new evidence; a selection
  by ``answer_sha256`` names the old answer with its old evidence, so changed evidence returns once and a repeated
  selection then delivers until new work.
Real debts (owner mail, a skill action, handover, plan, services) and an armed episode hold as before; a result
review holds none since Blocking left the product (#3418).
"""
from __future__ import annotations

import re
from typing import Any, Dict

FACTS_NOTED_CONTROL = "delivery_facts_noted"
FACTS_NOTED_LINE = "Your next answer is delivered as written, so make it the whole answer."
# After a silent selection: the next prose inherits that silence (owed replies aside); told first (review 8).
FACTS_NOTED_QUIET = (" You chose silence, so it stays unspoken, except that prose may be sent if your human awaits a "
                     "reply; finish_task without silent speaks.")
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
    """Leave the next answer fresh after one-shot facts; inside an existing control episode arm control as before.
    ``line`` tells the mind so; a facts row that already says what the next answer becomes (the record note) needs
    none."""
    candidate = getattr(tools._ctx, "_delivery_candidate", None)
    if candidate is None or candidate.control_episode_seen:
        return _loop()._arm_delivery_control(tools, limit_ctx, llm_trace)
    if line:
        _loop()._append_or_merge_user_message(limit_ctx.messages, line + (FACTS_NOTED_QUIET if candidate.quiet else ""))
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


def select_answer(tools: Any, ctx: Any, trace: dict, text: str, request: dict, emit_progress: Any, *,
                  draft: bool = False) -> Any:
    """Retain an explicit choice and show the facts' displaced answer before it is forgotten. Only the kept answer or
    the latest whole held response, chosen again by its digest, keeps the proof that its diagrams were checked
    (``offer_checked``); a literal and a refused call's ``draft`` are new words, also with the same bytes. Words an
    earlier call wrote keep that call's recorded send on ``request`` (``_drafted_by``): a ``draft``, its offer's author;
    any other choice by digest, none ({}), since nothing recorded which send wrote them. Only that send repairs them
    once chosen (``loop._finalize_loop_candidate``, ``mermaid_repair.authoring_route``); without one they are checked
    and go as written. A literal is this call's own words."""
    if draft:
        request["_drafted_by"] = dict((getattr(tools._ctx, "_completion_offered", None) or {}).get("author") or {})
    elif "answer" not in request:
        request["_drafted_by"] = {}
    prior = getattr(tools._ctx, "_delivery_candidate", None)
    was_noted = noted(prior)
    by_hash = prior is not None and request.get("answer_sha256") == prior.content_sha256
    proof, named = getattr(tools._ctx, "_display_checked", None) or {}, request.get("answer_sha256")
    again = not draft and "answer" not in request and bool(
        offer_checked(tools._ctx, prior) if by_hash  # the resolver takes the kept answer before an equal held response
        else named and named == getattr(tools._ctx, "_completion_held_sha256", "") == proof.get("held"))
    evidence = _loop()._delivery_evidence_state(tools, ctx, trace) if by_hash else None
    if by_hash and prior.finalization_control != evidence_notice_control(*evidence):
        candidate = prior  # selection names the old answer, including its old evidence
        candidate.finalization_control = "selected"
        tools._ctx._delivery_control_required = False
    else:  # full bytes, or a repeated selection after the changed evidence was shown
        candidate = _loop()._replace_delivery_candidate(tools, ctx, trace, text, control="selected")
    candidate.quiet = bool(request.get("wake_silent"))
    note_checked(tools._ctx, text, checked=again, kept=True)
    _loop()._publish_delivery_candidate(tools, candidate, trace)
    if emit_progress is not None:
        show_replaced_answer(prior, was_noted, candidate, emit_progress, trace)
    return candidate


def _digest(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def offer_checked(ctx: Any, answer: Any) -> bool:
    """Whether the kept ``answer`` of this very version showed its words with their diagrams checked (``note_checked``):
    a selection of that offering again, or of the held response that showed them, checks nothing. Another emission of
    equal words (an offered draft, words kept unspoken, a new literal) proves nothing (``loop._finalize_loop_candidate``)."""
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


def ask_as_given_with_digest(ctx: Any, *, prev_ask_sha256: str = "") -> tuple[list[str], str]:
    """Re-read the ask beside the finish-door facts (owner 10.12, 3A) for every focus kind, returning
    ``(lines, digest)``. Deduplicates within one turn only when the ask digest is unchanged, so later
    same-turn steering always reaches the finish door."""
    import hashlib
    from ouroboros.owner_words import render_schedule_text, schedule_items, work_words_text
    from ouroboros.task_results import resolve_ctx_lineage
    from ouroboros.tool_capabilities import DEFAULT_TOOL_RESULT_LIMIT, result_window

    page = DEFAULT_TOOL_RESULT_LIMIT
    task_id = str(getattr(ctx, "task_id", "") or "")
    lines = ["The ask this answer must meet, as given:"]
    is_child = False
    try:
        lineage = resolve_ctx_lineage(ctx)
        is_child = bool(lineage.get("parent_task_id")) and not lineage.get("is_root_task")
        rows = [row for row in getattr(ctx, "_owner_directives", None) or [] if isinstance(row, dict)]
        contract = getattr(ctx, "task_contract", None)
        objective = _flat_text(contract.get("objective")) if isinstance(contract, dict) else ""
        expected = _flat_text(contract.get("expected_output")) if isinstance(contract, dict) else ""
        init_row = next((row for row in rows if row.get("source") == "initial_text"), None)
        place_row = next((row for row in rows if row.get("source") == "place_confirmed"), None)
        has_own_owner_open = any(row.get("source") == "initial_user" and not row.get("carried") for row in rows)
        init_txt = _flat_text(init_row.get("content")) if init_row else ""
        place_txt = _flat_text(place_row.get("content")) if place_row else ""
        if place_txt:
            lines.append(_bounded_ask_block(
                "Words from my human's confirmed account in a place (said where others can hear; whom they are for is my reading):",
                place_txt, page, task_id, source_note="the confirmed place event (carried in task metadata / opening)"))
        if is_child:
            body = objective + (f"\nExpected output: {expected}" if expected else "")
            body = body or init_txt
            if body:
                lines.append(_bounded_ask_block("This child task's assignment (not my human's words):", body, page, task_id))
        elif init_txt:
            lines.append(_bounded_ask_block(
                "The work's opening text (verbatim; not recorded as my human's words):",
                init_txt, page, task_id))
            if expected:
                lines.append(_bounded_ask_block("Expected output:", expected, page, task_id, source_note="task contract"))
        elif not has_own_owner_open and objective:
            body = objective + (f"\nExpected output: {expected}" if expected else "")
            lines.append(_bounded_ask_block("This work's stated assignment (not recorded as my human's words):", body, page, task_id))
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
        # Use the default ("reviewer") rendering so page 1 and memory_read(owner_words=true, start=N) index one exact string.
        words = work_words_text(ctx)
        if words:
            lines.append(words if len(words) <= page else result_window(
                "My human's words for this work", words, 0, page, lambda n: f"memory_read(owner_words=true, start={n})"))
    except Exception as exc:
        lines.append(f"My human's words could not be re-read here ({type(exc).__name__}); they remain in the conversation.")
    digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
    if prev_ask_sha256 and prev_ask_sha256 == digest:
        return ["The ask as given stands in the earlier pre-delivery notice above."], digest
    return lines, digest


def ask_as_given_lines(ctx: Any, *, already_shown: bool = False, prev_ask_sha256: str = "") -> list[str]:
    """Return finish-door ask lines (compatibility wrapper around ``ask_as_given_with_digest``)."""
    if already_shown and not prev_ask_sha256:
        return ["The ask as given stands in the earlier pre-delivery notice above."]
    return ask_as_given_with_digest(ctx, prev_ask_sha256=prev_ask_sha256)[0]
