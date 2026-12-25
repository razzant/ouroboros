"""One repair of an authored text's rejected Mermaid diagrams before it is first shown (#4927, owner choice of
5 Dec 2026: the shipped parser checks every closed diagram; the model corrects a rejected one once from Mermaid's
message; one that still fails reaches the reader as its source, as code).

``delivered_text`` is called where a new authored text leaves the work: an answer, prose or a finish's, once its
consumer chose and saved it (``loop._first_display``), ``send_user_message``'s words (``tools/control_runtime``), an
owner question's text and stake as one emission (``delivered_fields``, ``tools/core_artifacts``) and a Presence message
to Main (``presence_owner_contact``). A text with no line that could open a ``mermaid`` fence, or whose diagrams all
parse or cannot be checked (``mermaid_check``: unknown is never an error), goes unchanged with no model call. Otherwise
ONE tools-free call, asked as the send of the step that wrote the text (its model, locality and effort; its acting
role, account and tier as the wrap-up binds them; words an earlier call wrote, chosen later by their digest, only on
that call's recorded send and only as it went, ``authoring_route``). A repair under routing rules needs that record
even for the current step and meets the lead's live authorization again. The call receives the rejected diagrams with
Mermaid's messages and answers JSON replacements; only those that parse again and splice cleanly are written into their
diagrams' own lines, every other byte stays the author's. The checks, the call and its finalization reserve share one
deadline and one unpacking (``mermaid_check.Session``).

The call is owed at most once per emission of a step (``authoring_step``): its row in the task's own operation rows
(``task_store.patch_handoff``, kind ``mermaid_repairs``, in the task's canonical data root, never in a public task
projection) is claimed when the provider send is dispatched (``transport_custody.single_physical_send``), naming that
physical attempt, and once its answer is recorded is done: each field's shown words are the task's own private source
(``source_handles/context_checkpoints``, beside its saved continuations), named by the row's key (``_source``) and
never by the row, so no reader of the row, an earlier build's projection included, holds those words or a handle to
them. A replay reads it: done gives the same
words, a dispatched send without a recorded answer (its outcome stays the attempt's ledger row's) gives the original,
neither sends again, and a row or source that cannot be read is the store's error, never an absent row; a first copy
shows corrected words only when that done row is durable, and no words when neither its write nor one read tells which
row stands (the store's error takes the caller's own path). A kept answer, or new prose held and offered by its digest,
whose repair is owed saves where that row is (``pending_locator``), so a resumed or successor execution offers and shows
what it recorded (``kept_text``; its first round reads until the row answers, on the Pause rail). A task without a
lifecycle row, a pending control (a Stop or Wrap up that governs it, a Pause of its tree, its deadline or ceiling), no
time before the finalization reserve, a synchronous finalization pass, a late result's exact-route reading, history,
documents and the theme never reach a model: the chat's own fallback shows a rejected diagram as code. The call's own
bounds (its window, its one physical attempt) and any other failure end only the repair (the words go as written); the
task's controls (also one that closed while diagrams that parse were checked) and its money and authority refusals
reach their owners before the caller's effect (``_unstarted``), the saved answer resuming from its repair's row.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import re
import sqlite3
import time
from dataclasses import replace
from typing import Any, Optional

from ouroboros import mermaid_check, store, task_store

log = logging.getLogger(__name__)

KIND = "mermaid_repairs"  # the task's operation rows of this repair (``store.ROW_BACKED_FIELDS``)
HOLD_UNREADABLE = "mermaid_repair_row_unreadable"  # a restore's typed hold while its row is unreadable (``kept_text``)
# What a row or its shown words that cannot be read or recorded raise: the store's own errors, never an absent row
UNREADABLE = (store.StoreError, sqlite3.Error, OSError, ValueError)
_DEADLINE_SEC = 180.0
_PROMPT = (
    "The chat's Mermaid rejects diagrams in a message you wrote, so the reader would see their source as code. "
    "Correct each one so that it parses, keeping what it shows: the same nodes, labels, links, order and language; "
    "change only what the parser's message points at. Answer with one JSON object and nothing else: "
    '{{"diagrams": [{{"index": <the diagram\'s index>, "source": "<the corrected diagram, without fences>"}}]}}. '
    "Leave out a diagram you cannot correct.\n\nThe rejected diagrams:\n{diagrams}"
)
_FENCE_LINE = re.compile(r"^\s*(?:`{3,}|~{3,})")


def _root(ctx: Any) -> pathlib.Path:
    from ouroboros.tool_access_paths import canonical_data_root
    return canonical_data_root(ctx)


def authoring_step(ctx: Any, *, emission: bool = False) -> str:
    """The model call that wrote the text; for an ``emission`` (a message or a question a tool sends) also that tool
    call's id, so two identical sends of one response are two texts while a replay of the same call is the same."""
    meta = getattr(ctx, "_current_llm_call_meta", None)
    step = str((meta.get("llm_call_id") if isinstance(meta, dict) else "") or "")
    if emission:
        from ouroboros.tool_call_log import current_tool_call_id
        step = f"{step}/{current_tool_call_id()}"
    return step


def _route(ctx: Any) -> dict:
    """The send a repair of the current step makes: the writing call's model and locality (else the task's active
    route) and its effort. Never an account, credential or override: those bind live (``_ask``)."""
    from ouroboros.llm_openai_compatible import SERVICE_EFFORT

    meta = getattr(ctx, "_current_llm_call_meta", None) or {}
    return {"model": str(meta.get("model") or getattr(ctx, "active_model", "") or ""),
            "use_local": bool(meta["use_local"] if meta.get("use_local") is not None
                              else getattr(ctx, "active_use_local", False)),
            "effort": str(getattr(ctx, "active_effort", "") or SERVICE_EFFORT)}


def authoring_route(ctx: Any) -> dict:
    """The send that wrote unshown words, kept before their first showing (``loop_completion_schema.staged_selection``,
    ``delivery_facts.retained_author``), as its settled attempt recorded it
    (``llm_observability._remember_llm_call``), never read again from settings that may have changed since: its step,
    model and locality, and what it physically went as: provider, model, the account it named (a Claudexor ``auto`` or
    configured ``pin:…``, never the account Auto observed; a remote connection's proven revision; a local server's
    instance) and tier; beside the task's effort. {} when any is unrecorded: such words are checked, never repaired."""
    meta = getattr(ctx, "_current_llm_call_meta", None)
    meta = meta if isinstance(meta, dict) else {}
    author = {"step": meta.get("llm_call_id"), "model": meta.get("model"), "use_local": meta.get("use_local"),
              "provider": meta.get("physical_provider"), "physical_model": meta.get("physical_model"),
              "dispatch_account": meta.get("dispatch_account"),
              "processing_preference": meta.get("processing_preference"), "effort": _route(ctx)["effort"]}
    return author if written_by(author) else {}


def written_by(author: Any) -> bool:
    """Whether ``author`` is a whole ``authoring_route`` record, the only one whose words may buy their repair."""
    return (isinstance(author, dict) and type(author.get("use_local")) is bool
            and isinstance(author.get("processing_preference"), str)  # "" is the Default tier
            and all(isinstance(author.get(key), str) and author[key]
                    for key in ("step", "model", "effort", *_SENT_AS[:3])))


_SENT_AS = ("provider", "physical_model", "dispatch_account", "processing_preference")


def _sent_as(author: dict):
    """The repair's own physical candidate, checked before a byte leaves (``llm_attempt._candidate_before_dispatch``):
    it goes only as its author's send went (``_SENT_AS``). The send binds live as every repair's does (``_ask``), so a
    role moved to another account, model or tier, or a moved connection, refuses it there: the words go as written."""
    def same(request: Any) -> bool:
        sent = (getattr(request, "provider", None), getattr(request, "model", None),
                getattr(getattr(request, "physical_context", None), "dispatch_account", "") or "",
                getattr(request, "processing_preference", None))
        return sent == tuple(author[key] for key in _SENT_AS)
    return same


def operation_id(task_id: str, field: str, step: str, text: str) -> str:
    """The row's key: a task's op ids share one namespace across kinds, hence the prefix."""
    digest = hashlib.sha256(json.dumps([task_id, step, field, hashlib.sha256(text.encode("utf-8")).hexdigest()])
                            .encode("utf-8")).hexdigest()
    return f"mermaid:{digest[:32]}"


def emission_id(task_id: str, step: str, texts: dict) -> str:
    """The row's key of one emission's ``texts``: one field keeps ``operation_id``'s key; several hash one JSON list of
    ``[name, words digest]`` pairs in their order, so no field's name or words can stand for another's."""
    if len(texts) == 1:
        [(field, text)] = texts.items()
        return operation_id(task_id, field, step, text)
    pairs = [[name, hashlib.sha256(text.encode("utf-8")).hexdigest()] for name, text in texts.items()]
    return f"mermaid:{hashlib.sha256(json.dumps([task_id, step, pairs]).encode('utf-8')).hexdigest()[:32]}"


def unshown(texts: Any, shown_before: Any, *, unreadable: Any = ()) -> Optional[bool]:
    """Whether words a registration may already hold may be repaired: one of ``texts`` could open a diagram (the
    cheap test, before any read) and ``shown_before()``, read as the registration reads it, proves they are not held
    there. A record it cannot read proves neither: None for an error of ``unreadable`` (the errors the caller's own
    refusal answers), else that error, both before anything is registered, so a retry reads again rather than
    freezing words as written that their repair may yet correct."""
    if not any(mermaid_check.names_mermaid(text) for text in texts):
        return False
    try:
        return not shown_before()
    except unreadable:
        return None


def _window(ctx: Any) -> float:
    """The repair's seconds: its own bound, cut to the task's deadline and explicit execution window less the
    finalization reserve (``task_pacing``), so the answer still leaves in time."""
    from ouroboros.deadline_utils import dispatch_window_remaining_sec
    from ouroboros.model_wait import explicit_execution_window_remaining
    from ouroboros.task_pacing import effective_finalization_reserve_sec

    reserve = effective_finalization_reserve_sec(ctx)
    meta = getattr(ctx, "task_metadata", None)
    execution = explicit_execution_window_remaining(ctx)
    return min(value for value in (
        _DEADLINE_SEC, None if execution is None else execution - reserve,
        dispatch_window_remaining_sec(deadline_at=meta.get("deadline_at") if isinstance(meta, dict) else None,
                                      deadline_ts=getattr(ctx, "deadline_ts", None), reserve_sec=reserve),
    ) if value is not None)


def _control(ctx: Any) -> str:
    """The control that refuses new work now, as its rail names it ('' when none), in the order the wait reads them
    (``model_wait.dispatch_control_reason``: a Stop or Wrap up before a Pause): a Stop that governs this task (its own,
    or a cascade over its tree: ``cancel_intents.immediate_stop_pending``; a single Stop of its root leaves a running
    child running) or its own Wrap up, a control beyond any caller's window (``model_wait.owner_control_reason``: also
    the task's deadline or ceiling), then a Pause of its tree (an unreadable fence names its gap)."""
    from ouroboros.cancel_intents import STOP_POLICY_FINALIZE, active_intent, immediate_stop_pending, stop_policy
    from ouroboros.model_wait import owner_control_reason
    from ouroboros.owner_pause import RAIL_OWNER_PAUSE, _member_coordinates, member_fence

    root, (_drive, tree, task_id) = _root(ctx), _member_coordinates(ctx)
    if task_id and immediate_stop_pending(root, task_id, tree_root_id=tree):
        return "cancelled"
    if task_id and stop_policy(active_intent(root, task_id, strict=True) or {}) == STOP_POLICY_FINALIZE:
        return "finalize_requested"
    if reason := owner_control_reason():
        return reason
    fence = member_fence(ctx)
    return (RAIL_OWNER_PAUSE if fence.get("state") != "unknown" else str(fence.get("reason") or "")) if fence else ""


def _held(ctx: Any) -> bool:
    """No new model work now: a control (``_control``), a synchronous finalization pass, or no time left before the
    finalization reserve."""
    try:
        from ouroboros.finalization_timing import finalization_pass_active
        return finalization_pass_active() or bool(_control(ctx)) or _window(ctx) <= 0
    except Exception:
        log.debug("Mermaid repair: the task's controls are unreadable; no repair", exc_info=True)
        return True  # unreadable authority refuses new effects


def _unstarted(control: Any) -> Any:
    """``control`` as met before its caller's own effect: what the caller owns (a message, a question, a selection,
    shown words) was not sent or registered (``tool_call_log.batch_member_text``); a caller that had already kept
    something of its own (a question's retained materials) names it in place of True."""
    control.effect_not_started = True
    return control


def controls_met(ctx: Any) -> None:
    """After diagram work (the check, a repair's wait), a control that closed meanwhile takes its rail before the
    caller's effect, as it would have had the words gone at once. Unreadable controls leave the effect its own reads."""
    from ouroboros.finalization_timing import finalization_pass_active
    from ouroboros.model_wait import ModelWaitInterrupted

    try:
        reason = "" if finalization_pass_active() else _control(ctx)
    except Exception:
        log.debug("Mermaid repair: the task's controls are unreadable after the check", exc_info=True)
        return
    if reason:
        raise _unstarted(ModelWaitInterrupted(reason))


def _own_window_ended(control: Any) -> bool:
    """The repair's own bound ended its call: a deadline while nothing beyond the windows callers imposed refuses a
    send. Unlike ``llm_attempt.refused_by_own_window`` it also answers for a call that had left: that send's outcome
    stays unknown in its ledger row, which the repair's row names (``attempt_id``), and nothing is sent again. An
    unreadable control is no such proof."""
    from ouroboros.model_wait import owner_control_reason

    if getattr(control, "control_reason", "") not in {"deadline", "execution_deadline"}:
        return False
    try:
        return owner_control_reason() is None
    except Exception:
        return False


def _reply_text(msg: Any) -> str:
    content = msg.get("content") if isinstance(msg, dict) else None
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return content if isinstance(content, str) else ""


def _unfenced(source: str) -> str:
    lines = source.strip("\n").split("\n")
    if len(lines) >= 2 and _FENCE_LINE.match(lines[0]) and _FENCE_LINE.match(lines[-1]) and not lines[-1].strip(" `~"):
        return "\n".join(lines[1:-1])
    return source


def replacements_from(reply: str, wanted: set[int]) -> dict[int, str]:
    """The JSON answer's corrected sources for the diagrams asked about; anything else is ignored."""
    start, end = reply.find("{"), reply.rfind("}")
    try:
        data = json.loads(reply[start:end + 1]) if 0 <= start < end else None
    except (ValueError, RecursionError):  # not JSON, or nested past the decoder's depth: no usable correction
        data = None
    rows = data.get("diagrams") if isinstance(data, dict) else None
    found: dict[int, str] = {}
    for row in rows if isinstance(rows, list) else []:
        if (isinstance(row, dict) and type(row.get("index")) is int and row["index"] in wanted
                and isinstance(row.get("source"), str) and _unfenced(row["source"]).strip()):
            found[row["index"]] = _unfenced(row["source"])
    return found


def _ask(ctx: Any, rejected: list[dict], claim, author: Optional[dict] = None) -> Optional[str]:
    """The model's one answer, or None when no call could be made, it failed or its own bound (its window, its one
    physical attempt) ended it. A recorded author (``authoring_route``), required under routing rules and for earlier
    words, binds the model, locality and effort and how the call leaves (``_sent_as``). Lost routing consent ends only
    the repair (``route_rules.lead_send``); the original words still stand. The task's money and authority
    refusals propagate to their owners, and so does a task control (``model_wait``), as that control alone: its reason
    and role, the repair's attempt only as a ledger id its owner keeps
    (``loop_round_limits._handle_model_wait_control``). Its capture, chain and late answer stay this call's (its ledger
    row and the log), never read as its author's unknown answer (``outcome_unknown_on_chain``)."""
    from contextlib import nullcontext

    from ouroboros import model_concurrency, route_rules
    from ouroboros._usage_wait import receiver_abandonable
    from ouroboros.budget_pause import BudgetPauseRequested
    from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS
    from ouroboros.llm import LLMClient
    from ouroboros.llm_observability import chat_observed
    from ouroboros.llm_routing import expect_connection, resolve_target, target_connection_identity
    from ouroboros.model_slots import acting_model_role, send_processing_options, task_model_binding
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait, typed_model_control
    from ouroboros.transport_custody import single_physical_send
    from ouroboros.usage_accounting import (BillingAuthorityUnavailable, BudgetExceeded, ControlAuthorityUnavailable,
                                            bind_physical_attempt_context, current_physical_attempt_context,
                                            current_physical_attempt_predicate, current_usage_scope,
                                            physical_attempt_limit, usage_scope)

    metadata = getattr(ctx, "task_metadata", None) or {}
    if author is None and (route_rules.intent(metadata) is not None or metadata.get(route_rules.APPROVAL_KEY)):
        author = authoring_route(ctx)
        if not author:
            return None  # a ruled send alone says which recipient actually wrote these words
    route = _route(ctx) if author is None else author
    model, use_local = route["model"], route["use_local"]
    scope = current_usage_scope()
    if not model or scope is None or getattr(ctx, "_late_report_ref", ""):
        return None  # no authoring route, no task to account the call to, or a late result's exact-route reading
    # The step's send as the wrap-up's (``task_pacing.wrapup_model_options``): its acting role, that role's
    # configured account or the wait card's, and its tier; never the observed Auto account of ``meta``.
    waiter = current_model_wait()
    overrides = waiter.overrides if waiter else None
    session = mermaid_check.current()  # the emission's one deadline, shared with its checks
    deadline = session.deadline if session is not None else time.time() + _window(ctx)
    diagrams = json.dumps([{"index": row["index"], "error": row.get("message", ""), "source": row["source"]}
                           for row in rejected], ensure_ascii=False, indent=1)
    try:
        role, account = task_model_binding({"model_role": acting_model_role(ctx), "task_metadata": metadata},
            context_fit_plan=getattr(ctx, "context_fit_plan", None), overrides=overrides, send_route=(model, use_local))
        processing = send_processing_options(metadata, model, use_local, role, overrides=overrides)
        expected = None if use_local else target_connection_identity(resolve_target(model))
        prior, own = current_physical_attempt_predicate(), _sent_as(author) if author is not None else None
        sent_as = (nullcontext() if own is None else bind_physical_attempt_context(
            current_physical_attempt_context(),
            own if prior is None else lambda request: prior(request) is not False and own(request)))
        with sent_as, (expect_connection(model, expected) if expected is not None else nullcontext()), \
                route_rules.lead_send(ctx, model, use_local, nullcontext(), role=role), \
                model_concurrency.model_call_scope(model, use_local, deadline_ts=deadline), \
                usage_scope(replace(scope, source="mermaid_repair")), physical_attempt_limit(1), \
                single_physical_send(claim), receiver_abandonable():
            msg, _usage = chat_observed(
                LLMClient(), drive_root=pathlib.Path(ctx.drive_root), task_id=str(getattr(ctx, "task_id", "") or "mermaid_repair"),
                call_type="mermaid_repair", messages=[{"role": "user", "content": _PROMPT.format(diagrams=diagrams)}],
                model=model, model_role=role, tools=None, reasoning_effort=route["effort"],
                max_tokens=MAIN_REPLY_RESERVE_TOKENS, use_local=use_local, model_account_override=account,
                timeout=max(0.0, deadline - time.time()), caller_deadline_ts=deadline, wait_for_resources=False,
                **processing)
    except Exception as exc:
        if isinstance(exc, (BudgetPauseRequested, BudgetExceeded, BillingAuthorityUnavailable,
                            ControlAuthorityUnavailable)):
            raise _unstarted(exc)  # the same refusal, to the loop's own handlers (``loop.run_llm_loop``)
        control = typed_model_control(exc)
        capture = getattr(control, "physical_attempt_capture", None)
        task_control = isinstance(control, ModelWaitInterrupted) and not _own_window_ended(control)
        log.info("Mermaid repair call ended (%s, attempt %s); %s", type(exc).__name__,
                 f"{capture.attempt_id} {capture.state}" if capture is not None else "none",
                 "its task's control takes its rail" if task_control else "the text goes as written", exc_info=True)
        if not task_control:
            return None  # a provider failure or the repair's own bound ends only the repair
        met = ModelWaitInterrupted(control.control_reason, role=control.model_role)
        met.ledger_attempt_ids = list(dict.fromkeys([*(getattr(control, "ledger_attempt_ids", None) or ()),
                                                     *([capture.attempt_id] if capture is not None else [])]))
        if getattr(control, "receiver_abandoned", False):
            met.receiver_abandoned = True  # a Pause's abandoned send: its owner names it (``_abandoned_model_attempts``)
        raise _unstarted(met) from None
    return _reply_text(msg)


def delivered_text(ctx: Any, text: Any, *, field: str, step: Optional[str] = None, replay: bool = False,
                   before_send: Any = None, author: Optional[dict] = None) -> Any:
    """``text`` as it should first be shown. ``field`` names where it goes; ``step`` the request it belongs to
    (default ``authoring_step``: a finish's or a prose answer's model call, whose identical repeats are one answer);
    ``replay`` (its request's first copy already stands: a repeat, a contradiction refused, a resumed kept answer) only
    reads what this text's repair of that step left. A row that cannot be read is the store's error, never the
    original, on a first copy too: words a keyed retry's repair already corrected are never shown or registered as
    written (the caller keeps what it received first). ``before_send()`` runs once a diagram is to be corrected,
    before the send (a prose answer is kept first; False sends nothing). ``author``: words an earlier call wrote, chosen
    now (a refused finish's draft, words chosen by their digest): only a whole ``authoring_route`` record of that call
    may buy their repair, on its send (``_ask``); without one they are checked and go as written. After the check a
    control that closed meanwhile is raised before the caller's effect (``controls_met``), marked as met before it
    (``_unstarted``)."""
    return delivered_fields(ctx, {field: text}, step=step, replay=replay, before_send=before_send,
                            author=author)[field]


def delivered_fields(ctx: Any, texts: dict, *, step: Optional[str] = None, replay: bool = False,
                     before_send: Any = None, author: Optional[dict] = None) -> dict:
    """``texts`` (field -> words one emission shows together, as a question and its stake) as ``delivered_text`` gives
    one: each field is read as its own Markdown, and all their rejected diagrams go in one request, numbered across
    the fields in order (``_repaired``), under one row and one deadline (``mermaid_check.Session``: one unpacking)."""
    if ctx is None or not getattr(ctx, "task_id", "") or not any(map(mermaid_check.names_mermaid, texts.values())):
        return dict(texts)
    root, task_id = _root(ctx), str(ctx.task_id)
    op_id = (emission_id(task_id, authoring_step(ctx) if step is None else step, texts)
             if author is None or written_by(author) else None)
    # A known row's read errors propagate; without a writer there is no operation key to read.
    record = task_store.handoff_row(root, task_id, op_id) if op_id else None
    if record is not None:  # these words of this step were met before: never a second call
        return _shown(ctx, task_id, op_id, record, texts)
    if replay or _held(ctx):
        return dict(texts)
    with mermaid_check.Session(time.time() + _window(ctx)):
        offset, rejected = 0, []
        for name, text in texts.items():
            rows = (mermaid_check.check(text) or []) if mermaid_check.names_mermaid(text) else []
            rejected += [{**row, "index": offset + row["index"], "field": name, "local": row["index"]} for row in rows
                         if row.get("verdict") == "error" and row.get("placed")]
            offset += len(rows)
        shown = (_repaired(ctx, texts, rejected, op_id, author)
                 if rejected and op_id and (before_send is None or before_send()) else dict(texts))
    controls_met(ctx)
    return shown


def _repaired(ctx: Any, texts: dict, rejected: list[dict], op_id: str, author: Optional[dict] = None) -> dict:
    """The one claimed repair of ``rejected`` and its recorded words (``delivered_fields``)."""
    from ouroboros.utils import utc_now_iso

    root, task_id, field = _root(ctx), str(ctx.task_id), next(iter(texts)) if len(texts) == 1 else list(texts)
    asked = [row["index"] for row in rejected]
    claimed: list = []

    def claim(reservation: Any) -> None:
        attempt = getattr(reservation, "attempt_id", None)  # its ledger row keeps a send that never answers

        def take(current: Any) -> Optional[dict]:
            if current is not None:
                return None
            claimed.append(True)
            return {"state": "dispatched", "claimed_at": utc_now_iso(), "field": field, "asked": asked,
                    **({"attempt_id": attempt} if attempt else {})}
        task_store.patch_handoff(root, task_id, KIND, op_id, take)  # LookupError: no lifecycle row, nothing sent
        if not claimed:
            raise RuntimeError("this Mermaid repair was already claimed; nothing was sent")

    reply = _ask(ctx, rejected, claim) if author is None else _ask(ctx, rejected, claim, author)
    if not claimed or reply is None:
        return dict(texts)  # nothing left this computer, or no answer came back: a claimed row stays dispatched
    found = replacements_from(reply, set(asked))
    shown, applied, refused = dict(texts), [], {}
    for name, text in texts.items():  # each correction is written into its own field's lines
        mine = {row["local"]: found[row["index"]] for row in rejected if row["field"] == name and row["index"] in found}
        result = mermaid_check.repair(text, mine) if mine else None
        if result:
            base = next(row["index"] - row["local"] for row in rejected if row["field"] == name)
            shown[name] = result["text"]
            applied += [base + index for index in result.get("applied", [])]
            refused.update({str(base + int(index)): why for index, why in (result.get("rejected") or {}).items()})
    outcome = {"state": "done", "returned_at": utc_now_iso(), "field": field, "asked": asked,
               "applied": applied, "refused": refused}
    try:  # the words are the task's own source, durable before the row is done; the row names neither
        from ouroboros.artifacts import store_actor_source_bytes
        store_actor_source_bytes(root, task_id, category="context_checkpoints", source_id=_source(op_id),
                                 data=json.dumps(shown, ensure_ascii=False, sort_keys=True).encode("utf-8"),
                                 extension="json", fsync=True)
    except Exception:  # no durable words: the row stays dispatched and the words go as written
        log.warning("Mermaid repair: its words could not be kept; the words go as written", exc_info=True)
        return dict(texts)
    try:
        task_store.patch_handoff(root, task_id, KIND, op_id, lambda current: {**(current or {}), **outcome})
    except Exception as unrecorded:  # one read tells a write whose reply was lost from one that never landed
        try:
            record = task_store.handoff_row(root, task_id, op_id)
        except Exception:  # neither tells which words stand: none are shown, the store's error takes its path
            raise unrecorded from None
        log.warning("Mermaid repair: its result could not be recorded; the words go as the row says", exc_info=True)
        return _shown(ctx, task_id, op_id, record, texts)
    log.info("Mermaid repair of %s: %d rejected, %d corrected", field, len(asked), len(applied))
    return shown


def _source(op_id: str) -> str:
    """The source id of the words row ``op_id`` shows once done: its key's, so only the task's own reader finds them."""
    return "mermaid-repair-" + op_id.split(":", 1)[-1]


def _shown(ctx: Any, task_id: str, op_id: str, record: Any, texts: dict) -> dict:
    """What an emission's row shows, first copy or replay alike: once done, the words its source holds (``_source``,
    write-once, its bytes' own digest in its name, loose or packed once its task ended; one that is missing, ambiguous
    or unverified is the store's error, never the original); else the original."""
    if not (isinstance(record, dict) and record.get("state") == "done"):
        return dict(texts)
    from ouroboros import evidence_packs
    from ouroboros.artifacts import actor_source_reference, read_actor_source_bytes, task_artifact_dir_path

    root, name, place = _root(ctx), _source(op_id), "source_handles/context_checkpoints/"
    folder = task_artifact_dir_path(root, task_id) / place
    found = [each for each in sorted({path.name for path in folder.glob(name + "-*.json")}
                                     | set(evidence_packs.packed_handle_names(root, task_id)))
             if re.fullmatch(re.escape(name) + r"-[0-9a-f]{64}\.json", each)]
    info = evidence_packs.handle_info(root, task_id, place + found[0]) if len(found) == 1 else None
    if info is None:
        raise FileNotFoundError(f"the shown words of Mermaid repair {op_id} are not one source ({len(found)} found)")
    ref = actor_source_reference(category="context_checkpoints", source_id=name, data=b"", extension="json",
                                 measured={"sha256": found[0][-69:-5], "size": info["size"]})
    done = json.loads(read_actor_source_bytes(root, task_id, ref).decode("utf-8"))
    return {name: done[name] if isinstance(done, dict) and isinstance(done.get(name), str) else text
            for name, text in texts.items()}


def pending_locator(ctx: Any, step: Optional[str], sha256: str, *, held: bool = False) -> Optional[dict]:
    """What kept or ``held`` words save while their repair of ``step`` is owed (``continuation_state``'s ``delivery``
    map, which an earlier build only sets aside, so it resumes the authored words): the task whose row it is, the digest
    of those words and which offer they are, the kept answer or new prose held beside it (``loop._held_display``). The
    digest alone does not tell them apart: two emissions may hold the same words (``loop_delivery.owed_repair``)."""
    if step is None:
        return None
    return {"task_id": str(ctx.task_id), "step": step, "sha256": sha256, **({"held": True} if held else {})}


def kept_text(ctx: Any, text: str, locator: Any, *, owner_pause_context: Any = None) -> str:
    """What restored words show: the row ``locator`` names (its writer's, ``loop_delivery.owed_repair``), read as a
    replay. A row not recorded or still dispatched gives ``text``. Without ``owner_pause_context`` it is one read whose
    error is its caller's; with it (the restored loop's first round, ``delivery_facts.settle_repair``) a store that
    cannot answer holds the restore as a visible typed hold, read again until it answers (``budget_pause._hold_until``):
    the task's own controls end it and its tree's Pause parks it exactly, so a Resume retries only this read. Nothing
    is offered, shown or sent meanwhile, and the restored source is not yet retired (``loop.run_llm_loop``)."""
    if not isinstance(locator, dict) or locator.get("sha256") != hashlib.sha256(text.encode("utf-8")).hexdigest():
        return text
    from ouroboros.budget_pause import _hold_until

    task_id = str(locator["task_id"])
    op_id = operation_id(task_id, "answer", str(locator["step"]), text)

    def read() -> str:
        return _shown(ctx, task_id, op_id, task_store.handoff_row(_root(ctx), task_id, op_id), {"answer": text})["answer"]
    if owner_pause_context is None:
        return read()
    usage = getattr(owner_pause_context, "accumulated_usage", None)
    return _hold_until(ctx, usage if isinstance(usage, dict) else {}, HOLD_UNREADABLE, read, rail=KIND,
                       owner_pause_context=owner_pause_context)
