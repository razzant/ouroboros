"""Runtime self-control: restart, promotion, evolution, memory and model.

The verbs by which the agent changes its own running state or its durable
self — request a restart against an exact reviewed commit receipt, promote the
stable branch, ask for a deep self-review, read and write chat history,
scratchpad and identity, toggle evolution and background consciousness, and
switch the model or reasoning effort for the next round.
"""

from __future__ import annotations

from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, completed_local_read, publish_no_effect

import inspect
import logging

from ouroboros.tools.control_events import _emit_control_event, _handed_to
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.utils import run_cmd, utc_now_iso

log = logging.getLogger(__name__)


from pathlib import Path
from ouroboros.config import runtime_setting
from ouroboros.dialogue_recall import WORDS_DESCRIPTION


def _evolution_restart_block_reason(ctx: ToolContext) -> str:
    if str(ctx.current_task_type or "") != "evolution":
        return ""
    try:
        status = run_cmd(["git", "status", "--porcelain"], cwd=ctx.repo_dir).strip()
        head = run_cmd(["git", "rev-parse", "HEAD"], cwd=ctx.repo_dir).strip()
    except Exception as exc:
        return f"could not verify local git durability: {exc}"
    reviewed_sha = str(getattr(ctx, "last_reviewed_commit_sha", "") or "").strip()
    if reviewed_sha and reviewed_sha == head and not status:
        metadata = getattr(ctx, "task_metadata", {})
        metadata = metadata if isinstance(metadata, dict) else {}
        tx = metadata.get("evolution_transaction")
        tx = tx if isinstance(tx, dict) else {}
        from supervisor.evolution_lifecycle import check_evolution_authority

        authority = check_evolution_authority(
            str(tx.get("campaign_id") or ""),
            str(tx.get("transaction_id") or ""),
            str(getattr(ctx, "task_id", "") or tx.get("task_id") or ""),
            commit_sha=head,
        )
        return "" if authority.get("ok") else (
            "the exact evolution commit receipt is no longer active "
            f"({authority.get('reason') or 'unknown'})"
        )
    if not reviewed_sha:
        return "commit_reviewed has not recorded an exact local commit receipt"
    if reviewed_sha and reviewed_sha != head:
        return "HEAD changed after the last reviewed local commit"
    return "commit_reviewed must create a local reviewed commit before evolution restart"


def _child_candidate_receipt(ctx: ToolContext, refused: Exception, resume: str) -> str:
    """An acting subagent's ordinary call is answered with where it already works, not refused.

    Only Cyber Pro offers this tool to an acting child (a read-only child never reaches it). The parent
    prepares and integrates the candidate; the child's folder is the copy its parent selected, so there is
    nothing to prepare. ``resume=`` names another candidate and stays refused.
    """
    from ouroboros.contracts.task_constraint import normalize_task_constraint

    if getattr(refused, "code", "") != "CANDIDATE_NOT_APPLICABLE" or str(resume or "").strip():
        return ""
    constraint = normalize_task_constraint(getattr(ctx, "task_constraint", None))
    if getattr(constraint, "mode", "") != "acting_subagent":
        return ""  # the managed-update resolver shares the code and keeps its refusal
    from ouroboros.tools.tool_resolution import active_repo_dir_for

    try:
        where = str(active_repo_dir_for(ctx))
    except ValueError as exc:
        where = f"its folder is unavailable ({exc})"
    return ("OK: no separate body candidate is prepared for a subagent: you work in the workspace or copy your "
            f"parent selected ({where}); the parent owns candidate preparation and integration.")


def _prepare_self_change(ctx: ToolContext, resume: str = "", in_place: bool = False) -> str:
    """Prepare (or deliberately resume) this task's body candidate before authoring or testing."""
    from ouroboros import body_candidate, launch_roots

    if in_place and not launch_roots.packaged_body(body_candidate.serving_repo_dir_for(ctx)):  # `prepare` refuses that one
        from ouroboros.config import get_runtime_mode
        from ouroboros.consciousness_authority import effective_runtime_mode

        if effective_runtime_mode(get_runtime_mode(), getattr(ctx, "task_metadata", None)) != "cyber_pro":
            return _publish_tool_result(ctx, ToolResult(
                status="blocked", code="ACCESS_BLOCKED",
                text="⚠️ IN_PLACE_REQUIRES_CYBER_PRO: outside Cyber Pro, self-authoring uses a candidate."))
        if body_candidate.is_bound(ctx):
            return _publish_tool_result(ctx, ToolResult(
                status="blocked", code="ACCESS_BLOCKED",
                text="⚠️ CANDIDATE_ALREADY_BOUND: this task already authors a candidate; in_place applies before it."))
        body_candidate.choose_in_place(ctx)
        return ("OK: by your explicit Cyber Pro decision this task writes the serving checkout directly. "
                "Unfinished edits are live for every reader of that tree."
                + (f"\n\n{roads}" if (roads := body_candidate.entry_contact(ctx)) else ""))
    try:
        bound = body_candidate.prepare(ctx, resume=str(resume or "").strip())
    except body_candidate.CandidateRefused as exc:
        if child_receipt := _child_candidate_receipt(ctx, exc, resume):
            return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=child_receipt))
        return _publish_tool_result(ctx, ToolResult(
            status="blocked", code=exc.code, text=f"⚠️ {exc.code}: {exc.text}"))
    from ouroboros.tools.plan_ask import planning_roots
    from ouroboros.tools.tool_resolution import active_repo_dir_for
    from ouroboros.workspace_copies import same_directory

    explicit = (f"Writes and review_change with root='system_repo', commit_reviewed and self_worktree children given "
                f"workspace_root={bound['path']} now use it")
    try:
        active = active_repo_dir_for(ctx)  # a room or external workspace stays this task's own folder
    except ValueError as exc:  # a room whose folder is unavailable: the candidate is bound, nothing replaces the room
        users = (f"{explicit}; this task's own folder is unavailable ({exc}): defaults that need it fail until it "
                 "returns, never using another folder")
    else:
        if same_directory(active, bound["path"]):
            users = "Body writes, default process cwd, child copies, review and commit_reviewed now use it"
        else:
            try:
                plan = f"plan_task reviews {planning_roots(ctx)[1]}"  # the task's own folder first, else the candidate
            except ValueError as exc:
                plan = f"plan_task refuses ({exc})"
            users = (f"{explicit}, while default writes, review_change without root, commands without cwd and "
                     f"delegate_start runs still use {active}; {plan} (pass cwd={bound['path']} for commands in the "
                     "candidate)")
    return (
        f"OK: body candidate {bound['candidate_id']} is {bound['state']} — path {bound['path']}, branch "
        f"{bound['branch']}, base {str(bound['base_sha'])[:12]}. {users}; processes started inside it get an "
        f"isolated HOME/data/settings environment. The running body at {bound['repo_dir']} is unchanged until "
        "an exact reviewed commit is adopted with request_restart(adopt_commit=...), or published through the Git/PR tools."
        + (f" The earlier checkout of this task was gone; its commits remain on branch {bound['previous_branch']}."
           if bound.get("previous_branch") else "") + body_candidate.attribution_note(bound.get("attribution"))
        + (f"\n{neighbours}" if (neighbours := body_candidate.neighbour_note(ctx, with_ended=True)) else "")
        + (f"\n\n{roads}" if bound["state"] != "bound" and (roads := body_candidate.entry_contact(ctx)) else "")
    )


def _restart_receipt_failure(ctx: ToolContext, receipt: dict, text: str) -> str:
    """Keep an unknown ACK distinct from a known refusal, with the same request identity."""
    refused = receipt.get("status") in {"refused", "released"}
    return _publish_tool_result(ctx, ToolResult(
        status="blocked" if refused else "unavailable",
        code="LEGACY_BLOCKED" if refused else "LEGACY_UNAVAILABLE", text=text,
        meta={"request_id": receipt["request_id"], "restart_status": receipt["status"],
              **({"operation_outcome": "unknown"} if not refused else {}),
              **({"refusal": receipt["refusal"]} if receipt.get("refusal") else {})},
    ))


def _request_restart(ctx: ToolContext, reason: str, adopt_commit: str = "") -> str:
    from ouroboros.tools.control_events import request_restart_intent

    prior = getattr(ctx, "pending_restart_request", None)
    if prior and (prior["task_id"], prior["task_attempt"]) == (str(ctx.task_id or ""), int(getattr(ctx, "task_attempt", None) or 1)):
        receipt = request_restart_intent(ctx, prior["reason"])
        return ("Restart requested. The previously acknowledged request is unchanged." if receipt.get("status") in {"accepted", "ready"}
                else _restart_receipt_failure(ctx, receipt,
                    f"RESTART_{receipt['status'].upper()}: request {prior['request_id']}; no new request sent."))
    block_reason = _evolution_restart_block_reason(ctx)
    if block_reason:
        return f"⚠️ RESTART_BLOCKED: in evolution mode, {block_reason}."
    is_evolution = str(ctx.current_task_type or "") == "evolution"
    stated = str(reason or "").strip()
    restart_reason = stated or "agent_requested_restart"
    import json

    from ouroboros import body_adoption, body_candidate, launch_roots

    serving_dir = body_candidate.serving_repo_dir_for(ctx)
    adoption_note, handoff = "", None
    try:  # the restart marker names the SERVING checkout's expected state, never the candidate's
        if is_evolution and body_candidate.is_bound(ctx) and not str(adopt_commit or "").strip():
            adopt_commit = run_cmd(["git", "rev-parse", "HEAD"], cwd=ctx.repo_dir).strip()
        if str(adopt_commit or "").strip():
            handoff = body_adoption.authorize(ctx, adopt_commit, reason=restart_reason)
            said = (body_adoption.tests_text(handoff.get("tests") or {}),
                    body_adoption.official_relation_text(handoff.get("official_relation") or {}))
            adoption_note = " ".join((f" It adopts candidate commit {handoff['cand'][:12]} onto {handoff['branch']} "
                                      "once this generation's readers have stopped.", *filter(None, said)))
    except body_adoption.AdoptionRefused as exc:
        return f"⚠️ RESTART_BLOCKED: {exc.code}: {exc.text}"
    if not adoption_note and body_candidate.is_bound(ctx):
        adoption_note = " The candidate is NOT adopted by this restart; it stays retained."
    # Defect 4 of #6659: the tool never writes ``state/pending_restart_verify.json`` itself. It
    # names the expected commit and branch (and the exact Evolution claim) on the request, and
    # the supervisor writes the record only when it ACCEPTS: a plain request refused behind a
    # pending Evolution restart can no longer replace that claim before the refusal lands.
    expected_sha = expected_branch = ""
    evolution_claim = {}
    if not launch_roots.packaged_body():  # the package records a wake only at exit, not a commit to verify
        try:
            sha = handoff["cand"] if handoff else run_cmd(["git", "rev-parse", "HEAD"], cwd=serving_dir)
            branch = run_cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=serving_dir)
            if is_evolution:
                metadata = getattr(ctx, "task_metadata", {})
                metadata = metadata if isinstance(metadata, dict) else {}
                tx = metadata.get("evolution_transaction")
                tx = tx if isinstance(tx, dict) else {}
                evolution_claim = {
                    "campaign_id": str(tx.get("campaign_id") or ""),
                    "transaction_id": str(tx.get("transaction_id") or ""),
                    "task_id": str(ctx.task_id or tx.get("task_id") or ""),
                    "commit_sha": str(sha or "").strip(),
                }
            expected_sha, expected_branch = str(sha or "").strip(), str(branch or "").strip()
            if evolution_claim:
                ctx.pending_restart_is_evolution = True
                try:
                    from supervisor.evolution_lifecycle import update_evolution_transaction

                    update_evolution_transaction(
                        str(ctx.task_id or ""),
                        restart_decision="requested",
                        restart_required=True,
                        restart_requested_at=utc_now_iso(),
                        restart_expected_sha=str(sha or "").strip(),
                    )
                except Exception:
                    log.debug("Failed to record evolution restart request", exc_info=True)
        except Exception as exc:
            log.debug("Failed to read VERSION file or git ref for restart verification", exc_info=True)
            if is_evolution:
                return (
                    "⚠️ RESTART_BLOCKED: the exact evolution restart receipt could not "
                    f"be persisted ({exc})."
                )
    ctx.pending_restart_reason = restart_reason
    receipt = request_restart_intent(ctx, restart_reason, evolution=is_evolution,
                                     expected_sha=expected_sha, expected_branch=expected_branch,
                                     evolution_claim=evolution_claim or None)
    if receipt.get("status") not in {"accepted", "ready"}:
        return _restart_receipt_failure(ctx, receipt,
                f"RESTART_{receipt['status'].upper()}: request {receipt['request_id']}. "
                "Host acceptance is not confirmed; do not claim that new work is held. "
                "Calling again checks this same request.")
    ctx.last_push_succeeded = False
    ctx.last_reviewed_commit_sha = ""
    # The reason is the caller's own text, kept exact for the restart binding: quoted after the host's facts,
    # never stated as one of them.
    said = (f" Reason (the caller's own words): {json.dumps(stated, ensure_ascii=False)}." if stated
            else " No reason was given; the host default agent_requested_restart is recorded.")
    return f"Restart requested.{adoption_note}{said}"


def self_change_tool_entries() -> list:
    """The two verbs of own-body self-change, in catalog order: prepare the candidate, restart (and adopt)."""
    return [
        ToolEntry("prepare_self_change", {
            "name": "prepare_self_change",
            "description": (
                "Prepare this task's own-body candidate BEFORE running tests, scripts or commands that author or "
                "exercise Ouroboros's code: a separate checkout at the running body's commit, so unfinished work "
                "never reaches the files the live server imports. Body file writes and acting self_worktree "
                "children prepare it automatically; processes do not, so call this first for process-first work. "
                "Idempotent. resume deliberately continues ONE exact retained candidate (its id, owner task or "
                "branch) whose previous owner has ended. The receipt, like the first automatic bind, names other open "
                "candidates with the paths they have changed, read at that moment. in_place is Cyber Pro's explicit "
                "decision to edit the serving checkout directly instead. An ordinary call from a child is answered with the "
                "workspace or copy its parent selected, whose candidate the parent prepares or resumes."),
            "parameters": {"type": "object", "properties": {
                "resume": {"type": "string", "description": "Exact retained candidate to continue; omit for this task's own."},
                "in_place": {"type": "boolean", "description": "Cyber Pro only: author the serving checkout directly."},
            }, "required": []},
        }, _prepare_self_change),
        ToolEntry("request_restart", {
            "name": "request_restart",
            "description": (
                "Ask supervisor to restart runtime after this task finalizes; confirmed acceptance holds new "
                "independent background work for Restart, never the owner's conversation (saved only in the final "
                "drain). An unconfirmed reply proves no acceptance. "
                "evolution requires its exact active commit receipt. A restart alone adopts nothing: pass "
                "adopt_commit (the exact reviewed commit of your body candidate) to adopt it locally at this "
                "restart, after the running generation's readers have stopped."),
            "parameters": {"type": "object", "properties": {
                "reason": {"type": "string"},
                "adopt_commit": {"type": "string", "description": "Exact reviewed candidate commit SHA to adopt at this restart; it needs that commit's passing post-commit run on record: selected over the whole candidate delta, or full (verifier, cutover or broad changes, Cyber Pro's unreviewed commits). Only full evidence permits this adoption's automatic branch/tag push."},
            }, "required": ["reason"]},
        }, _request_restart),
    ]


def _set_tool_timeout(ctx: ToolContext, seconds: int) -> str:
    """Persist the tool timeout, one field under the settings lock, and apply it at once."""
    try:
        timeout_sec = int(seconds)
    except (TypeError, ValueError):
        return f"⚠️ TOOL_ARG_ERROR (set_tool_timeout): invalid seconds={seconds!r}"
    if timeout_sec < 1:
        return "⚠️ TOOL_ARG_ERROR (set_tool_timeout): seconds must be >= 1"

    # Only this field is written: the runtime mode and every other saved value stay as they are on
    # disk (an owner's pending next-boot mode included), so the agent cannot change its Access or
    # lower a ratcheted mode here, and the process environment takes the field alone.
    from ouroboros.config import apply_settings_to_env
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document, settings_document_mutation

    fields = {"OUROBOROS_TOOL_TIMEOUT_SEC": timeout_sec}
    with settings_document_mutation():
        _owner_update_settings(fields_on_saved_document(fields))
        apply_settings_to_env(fields, keys=fields)
    return f"OK: OUROBOROS_TOOL_TIMEOUT_SEC set to {timeout_sec}s and applied immediately."


def _promote_to_stable(ctx: ToolContext, reason: str) -> str:
    event = {"type": "promote_to_stable", "reason": reason, "ts": utc_now_iso()}
    if str(ctx.current_task_type or "") == "evolution":
        metadata = getattr(ctx, "task_metadata", {})
        metadata = metadata if isinstance(metadata, dict) else {}
        tx = metadata.get("evolution_transaction")
        tx = tx if isinstance(tx, dict) else {}
        event["evolution_claim"] = {
            "campaign_id": str(tx.get("campaign_id") or ""),
            "transaction_id": str(tx.get("transaction_id") or ""),
            "task_id": str(getattr(ctx, "task_id", "") or tx.get("task_id") or ""),
            "commit_sha": str(
                getattr(ctx, "last_reviewed_commit_sha", "") or tx.get("commit_sha") or ""
            ),
        }
    ctx.pending_events.append(event)
    return f"Promote to stable requested: {reason}"


def _request_deep_self_review(ctx: ToolContext, reason: str, reviewer: str = "") -> str:
    # The executor is the one enabled catalog row the caller names (decision 3A),
    # else the Main model; availability follows that row (a native inspection
    # episode or a delegated session), not a model key alone.
    from ouroboros.deep_self_review import deep_review_route, deep_review_unavailable_text
    from ouroboros.consciousness_authority import consciousness_origin_metadata
    from ouroboros.peer_letters import separate_work_refusal

    if refusal := separate_work_refusal(getattr(ctx, "task_metadata", None), "a deep self-review"):
        return publish_no_effect(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=refusal))
    reviewer = str(reviewer or "").strip()
    if reviewer:
        from ouroboros.tools.arg_feedback import argument_refusal
        from ouroboros.tools.review_change import ReviewChangeArgumentError, system_review_row

        try:
            unavailable, identity = deep_review_route(system_review_row(reviewer))
        except ReviewChangeArgumentError as exc:
            return argument_refusal(ctx, "TOOL_ARG_ERROR (request_deep_self_review)", [str(exc)],
                                    effect="No review was queued.")
    else:
        unavailable, identity = deep_review_route()
    if unavailable:
        return publish_no_effect(ctx, ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE", text=deep_review_unavailable_text(unavailable)))
    # A consciousness turn names itself: the review root then goes through the ONE
    # admission door and its spend stays inside the consciousness allowance.
    ctx.pending_events.append({"type": "deep_self_review_request", "reason": reason, "reviewer": reviewer,
                               "model": identity, "ts": utc_now_iso(),
                               **consciousness_origin_metadata({**(getattr(ctx, "task_metadata", None) or {}), "task_id": str(getattr(ctx, "task_id", "") or "")}, started_root=True)})
    return (f"Deep self-review requested (reviewer: {reviewer or 'Main'}, runs on {identity}). "
            "It will be queued and executed asynchronously.")


# The schema beside its handler: _chat_history reads exactly these argument names, so one place owns them.
CHAT_HISTORY_SCHEMA = {
    "name": "chat_history",
    "description": "Live and archived chat messages: exact provenance/date filters, substring search or words, pagination.",
    "parameters": {"type": "object", "properties": {
        "count": {"type": "integer", "default": 100, "description": "How many rows to return. With words, the first of the requested order; otherwise the latest."},
        "offset": {"type": "integer", "default": 0, "description": "How many rows to skip in that order. Without words, skip that many from the latest."},
        "search": {"type": "string", "default": "", "description": "Ignores case; not with words, room_id, voice or order. Reads every row unless dated, or conversation_id is sparse and indexed."},
        "provider": {"type": "string", "default": "", "description": "Transport provider"},
        "account_id": {"type": "string", "default": "", "description": "Transport account ID"},
        "conversation_id": {"type": "string", "default": "", "description": "Transport conversation ID"},
        "thread_id": {"type": "string", "default": "", "description": "Transport thread ID"},
        "actor_id": {"type": "string", "default": "", "description": "Platform actor ID"},
        "date_from": {"type": "string", "default": "", "description": "Inclusive ISO-8601 start"},
        "date_to": {"type": "string", "default": "", "description": "Inclusive ISO-8601 end"},
        "snapshot": {"type": "string", "default": "", "description": "Opaque first-page token; reuse with offset to refuse shifted/mixed pages"},
        "words": {"type": "array", "items": {"type": "string"}, "description": WORDS_DESCRIPTION},
        "room_id": {"type": "string", "description": "With words: one room's chat id (1 is Main)."},
        "voice": {"type": "string", "enum": ["owner"], "description": "With words: only my human's rows, an answered card's question too."},
        "order": {"type": "string", "enum": ["newest", "oldest"], "description": "With words: newest (default) or oldest first by recorded time; oldest puts an original before its later restatements."},
    }, "required": [], "additionalProperties": False},
}


@completed_local_read
def _chat_history(
    ctx: ToolContext, count: int = 100, offset: int = 0, search: str = "",
    snapshot: str = "", words: list | None = None, room_id: str = "", voice: str = "", order: str = "",
    **filters: str,
) -> str:
    from ouroboros import dialogue_recall
    from ouroboros.memory import Memory
    from ouroboros.tools.arg_feedback import argument_refusal

    try:  # words, room_id, voice and order: the words reader (``dialogue_recall``); without them, the legacy one
        query, room = dialogue_recall.check_arguments(words, search=search, room_id=room_id, voice=voice, order=order,
                                                      filters=filters)
    except ValueError as exc:
        return argument_refusal(ctx, "TOOL_ARG_ERROR (chat_history)", dialogue_recall.refusal_problems(ctx, exc, words, room_id), effect="Nothing was read.")
    metadata = getattr(ctx, "task_metadata", {}) if isinstance(
        getattr(ctx, "task_metadata", {}), dict
    ) else {}
    canonical_root = Path(str(
        metadata.get("budget_drive_root")
        or getattr(ctx, "budget_drive_root", "")
        or ctx.drive_root
    ))
    mem = Memory(drive_root=canonical_root)
    # Full project awareness (v6.32.0): the one mind's active recall spans every
    # thread (main + projects). The project-task working FOCUS is applied to the
    # passive default context only, never to this deliberate recall tool.
    if query is not None:
        return dialogue_recall.words_history(mem, query, ctx=ctx, room=room, voice=voice, order=order, count=count,
                                             offset=offset, snapshot=snapshot, filters=filters)
    return mem.chat_history(
        count=count, offset=offset, search=search, snapshot=snapshot, **filters,
    )


def _update_scratchpad(ctx: ToolContext, content: str, replaces: list | None = None, draft_source: str = "") -> str:
    """LLM-driven scratchpad write (Constitution P5: LLM-first): append a timestamped block, or
    fold the named blocks into one text the integrating mind accepts (#918; ``Memory.fold_scratchpad_blocks``)."""
    if not content or not isinstance(content, str) or len(content.strip()) < 10:
        return (
            _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=("⚠️ REJECTED: content is empty or too short "
            f"(got {type(content).__name__}, len={len(content) if isinstance(content, str) else 'N/A'}). "
            "Scratchpad must have meaningful content (10+ chars). "
            "This likely means the tool call was malformed — check your arguments.")))
        )
    if replaces is not None and not (isinstance(replaces, list) and all(isinstance(item, str) for item in replaces)):
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            "⚠️ REJECTED: replaces is a list of block sha256 strings (shown after each block's heading).")))
    from ouroboros.memory import Memory, ScratchpadFoldFailed, ScratchpadProjectionStale, scratchpad_block_sha256
    from ouroboros.knowledge import focus_signature
    from ouroboros.tool_access import canonical_data_root

    # One working memory, every room (P1): the scratchpad is the same file in the main chat, in a project room and in
    # an external conversation, so a project-scoped turn writes it like any other turn. The root follows _chat_history's
    # same precedence, so a forked execution drive still remembers into the canonical root the next context reads.
    mem = Memory(drive_root=canonical_data_root(ctx))
    mem.ensure_files()
    # The accepting focus, signed by the host; never a model name standing for authorship.
    metadata = {
        "focus": focus_signature(ctx)["focus"],
        "task_id": str(getattr(ctx, "task_id", "") or ""),
        "task_type": str(getattr(ctx, "current_task_type", "") or ""),
        "delegation_role": str((getattr(ctx, "task_metadata", {}) or {}).get("delegation_role", "")) if isinstance(getattr(ctx, "task_metadata", {}), dict) else "",
    }
    draft = str(draft_source or "").strip()
    stale = ""
    try:
        if replaces:
            written = mem.fold_scratchpad_blocks(content, replaces, metadata=metadata, draft_source=draft)
        else:
            written = mem.append_scratchpad_block(content, source="task", metadata={
                **metadata, **({"draft_source": draft} if draft else {})})
    except ScratchpadProjectionStale as error:
        written, stale = error.result, str(error)
    except ScratchpadFoldFailed as error:
        return _fold_refusal(ctx, error)
    except RuntimeError as exc:
        if "LEGACY_SCRATCHPAD_REQUIRES_MANUAL_UPGRADE" in str(exc):
            return _publish_tool_result(ctx, ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text=(f"⚠️ {exc}")))
        raise
    if replaces:
        fold = written["block"]
        text = (f"OK: scratchpad fold applied: {len(written['sources'])} blocks "
                f"({sum(len(str(block.get('content', ''))) for block in written['sources'])} chars) replaced by one "
                f"fold block ({len(content)} chars, sha256 {scratchpad_block_sha256(fold)}); exact originals journaled "
                f"at entry_id={written['entry_id']}: {mem.scratchpad_journal_reader(ctx)}. "
                f"Active now: {written['blocks_after']} blocks, {written['content_len']} chars.")
    else:
        text = (f"OK: scratchpad block appended ({len(content)} chars, ts={written.get('ts', '?')[:16]}, "
                f"sha256 {scratchpad_block_sha256(written)})")
    if not stale:
        return text
    return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=text + (
        f"\n⚠️ SCRATCHPAD_PROJECTION_STALE: the canonical blocks hold this change, but the memory/scratchpad.md "
        f"projection was not regenerated ({stale}); the next context renders the canonical blocks and the next "
        "scratchpad write regenerates the file.")))


def _fold_refusal(ctx: ToolContext, error: RuntimeError) -> str:
    """No block changed (``ScratchpadFoldFailed``): a conflict names what is active now, a failure its cause."""
    from ouroboros.memory import scratchpad_block_sha256 as sha256
    from ouroboros.tool_access import canonical_data_root
    from ouroboros.tool_access_reads import canonical_runtime_reader

    if error.kind not in ("not_active", "ambiguous"):
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE", text=(
            f"⚠️ SCRATCHPAD_FOLD_FAILED ({error.kind}): {error}; no block changed — every active block stays "
            "(a preserved source row without blocks_folded in memory/scratchpad_journal.jsonl is preparation only).")))
    active = "\n".join(f"- [{str(block.get('ts', ''))[:16]} — {block.get('source', '?')}] sha256 {sha256(block)}: "
                       f"{' '.join(str(block.get('content', '')).split())[:80]}" for block in reversed(error.active))
    reader = canonical_runtime_reader(ctx, canonical_data_root(ctx), "memory/scratchpad_blocks.json")
    return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE", text=(
        f"⚠️ SCRATCHPAD_FOLD_CONFLICT ({error.kind}): {error}; no block changed. Another focus may have folded "
        "them, or the view is older. Your earlier Scratchpad section may be stale. "
        f"Read the complete current blocks with {reader}. "
        f"Active blocks observed at this refusal, newest first (previews):\n{active}")))


def owner_contact_refusal(ctx: ToolContext, chat_id: object) -> str:
    """The owner-note gate shared by service-style notices and scheduled notes.

    A delegated child answers its parent, and a Presence or agent-to-agent turn
    speaks for an external conversation. Presence roots have a separate,
    source-bound private Main contact through ``_main_notice_refusal``; that
    exception does not grant scheduled notes or a generic service-notice voice.
    A note started by ordinary consciousness is legitimate contact (BIBLE P0).
    """
    from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
    from ouroboros.dialogue_provenance import presence_caller_binding

    for attr in ("task_metadata", "task_contract"):
        data = getattr(ctx, attr, None)
        if not isinstance(data, dict):
            continue
        lineage = data.get("lineage") if isinstance(data.get("lineage"), dict) else {}
        if (str(data.get("delegation_role") or lineage.get("delegation_role") or "").strip() == "subagent"
                or str(data.get("parent_task_id") or lineage.get("parent_task_id") or "").strip()):
            return "a delegated task reports to its parent (final result, tree_note or escalate), which decides what reaches the owner"
    if presence_caller_binding(ctx) is not None:
        return "a Presence turn speaks for its external conversation, not in the owner's main chat"
    if is_a2a_chat_id(chat_id):
        return "an agent-to-agent conversation has no main-chat voice"
    return ""


# The refusal for a root already in Main: it names destination='current' itself, so the caller adds no remedy.
_IN_MAIN = ("this root already runs in Main, its current room, so destination='current' reaches your human there; "
            "'main' is for a Project or owner-started root, and this one is neither")


def _main_notice_refusal(ctx: ToolContext, chat_id: object, *, asked_main: bool = False) -> str:
    """Why this caller may not address Main, or "" when it may.

    A retained Presence root uses source-bound private contact. Other callers
    need an owner-visible root room (a Project or an owner-started root).
    ``asked_main`` marks the caller that chose ``destination="main"`` itself: only
    that refusal names Main as the room the caller already runs in; the relay
    return path shares the rule but not the sentence.
    """
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID, WEB_UI_CHAT_ID
    from ouroboros.dialogue_provenance import run_origin

    from ouroboros.presence_owner_contact import contact_origin
    try:
        if contact_origin(ctx) is not None:
            return ""
    except (OSError, ValueError) as exc:
        return str(exc)
    if refusal := owner_contact_refusal(ctx, chat_id):
        return refusal
    if str(chat_id) == str(HIDDEN_CHAT_ID):
        return "a hidden/headless conversation is not an owner-visible root room"
    # Positive external transport ids can share the Project range; neither a
    # number (Main's own id included: a wake or scheduled root runs there too)
    # nor an agent-supplied destination proves an owner-visible room.
    from ouroboros.projects_registry import project_chat_for_task_tree, reserved_project_chat_ids
    from ouroboros.tool_access import canonical_data_root

    try:
        visible_chat = int(chat_id)
    except (TypeError, ValueError):
        return "the current chat has no proven owner-visible destination"
    data_root = canonical_data_root(ctx)
    projects = reserved_project_chat_ids(data_root)
    # The durable binding is the one truth about a root's Project: a mid-run
    # conversion or self-scope binds it without ever reaching current_chat_id.
    bound_chat = project_chat_for_task_tree(data_root, str(getattr(ctx, "task_id", "") or ""))
    if (visible_chat not in projects and bound_chat not in projects
            and not run_origin({"metadata": getattr(ctx, "task_metadata", None)})["owner_ingress"]):
        if asked_main and visible_chat == WEB_UI_CHAT_ID:
            # A wake or scheduled root already runs in Main: the host set its current room to the
            # owner's main chat, so destination='current' reaches the owner there. Saying so grants no
            # owner voice (the refusal stands); it only names the room the caller is in.
            return _IN_MAIN
        return "this root is neither bound to a registered Project nor started by the owner"
    return ""


def _send_user_message(ctx: ToolContext, text: str, reason: str = "", destination: str = "current",
                       reply_to_relay: str | None = None, request_id: str = "", about_work: str = "") -> str:
    """Send a separate owner reply without completing the ongoing task.

    ``destination="main"`` addresses the owner's main chat from an owner-visible
    root room: the row is typed ``main_notice``, written to Main whatever the
    sender's Project binding and shown by that Project too (one row,
    ``room_membership.row_rooms``); it never counts as the task's final answer.
    When to send one is the model's judgment (BIBLE P5); no host counter or
    timer triggers it.
    """
    chat_id = getattr(ctx, "current_chat_id", None)
    if chat_id is None or chat_id == "":  # 0 is a real hidden session, not absence
        return publish_no_effect(ctx, ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE", text=("⚠️ No active chat — cannot send proactive message.")))
    if not text or not text.strip():
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=("⚠️ Empty message.")))
    if reply_to_relay == "" and not any(open_.get("quotes") or open_["source"].get("chat_id") for open_ in (getattr(ctx, "_open_relays", None) or {}).values()):
        # Engines that fill every optional field send "" for a return they do not mean (Grok, 27.10 stand call); with
        # nothing open to return to but a hidden work's bare note (chat 0), it is an ordinary send.
        reply_to_relay = None
    # Models may fill optional keys: an empty value is the omitted default.
    target = str(destination or "").strip().lower() or "current"
    if target not in ("current", "main"):
        from ouroboros.tools.arg_feedback import argument_refusal

        return publish_no_effect(ctx, argument_refusal(ctx, "SEND_USER_MESSAGE_DESTINATION", [
            f"destination={destination!r} is not a destination; use 'current' (this room) or 'main' (the owner's main chat)",
        ], effect="Nothing was sent."), tool_name="send_user_message")
    if target == "main":
        refusal = _main_notice_refusal(ctx, chat_id, asked_main=True)
        if refusal:
            remedy = "" if refusal == _IN_MAIN else "; destination='current' still writes this work's own room"
            return publish_no_effect(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(
                f"⚠️ MAIN_NOTICE_BLOCKED: destination='main' refused: {refusal}. Nothing was sent{remedy}.")))
        from ouroboros.presence_owner_contact import ContactRequestConflict, ContactRequestInvalid, contact_origin, send_main_message
        try:
            origin = contact_origin(ctx)
            if origin is not None:
                if reply_to_relay is not None:
                    raise ContactRequestInvalid("omit reply_to_relay; Presence Main contact uses its host-bound source")
                receipt = send_main_message(ctx, text, origin, request_id)
                ctx._owner_message_sent = True
                return receipt
        except ContactRequestConflict as exc:
            return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
                f"OWNER_CONTACT_REQUEST_CONFLICT: {exc}. The original message is unchanged. "
                "Use a new request_id only for an intentional new message.")))
        except ContactRequestInvalid as exc:
            return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
                text=f"TOOL_ARG_ERROR: {exc}. Nothing was sent."))
        except (OSError, ValueError) as exc:
            return _publish_tool_result(ctx, ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE",
                text=f"OWNER_CONTACT_UNAVAILABLE: {exc}. Retry the same request_id and words."))
        from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
        from ouroboros.project_dialogue import MAIN_NOTICE_TYPE

        chat_id, system_type = WEB_UI_CHAT_ID, MAIN_NOTICE_TYPE
    else:
        # Discriminates the row from a bare final on history replay: the client treats an UNtyped assistant row with a
        # task_id as the task's last word and would finalize a still-running live card. Persisted like media rows via
        # log_chat(record_type=...).
        system_type = "proactive_message"

    relay = {}
    reply_meta = {}
    work = str(about_work or "").strip()
    if work:
        if reply_to_relay is not None or not _handed_to(ctx, work) or owner_contact_refusal(ctx, chat_id):
            return publish_no_effect(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(
                "WORK_REPLY_TARGET_UNVERIFIED: choose a task this owner turn just started or told. Nothing was sent.")))
        reply_meta["about_work_task_id"] = work
    if reply_to_relay is not None:
        from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID, is_a2a_chat_id
        from ouroboros.owner_relay import select_return
        from ouroboros.chat_references import resolve_reply
        from ouroboros.task_results import resolve_ctx_lineage
        from ouroboros.tool_access import canonical_data_root
        relay, error = select_return(ctx, reply_to_relay)
        error = error or owner_contact_refusal(ctx, chat_id)
        if not error and relay.get("work_reply"):
            source_chat = relay["source"].get("chat_id")
            if (isinstance(chat_id, bool) or str(chat_id) == str(HIDDEN_CHAT_ID)
                    or not resolve_ctx_lineage(ctx).get("is_root_task")
                    or type(source_chat) is not int or source_chat <= 0 or is_a2a_chat_id(source_chat)):
                error = "RELAY_RETURN_UNRESOLVED: only an owner-visible root task may answer a direct owner Reply in its source room. Nothing was sent."
        elif relay and relay["source"]["chat_id"] != chat_id:
            error = error or _main_notice_refusal(ctx, chat_id)
        if error:
            return publish_no_effect(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=error, meta={"reason_code": "RELAY_RETURN_UNRESOLVED"}))
        chat_id, system_type = relay["source"]["chat_id"], "relay_reply"
        source_root = relay.get("_owner_source_roots", {}).get(relay["source"]["address"]) or canonical_data_root(ctx)
        try:
            resolved = resolve_reply(source_root, relay["source"]["address"]) if source_root is not None else {}
        except Exception:
            if not relay.get("work_reply"):
                raise
            resolved = {}
        if relay.get("work_reply") and (not isinstance(resolved, dict) or not resolved
                                        or resolved.get("unresolved") or resolved.get("chat_id") != chat_id):
            return publish_no_effect(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(
                f"RELAY_RETURN_UNRESOLVED: originating message {relay['source']['address']} is unavailable in room {chat_id}. Nothing was sent."
            ), meta={"reason_code": "RELAY_RETURN_UNRESOLVED"}))
        from ouroboros.tools.owner_delivery import work_reply_attachment_meta
        reply_meta = {"reply_to": resolved, "reply_to_relay": relay["relay_id"], **work_reply_attachment_meta(ctx, relay)}
    from ouroboros.mermaid_repair import authoring_step, delivered_text, unshown
    from ouroboros.tools.owner_delivery import deliver_owner_event, own_words, publish_delivery_receipt, stamp_lineage
    from ouroboros.utils import append_jsonl
    event = stamp_lineage(ctx, {
        "type": "send_message",
        "chat_id": chat_id,
        "text": text if relay else delivered_text(ctx, text, field="message", step=authoring_step(ctx, emission=True)),
        "format": "markdown",
        "is_progress": False,
        "system_type": system_type,
        "progress_meta": reply_meta,
        "ts": utc_now_iso(),
    }, said=None if relay else own_words(ctx, "send_user_message", "text", text))  # the producer, before the debt
    text = event["text"]  # and the dispatch; the call's own words shown unchanged name their author, a relay's none
    if relay:
        # A relay's answer is owed before the queue sees it (the terminal outbox, as Presence Main contact is):
        # a send that fails after enqueue is retried under this id, and the open return retires only once owed.
        # My human's Reply to a work is owed one answer: its id is the accepted relay's alone, so a Continue or retry
        # still holding it meets the first answer as registered (words, author, source row) and sends nothing new.
        from supervisor.terminal_delivery import register_pending_delivery
        from ouroboros.terminal_outbox import answer_stands  # canonical_data_root: imported where the relay was selected

        once = relay.get("work_reply") is True
        event["delivery_id"] = f"relay-return:{relay['relay_id']}" + ("" if once else f":{getattr(ctx, 'task_id', '') or ''}")
        standing = _first_answer_witness(ctx, event) if once else {}
        owed = unshown([text], lambda: answer_stands(canonical_data_root(ctx), event["delivery_id"], standing if once else None),
                       unreadable=(OSError, ValueError))  # unread (None) tells no answer: nothing repaired, owed or sent
        if owed:  # keyed by the answer's own id: a retry of the same words reads the first repair's row, buying none
            text = event["text"] = delivered_text(ctx, text, field="message", step=event["delivery_id"])
        if owed is None or not register_pending_delivery(canonical_data_root(ctx), event, **({"standing": standing} if once else {})):
            return publish_no_effect(ctx, ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE", text=(
                f"⚠️ RELAY_RETURN_NOT_OWED: the answer to relay {relay['relay_id']} could not be recorded for delivery. "
                "Nothing was sent and the relay stays open; retry the same words."), meta={"reason_code": "RELAY_RETURN_NOT_OWED"}))
        if standing.get("state"):
            return _relay_answered(ctx, relay, event["delivery_id"], standing["state"])
    mode = deliver_owner_event(ctx, event)
    append_jsonl(ctx.drive_logs() / "events.jsonl", {
        "ts": utc_now_iso(),
        "type": "proactive_message",
        "task_id": str(getattr(ctx, "task_id", "") or ""),
        "reason": reason,
        "destination": target,
        "transport_mode": mode,
        "text_preview": text[:200],
    })
    if relay:
        return _relay_answered(ctx, relay, event["delivery_id"], live=mode == "live")
    if target == "main":
        return "OK: notice accepted for delivery to the main chat." if mode == "live" else "OK: notice queued for delivery to the main chat."
    return publish_delivery_receipt(ctx, event, mode, "message")


_FIRST_ANSWER_WITNESS_LIMIT = 50


def _is_first_answer_row(row: object, *, chat_id: int, delivery_id: str, relay_id: str,
                         reply_address: str, reply_sha256: str = "") -> bool:
    """Whether one saved chat row is the genuine ``relay_reply`` answer to this Reply in its source room."""
    if not isinstance(row, dict):
        return False
    row_chat = row.get("chat_id")
    if (type(row_chat) is not int or row_chat != chat_id
            or row.get("direction") != "out" or row.get("role") == "system"
            or row.get("type") != "relay_reply" or row.get("is_progress")
            or row.get("client_message_id") != delivery_id
            or row.get("reply_to_relay") != relay_id):
        return False
    row_delivery = row.get("delivery_id")
    if row_delivery not in (None, "", delivery_id):
        return False
    reply = row.get("reply_to")
    if not isinstance(reply, dict) or reply.get("unresolved") or reply.get("address") != reply_address:
        return False
    reply_chat = reply.get("chat_id")
    if reply_chat is not None and (type(reply_chat) is not int or reply_chat != chat_id):
        return False
    row_sha = reply.get("row_sha256")
    if reply_sha256 and row_sha not in (None, "", reply_sha256):
        return False
    return True


def _first_answer_witness(ctx: ToolContext, event: dict) -> dict:
    """Outbox registration standing for a Reply: recover the kept answer by its delivery ID after outbox expiry.
    See ``first_answer_recorded``; a saved answer is not a transport receipt."""
    from ouroboros.tool_access import canonical_data_root

    meta = event.get("progress_meta") if isinstance(event.get("progress_meta"), dict) else {}
    did = meta["row_client_message_id"] = str(event.get("delivery_id") or "")
    chat_id, relay_id = event.get("chat_id"), str(meta.get("reply_to_relay") or "")
    reply_to = meta.get("reply_to") if isinstance(meta.get("reply_to"), dict) else {}
    reply_address, reply_sha256 = str(reply_to.get("address") or ""), str(reply_to.get("row_sha256") or "")
    if reply_to.get("unresolved"):
        return {"recorded": None}
    return {"recorded": first_answer_recorded(canonical_data_root(ctx), did, chat_id, relay_id, reply_address, reply_sha256)}


def first_answer_recorded(root: object, did: str, chat_id: object, relay_id: str, reply_address: str,
                          reply_sha256: str = "", *, retry_busy: bool = False) -> bool | None:
    """``_first_answer_witness``'s history read, also the settlement's (``unanswered_owner_mail``): True on a verified
    row, False only on an empty read over complete gap-free history from the Reply onward, None on any doubt.
    ``retry_busy``: a busy store (``StoreBusy``) is owed a repeat by the caller instead of ``None`` doubt."""
    from ouroboros import chat_chain, dialogue_store
    from ouroboros.store import StoreBusy

    if not did or type(chat_id) is not int or chat_id <= 0 or not relay_id or not reply_address:
        return None
    try:
        coverage = None
        try:
            source_row, resolution = chat_chain.resolve_row(root, reply_address)
            source_seq = resolution.get("seq") if source_row is not None and isinstance(resolution, dict) else None
            lower = source_seq + 1 if type(source_seq) is int and source_seq >= 0 else 0
            coverage = dialogue_store.range_coverage(root, "chat", lower=lower)
        except Exception as exc:
            if retry_busy and isinstance(exc, StoreBusy):
                raise
            log.warning("History coverage unreadable for %s: negative witness will stay unknown", did, exc_info=True)
        rows = dialogue_store.rows_by_client_id(root, did, chat_id=chat_id, limit=_FIRST_ANSWER_WITNESS_LIMIT)
        if any(_is_first_answer_row(getattr(entry, "row", None), chat_id=chat_id, delivery_id=did, relay_id=relay_id,
                                    reply_address=reply_address, reply_sha256=reply_sha256) for entry in rows):
            return True
        if rows or not isinstance(coverage, dict) or not coverage.get("imported") or coverage.get("gaps"):
            log.warning("History witness for %s is inconclusive (rows=%d, coverage=%s); standing is unknown",
                        did, len(rows), coverage)
            return None
        return False
    except Exception as exc:
        if retry_busy and isinstance(exc, StoreBusy):
            raise
        log.warning("History unreadable for %s: its first answer's standing is unknown", did, exc_info=True)
        return None


def _relay_answered(ctx: ToolContext, relay: dict, delivery_id: str, earlier: str = "", *, live: bool = False) -> str:
    """Retire an open return whose answer is owed: these words, or with ``earlier`` the outbox standing of a first
    answer already registered under this id (or only in history: ``recorded``), these words unsent and that answer
    answering the Reply's own owner row (``discharge_reply_row``). ``unknown`` (forgotten there, history inconclusive
    or unreadable) sends nothing and keeps the relay open. Meta names the id and its state."""
    if earlier == "unknown":
        return publish_no_effect(ctx, ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE", text=(
            f"⚠️ RELAY_RETURN_UNKNOWN: whether relay {relay['relay_id']} already has its answer cannot be read now (the "
            f"outbox no longer holds {delivery_id} and history is inconclusive or unreadable). Nothing was sent and the relay stays "
            "open; retry later."), meta={"reason_code": "RELAY_RETURN_UNKNOWN", "delivery_id": delivery_id}))
    from ouroboros.loop_messages import discharge_reply_row
    from ouroboros.owner_relay import persist_held_state

    ctx._open_relays.pop(relay["relay_id"], None)
    if earlier or live and relay.get("work_reply") is True:
        discharge_reply_row(ctx, relay)
    persist_held_state(ctx)
    rid, said = relay["relay_id"], {"owed": "owed: the outbox retries it until sent",
                                    "exhausted": "not confirmed as sent; a copy is saved",
                                    "recorded": "in history; its transport receipt is no longer kept"}.get(earlier, earlier)
    text = (f"OK: relay {rid} already has its first answer (delivery {delivery_id}, {said}); "
            "these words were not sent and the relay is closed." if earlier else
            f"OK: answer to relay {rid} owed to {relay['source'].get('label') or 'its source room'} "
            f"(delivery {delivery_id}); the outbox retries it until sent.")
    return _publish_tool_result(ctx, ToolResult(status="ok", code="OK", text=text, meta={
        "delivery_id": delivery_id, "delivery_state": earlier or "owed", **({"answered_earlier": True} if earlier else {})}))


def open_work_reply_ids(tools: object) -> tuple[str, ...]:
    """In-memory open ``work_reply`` IDs of this owner-visible root when ``send_user_message`` is schema-permitted."""
    ctx = getattr(tools, "_ctx", None)
    relays = getattr(ctx, "_open_relays", None)
    if not isinstance(relays, dict) or not any(isinstance(r, dict) and r.get("work_reply") is True for r in relays.values()):
        return ()
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID, is_a2a_chat_id
    from ouroboros.task_results import resolve_ctx_lineage

    chat_id = getattr(ctx, "current_chat_id", None)
    if (chat_id is None or chat_id == "" or isinstance(chat_id, bool)
            or str(chat_id) == str(HIDDEN_CHAT_ID) or owner_contact_refusal(ctx, chat_id)
            or not resolve_ctx_lineage(ctx).get("is_root_task")
            or not hasattr(tools, "get_schema_by_name")
            or tools.get_schema_by_name("send_user_message") is None):
        return ()
    ids: list[str] = []
    for rid, relay in relays.items():
        if not (isinstance(rid, str) and rid and rid == rid.strip()
                and isinstance(relay, dict) and relay.get("relay_id") == rid and relay.get("work_reply") is True):
            continue
        source = relay.get("source") if isinstance(relay.get("source"), dict) else {}
        source_chat, address = source.get("chat_id"), source.get("address")
        if (type(source_chat) is int and source_chat > 0 and not is_a2a_chat_id(source_chat)
                and isinstance(address, str) and address.strip() and address == address.strip()):
            ids.append(rid)
    return tuple(ids)


def forced_work_reply_prompt_clause(tools: object) -> str:
    """Forced-prompt instruction for answering eligible open ``work_reply`` relays, or ``""`` when none apply."""
    work_replies = open_work_reply_ids(tools)
    if not work_replies:
        return ""
    return (
        " Open owner Reply relay(s) " + ", ".join(repr(rid) for rid in work_replies)
        + ': to answer any under its originating message in its source room, return the JSON object form '
        '(no tool call) with "relay_replies":{"<relay_id>":"<answer to that Reply>"} while keeping '
        "this task's own result in answer/answer_sha256."
    )


def extract_forced_work_replies(body: str) -> tuple[dict[str, str], list[dict]] | None:
    """Purely extract ``relay_replies`` from a forced JSON-text completion body without executing anything."""
    from ouroboros.loop_delivery import _parse_delivery_control_body

    parsed, duplicate_proto, embedded = _parse_delivery_control_body(body if isinstance(body, str) else "")
    if duplicate_proto or embedded or not isinstance(parsed, dict) or "relay_replies" not in parsed:
        return None
    pending: dict[str, str] = {}
    rejected: list[dict] = []
    raw_map = parsed.get("relay_replies")
    if "relay_replies" in getattr(parsed, "duplicate_keys", set()):
        rejected.append({"relay_id": "", "status": "error", "code": "DUPLICATE_RELAY_REPLIES_KEY"})
    elif raw_map is not None and not isinstance(raw_map, dict):
        rejected.append({"relay_id": "", "status": "error", "code": "INVALID_RELAY_REPLIES"})
    elif isinstance(raw_map, dict):
        dup_keys = set(getattr(raw_map, "duplicate_keys", set()))
        for rid in sorted(dup_keys):
            rejected.append({"relay_id": str(rid), "status": "error", "code": "DUPLICATE_RELAY_ID"})
        for rid, text in raw_map.items():
            if rid in dup_keys:
                continue
            if not isinstance(rid, str) or not rid.strip() or rid != rid.strip():
                rejected.append({"relay_id": rid if isinstance(rid, str) else "", "status": "error", "code": "INVALID_RELAY_ID"})
            elif not isinstance(text, str) or not text.strip():
                rejected.append({"relay_id": rid, "status": "error", "code": "EMPTY_RELAY_ANSWER"})
            else:
                pending[rid] = text
    return (pending, rejected) if (pending or rejected) else None


def commit_forced_work_replies(tools: object, llm_trace: dict) -> None:
    """Dispatch staged forced ``work_reply`` returns through ``tools.execute_result('send_user_message', ...)``."""
    from collections.abc import Mapping
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.owner_pause import OwnerPauseRefused
    from ouroboros.usage_accounting import UsageAccountingError

    ctx = getattr(tools, "_ctx", None)
    pending = getattr(ctx, "_forced_work_replies_pending", None) if ctx is not None else None
    if ctx is not None:
        ctx._forced_work_replies_pending = None
    if not pending:
        return
    relay_replies, rejected = pending
    outcomes: list[dict] = [dict(item) for item in (rejected or ()) if isinstance(item, dict)]
    for rid, answer in (relay_replies or {}).items():
        relays = getattr(ctx, "_open_relays", None)
        relay = relays.get(rid) if isinstance(relays, dict) else None
        if not (isinstance(relay, dict) and relay.get("relay_id") == rid and relay.get("work_reply") is True):
            outcomes.append({"relay_id": rid, "status": "blocked", "code": "ACCESS_BLOCKED", "reason_code": "RELAY_RETURN_UNRESOLVED"})
            continue
        if not hasattr(tools, "execute_result"):
            outcomes.append({"relay_id": rid, "status": "unavailable", "code": "CAPABILITY_UNAVAILABLE"})
            continue
        try:
            res = tools.execute_result("send_user_message", {
                "text": answer, "reply_to_relay": rid, "reason": "forced_final_work_reply",
            })
        except (OwnerPauseRefused, ModelWaitInterrupted, UsageAccountingError):
            raise
        except Exception as exc:
            log.warning("Forced work_reply dispatch failed for %s", rid, exc_info=True)
            outcomes.append({"relay_id": rid, "status": "unknown", "error": type(exc).__name__})
            continue
        meta = res.meta if isinstance(res.meta, Mapping) else {}
        entry: dict[str, object] = {"relay_id": rid, "status": res.status, "code": res.code}
        if meta.get("reason_code"):
            entry["reason_code"] = meta["reason_code"]
        if res.status == "ok":  # the id the send registered and its outbox standing (``_relay_answered``)
            entry.update({key: meta[key] for key in ("delivery_id", "delivery_state", "answered_earlier") if key in meta})
        outcomes.append(entry)
    if outcomes:
        llm_trace["forced_work_replies"] = outcomes


def _update_identity(ctx: ToolContext, content: str | None = None, expected_revision: str | None = None,
                     mode: str = "overwrite", old_str: str | None = None, new_str: str | None = None,
                     edits: list | None = None, version: str | None = None, reason: str | None = "") -> str:
    """Revise the identity manifest (who I am, who I want to become): overwrite, edit or revert (``memory_texts``)."""
    from ouroboros.memory_texts import Deferred, identity_source, write_text
    from ouroboros.tool_access import canonical_data_root
    from ouroboros.tool_access_reads import canonical_runtime_reader

    # One identity, every room (P1): who I am does not change with the room I am speaking in, so a project room or an
    # external conversation revises the same continuous file. The root follows _chat_history's same precedence, so a
    # forked execution drive still writes the identity the canonical root reads back; resolved after the arguments parse.
    def located():
        root = canonical_data_root(ctx)
        return identity_source(root, "Canonical identity reader:\n" + canonical_runtime_reader(
            ctx, root, "memory/identity.md"))

    return write_text(ctx, Deferred("identity", "identity", True, located), content=content, mode=mode,
                      expected_revision=expected_revision,
                      old_str=old_str, new_str=new_str, edits=edits, version=version, reason=reason,
                      source_type=str((getattr(ctx, "task_metadata", {}) or {}).get("delegation_role") or "task"))


def _world_notices(mode: str, content: str, publication) -> list[str]:
    """Facts an update_world receipt adds: the host's block (``world_profiler.publication_notices``), the map's size."""
    from ouroboros.context_budget import WORLD_SECTION_BUDGET_CHARS
    from ouroboros.world_profiler import publication_notices

    lines = publication_notices(mode, content, publication.old_content, publication.content)
    size = len(publication.content)
    if size > WORLD_SECTION_BUDGET_CHARS:
        lines.append(f"⚠️ WORLD_SIZE_NOTICE: the map is {size} chars, above the {WORLD_SECTION_BUDGET_CHARS}-char "
                     "context budget. It still loads whole; move detail to knowledge_write and keep the map compact.")
    return lines


def _update_world(ctx: ToolContext, content: str | None = None, expected_revision: str | None = None,
                  mode: str = "overwrite", old_str: str | None = None, new_str: str | None = None,
                  edits: list | None = None, version: str | None = None, reason: str | None = "") -> str:
    """Publish my map of my world; the host's measured block is kept or restored (``memory_texts``)."""
    from ouroboros.memory_texts import Deferred, world_source, write_text
    from ouroboros.tool_access import canonical_data_root

    # One map, every room and every drive (P1): like identity, the canonical root is the one the context reads back,
    # so a forked child drive or Light mode keeps what it learned instead of writing a copy that dies with the task;
    # the forked drive's copy (what a child's read_file opens) follows each publication.
    source = Deferred("world", "world map", True, lambda: world_source(
        canonical_data_root(ctx), str(getattr(ctx, "repo_dir", "") or ""), getattr(ctx, "drive_root", None)))
    return write_text(ctx, source, content=content, mode=mode, expected_revision=expected_revision, old_str=old_str,
                      new_str=new_str, edits=edits, version=version, reason=reason, notices=_world_notices,
                      source_type=str((getattr(ctx, "task_metadata", {}) or {}).get("delegation_role") or "task"))


def _toggle_evolution(ctx: ToolContext, enabled: bool, objective: str = "") -> str:
    """Toggle evolution mode on/off via supervisor event."""
    from ouroboros.peer_letters import separate_work_refusal

    if bool(enabled) and (refusal := separate_work_refusal(getattr(ctx, "task_metadata", None),
                                                           "an evolution campaign")):
        return publish_no_effect(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=refusal))
    if bool(enabled):
        # The hard block in the tool's own result, so the agent is not told "ON" while the supervisor refuses it.
        try:
            from ouroboros.launch_roots import packaged_body
            from supervisor.evolution_lifecycle import evolution_block_reason
            block, packaged = evolution_block_reason(), packaged_body()
        except Exception:
            block = ""
        if block and packaged:
            return publish_no_effect(ctx, ToolResult(status="blocked", code="PACKAGED_INSTALLATION", text=block))
        if block:
            return publish_no_effect(ctx, ToolResult(status="blocked", code="LIGHT_MODE_BLOCKED", text=block))
    from ouroboros.consciousness_authority import consciousness_origin_metadata

    ctx.pending_events.append({
        "type": "toggle_evolution",
        "enabled": bool(enabled),
        "objective": str(objective or "").strip(),
        "ts": utc_now_iso(),
        # A Full-level consciousness turn/tree names itself: the campaign and its
        # cycle tasks then stay inside the consciousness allowance (PLAN 5.14 п.7).
        **consciousness_origin_metadata({**(getattr(ctx, "task_metadata", None) or {}), "task_id": str(getattr(ctx, "task_id", "") or "")}, started_root=True),
    })
    state_str = "ON" if enabled else "OFF"
    return f"OK: evolution mode toggled {state_str}."


def _toggle_consciousness(ctx: ToolContext, action: str = "status") -> str:
    """Control background consciousness: start, stop, or status.

    Start and stop are supervisor acts (queued events, unchanged). Status is a
    READ answered to the caller alone -- never a line in the owner's chat: the
    facts the runtime state persists, named with their source, and the clock's
    in-memory facts listed as not read rather than guessed.
    """
    if action == "status":
        return _consciousness_status_facts(ctx)
    ctx.pending_events.append({
        "type": "toggle_consciousness",
        "action": action,
        "ts": utc_now_iso(),
    })
    return f"OK: consciousness '{action}' requested."


def _consciousness_status_facts(ctx: ToolContext) -> str:
    """The persisted consciousness fields of the CALLER's canonical data root.

    One strict read of ``state/state.json`` under the root the caller's other
    canonical reads use (``budget_drive_root``, else ``drive_root``), not the
    process-global ``supervisor.state`` path and not its loader, whose display
    projection may substitute the backup's values. The state file is
    replaced atomically, so one lock-free read sees one whole version and
    writes nothing. A missing, unreadable or corrupt file is that named gap
    with no field guessed; a field the file lacks is listed, never defaulted.
    The toggle is a #1307 control: a value this copy cannot prove (no completed
    initialization witness, or unconfirmed after a recovery) is unknown, and a
    kept Panic flag, which bars every wake, is named.
    ``observed_at`` is when this read happened, not when the file was written.
    """
    import json
    import math

    from ouroboros.config import get_bg_wakeup_max_sec, get_bg_wakeup_min_sec
    from ouroboros.consciousness import (
        INTERVAL_STATE_KEY,
        LAST_SKIP_STATE_KEY,
        LAST_WAKE_STATE_KEY,
        NEXT_WAKE_STATE_KEY,
        STOP_SOURCE_KEY,
        _iso,
        panic_blocks_wake,
    )
    from ouroboros.consciousness_clock import WAKE_TARGET_STATE_KEY
    from supervisor.state import control_value
    from supervisor.state_initialization import authority_reason

    metadata = ctx.task_metadata if isinstance(getattr(ctx, "task_metadata", None), dict) else {}
    path = Path(str(metadata.get("budget_drive_root") or getattr(ctx, "budget_drive_root", "")
                    or ctx.drive_root)) / "state" / "state.json"
    stored, gap = None, ""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        gap = "missing: no runtime state file at this path"
    except OSError as exc:
        gap = f"unreadable: {type(exc).__name__}"
    else:
        try:
            loaded = json.loads(raw.decode("utf-8"))
        except ValueError as exc:  # UnicodeDecodeError and JSONDecodeError alike
            gap = f"corrupt: {type(exc).__name__}"
        else:
            stored = loaded if isinstance(loaded, dict) else None
            gap = "" if stored is not None else "corrupt: the file is not a JSON object"
    facts = {"source": str(path), "observed_at": utc_now_iso()}
    fields = (("enabled", "bg_consciousness_enabled"), ("stopped_by", STOP_SOURCE_KEY),  # owner, panic or agent_tool
              ("stored_next_wake_at", NEXT_WAKE_STATE_KEY), ("last_wake_ended_at", LAST_WAKE_STATE_KEY),
              ("chosen_interval_sec", INTERVAL_STATE_KEY), ("last_skip", LAST_SKIP_STATE_KEY),
              ("named_wake_time", WAKE_TARGET_STATE_KEY))
    if stored is None:
        facts.update(read_gap=gap, not_read=[name for name, _key in fields])
    else:
        for name, key in fields:
            if key not in stored:
                facts.setdefault("not_recorded", []).append(name)
                continue
            value = facts[name] = stored[key]  # exactly as stored unless it is a readable time
            if key in (NEXT_WAKE_STATE_KEY, LAST_WAKE_STATE_KEY) and type(value) in (int, float) \
                    and math.isfinite(value) and value > 0:
                try:
                    facts[name] = _iso(value)
                except (OverflowError, OSError, ValueError):
                    pass
        authority = authority_reason(path.parent.parent, str(stored.get("initialization_id") or ""))
        for name, key in fields[:2]:  # the two controls: shown only as a copy that proves them
            unproven = authority or ("" if control_value(stored, key)[0] else "unconfirmed after a state recovery")
            if name in facts and unproven:
                facts[name] = {"status": "unknown", "reason": unproven}
    if panic_blocks_wake(path.parent.parent):
        facts["panic_flag_kept"] = "state/panic_stop.flag is unreceived or unreadable: no wake starts until it is received"
    facts["configured_bounds_sec"] = {"min": get_bg_wakeup_min_sec(), "max": get_bg_wakeup_max_sec(),
                                      "source": "owner settings, not the state file; max null: they gave no longest wait"}
    facts["notes"] = [
        "stored_next_wake_at is the last time the clock persisted and fires only while enabled; the running "
        "clock keeps it no sooner than MIN after boot; no event moves it, a sooner set_next_wakeup can shorten a sleep; "
        "a changed daily limit retries "
        "an allowance_exhausted last_skip MIN after that skip and after boot instead of at its reset.",
        "last_skip is the newest skipped wake with the allowance window it met (null is unknown). Not in this "
        "read (held in the supervisor's memory): other wake outcomes and errors, failure backoff, the current "
        "allowance window and a live wake task.",
        "named_wake_time is the time set_next_wakeup(at) stored, with when and the appointment standing then: it "
        "shortens a delay only while ahead, and the settlement of a wake-up appointed after it was stored removes it "
        "once that wake-up ends at or after it."]
    return json.dumps(facts, ensure_ascii=False, indent=2)


def _set_next_wakeup(ctx: ToolContext, seconds: int | None = None, at: str | None = None, keep_awake: bool | None = None) -> str:
    """Set the consciousness clock's two facts: ``seconds``, the interval from a wake-up's end to the next (never below
    the owner's ``OUROBOROS_BG_WAKEUP_MIN`` nor above their ``MAX`` when they gave one, persisted as
    ``consciousness_next_interval_sec``), and
    ``at``, a named time (``consciousness_clock``): at least one, stored in one state write or not at all.

    Any turn may call it (a wake-up picks its own rhythm; a Main turn may adjust it); with consciousness off both are
    stored, not refused. The alarm clock (``consciousness.py``) reads them when a wake-up ends; a choice that comes
    sooner than the sleep under way is handed to it at once, and it alone moves that one, nearer or not at all (owner
    23 Dec). The receipt names what the write set and what it asks of the pending wake-up, and a backup copy that
    failed beside a written primary, where the choice stands.
    """
    import time

    from ouroboros import consciousness_clock
    from ouroboros.config import get_bg_wakeup_max_sec, get_bg_wakeup_min_sec
    from supervisor.state import StateUnavailable

    def refused(text: str) -> str:
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=text))

    at = None if isinstance(at, str) and not at.strip() else at  # an empty optional string names no time
    if seconds is None and at is None:
        return refused("⚠️ TOOL_ARG_ERROR (set_next_wakeup): give seconds (the interval), at (a named time) or both; "
                       "nothing was stored.")
    requested = target = None
    now = time.time()
    if seconds is not None:
        try:
            requested = int(seconds)
            consciousness_clock.utc_text(now + requested + 2 * 86400)  # its end is a day of every zone's calendar
        except (TypeError, ValueError, OverflowError, OSError):
            return refused(f"⚠️ TOOL_ARG_ERROR (set_next_wakeup): invalid seconds={seconds!r}; nothing was stored.")
    if at is not None:
        target, why = consciousness_clock.named_time(at, now=now)
        if target is None:
            return refused(f"⚠️ TOOL_ARG_ERROR (set_next_wakeup): {why}. Nothing was stored.")
    low, high = get_bg_wakeup_min_sec(), get_bg_wakeup_max_sec()
    interval = None if requested is None else max(low, requested if high is None else min(high, requested))
    try:
        seen = consciousness_clock.store_choice(interval=interval, at=str(at or "").strip(), target=target, now=now,
                                                keep_awake=keep_awake)
    except StateUnavailable as exc:
        return _publish_tool_result(ctx, ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE", text=(
            f"⚠️ CAPABILITY_UNAVAILABLE: nothing was stored: runtime state is unavailable ({exc.reason}).")))
    if seen["sooner"]:
        _emit_control_event(ctx, {"type": "consciousness_wake_sooner", "at": seen["sooner"], "after": seen["after"],
                                  "ts": utc_now_iso()})
    clamp_note = ("" if interval == requested else f" (requested {requested} s; "
                  f"my human's {'shortest' if interval > requested else 'longest'} wait is {interval} s)")
    return consciousness_clock.choice_receipt(seen, interval=interval, clamp_note=clamp_note, at=str(at or "").strip(),
                                              target=target, low=low, high=high, now=now) + seen.get("unsaved", "")


def _switch_model(ctx: ToolContext, model: str = "", effort: str = "", primary: str = "",
                  owner_words: str = "", scope: str = "work", project_id: object = "", model_as_typed: bool = False,
                  route_options: object = None, route_scope: str = "work", route: str = "", why: str = "", match_model: str = "") -> str:
    """LLM-driven model/effort switch (Constitution P5: LLM-first).

    Stored in ToolContext, applied on the next LLM call in the loop. ``primary``
    returns to this turn's primary binding (the acting model's choice): its model, role,
    locality and account policy with the owner's live wait-card choice for that
    role; "wait" also keeps a refusal there on the primary's own wait instead of
    paid alternatives; after its content filter's stop nothing is there to wait for, so this run ends as
    interrupted, without them. Effort intent is untouched.

    Effort follows the owner's range (``_effort_switch``): a Main focus — a chat turn,
    an ordinary root — keeps the level it works at outside Cyber Pro and the reply says
    where deeper thinking goes; a child, an evolution task or a consciousness wake moves
    inside the range; a pinned or model-named focus keeps its level.
    """
    from ouroboros.config import EFFORT_SCALE
    from ouroboros.llm import LLMClient
    from ouroboros.tools.control_route_options import (
        commit_route_options, run_cited_switch_with_route_options, switch_model_route_options_args_error,
    )
    available = LLMClient().available_models()
    changes = []

    # Validated before anything is applied: an unknown effort refuses the WHOLE call,
    # so a same-call model switch is not half-applied behind a rejected tier.
    requested_effort = str(effort or "").strip().lower()
    if requested_effort and requested_effort not in EFFORT_SCALE:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(f"⚠️ Unknown effort: {effort}. Valid: {', '.join(EFFORT_SCALE)}")))
    from ouroboros.tools.control_models import (
        beyond_main_and_light, cited_switch_outcome, own_switch_outcome, refuse, tactical_switch_refusal)

    if ro_arg_err := switch_model_route_options_args_error(route_options, route_scope, route):
        return refuse(ctx, ro_arg_err)
    if scope not in {"work", "room", "new", "main"} or ((project_id or match_model) and scope != "room"):
        return refuse(ctx, "scope must be work, room, new or main; project_id and match_model belong to room only.")
    if (owner_words or scope != "work") and primary:
        return refuse(ctx, "primary acts on this work; omit owner_words, scope and project_id.")
    ro_kw = dict(route_options=route_options, route_scope=route_scope, route=route, why=why)
    requested_primary = str(primary or "").strip().lower()
    own = requested_primary == "set" and bool(str(model or "").strip())  # this work's primary by my own decision
    if owner_words or scope != "work" or own:
        return run_cited_switch_with_route_options(ctx, cited_switch=own_switch_outcome if own else cited_switch_outcome, refuse=refuse, model=model, owner_words=owner_words, scope=scope, project_id=project_id, effort=requested_effort, model_as_typed=model_as_typed, ro_kw=ro_kw, match_model=match_model)
    route_rec = getattr(ctx, "primary_route", None)
    if requested_primary and (requested_primary not in ("return", "wait") or model):
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=("⚠️ primary must be 'return' or 'wait' without model, or 'set' with one.")))
    if requested_primary and not (isinstance(route_rec, dict) and route_rec.get("model")):
        return _publish_tool_result(ctx, ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE", text=("⚠️ This turn has no recorded primary route to return to.")))

    from ouroboros import route_choice
    ro_note = ""
    if requested_primary:
        from ouroboros.owner_model import primary_action, primary_target
        t_model, t_local, t_role = primary_target(ctx)
        if refusal := tactical_switch_refusal(ctx, t_model, t_local, role=t_role):
            return refuse(ctx, refusal)
        if route_options is not None:
            ro_note, ro_err = commit_route_options(ctx, target_model=t_model, target_local=t_local, target_role=t_role, **ro_kw)
            if ro_err:
                return refuse(ctx, ro_err)
        changes.append(primary_action(ctx, requested_primary, target=(t_model, t_local, t_role)))
        ctx._switch_role = None  # a return names its own role (``active_role_override``)
    elif model:
        from ouroboros.model_slots import local_lane_label
        # Main's or Light's local route as `resolve_model` prints it (`X (local)`) names that role's own lane: an
        # empty Light on the local runtime shares Main's id, so only the label tells the two apart. A bare id is
        # read as before.
        printed = {local_lane_label(*rt): rt for rt in map(route_choice.following_route, ("light", "main")) if rt[1]}
        if model not in available and model not in printed:
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text="⚠️ " + beyond_main_and_light(model)))
        use_local = False
        if model in printed:
            model, use_local = printed[model]
        elif model == runtime_setting("OUROBOROS_MODEL") and runtime_setting("USE_LOCAL_MAIN", "").lower() in ("true", "1"):
            use_local = True
        elif model == runtime_setting("OUROBOROS_MODEL_LIGHT") and runtime_setting("USE_LOCAL_LIGHT", "").lower() in ("true", "1"):
            use_local = True
        else:
            from ouroboros.config import get_fallback_models
            if model in get_fallback_models() and runtime_setting("USE_LOCAL_FALLBACK", "").lower() in ("true", "1"):
                use_local = True
        if refusal := tactical_switch_refusal(ctx, model, use_local):
            return refuse(ctx, refusal)
        # Commit fallible route_options BEFORE mutating model/effort so a refused write never half-applies.
        if route_options is not None:
            ro_note, ro_err = commit_route_options(ctx, target_model=model, target_local=use_local, **ro_kw)
            if ro_err:
                return refuse(ctx, ro_err)
        ctx.active_model_override, ctx.active_use_local_override = model, use_local
        ctx.route_wait_on_primary, ctx.active_role_override = False, None  # an explicit route ends a declared wait
        ctx._lead_return_from = None  # it also cancels the requested return's held fallback fact
        ctx.route_choice = route_choice.explicit("switch_model")  # the mind's own route: Settings no longer move it
        # On a server engine its sends carry the role this switch was judged in (``tactical_switch_refusal``: the
        # primary's), never a held fallback's: the next rebind takes it (``loop_routes``); no return is requested.
        from ouroboros.provider_models import provider_for_model
        judged = str(route_rec.get("role") or "") if isinstance(route_rec, dict) else ""
        ctx._switch_role = judged if judged and provider_for_model(model, use_local=use_local) == "claudexor" else None
        changes.append(f"model={local_lane_label(model, use_local)}")
    elif route_options is not None:
        ro_note, ro_err = commit_route_options(ctx, **ro_kw)
        if ro_err:
            return refuse(ctx, ro_err)

    effort_note = ""
    if requested_effort:
        applied, effort_note = _effort_switch(ctx, requested_effort)
        if applied:
            ctx.active_effort_override = applied
            changes.append(f"effort={applied}")
    if not changes:
        if ro_note:
            return f"{effort_note}\n{ro_note}".strip() if effort_note else ro_note
        return effort_note or beyond_main_and_light()
    if (requested_primary or model) and ctx.active_model_override != getattr(ctx, "active_model", None):
        ctx._pending_handover_reason = "mind_switch"
    summary = f"OK: switching to {', '.join(changes)} on next round." + (f" {effort_note}" if effort_note else "")
    return f"{summary}\n{ro_note}" if ro_note else summary


def _effort_switch(ctx: ToolContext, requested: str) -> tuple[str, str]:
    """``(level to apply or "", one sentence)`` for ``switch_model(effort=…)`` under the
    owner's effort range (``settings_scales.choose_effort``). The decision never rewrites
    the dispatch record or a session leaf's effort fact: it is this focus's next round."""
    from ouroboros.route_spec import RouteSpec, model_named_effort
    from ouroboros.runtime_mode_policy import effort_range_binds
    from ouroboros.settings_scales import choose_effort, effort_range, resolve_effort

    metadata = getattr(ctx, "task_metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    child = str(metadata.get("delegation_role") or "").lower() == "subagent"
    task_type = str(getattr(ctx, "current_task_type", "") or metadata.get("type") or "").lower()
    strong_role = task_type == "evolution" or str(metadata.get("model_role") or "").lower() == "consciousness"
    binds = effort_range_binds(metadata)
    rng = effort_range()
    holding = str(getattr(ctx, "active_effort", "") or "")
    if child:
        snapshot = metadata.get("configured_subagent") if isinstance(metadata.get("configured_subagent"), dict) else {}
        route = snapshot.get("route") if isinstance(snapshot.get("route"), dict) else {}
        named = model_named_effort(RouteSpec(str(route.get("kind") or "api_model"), str(route.get("target_id") or "")))
        pin = str(snapshot.get("effort") or "")
        leaf = (" Your delegated run keeps the level it started at; this moves your own rounds."
                if str(metadata.get("effective_executor") or metadata.get("requested_executor") or "") == "harness" else "")
        level, source = choose_effort(requested, pin=pin, model_named=named, binds=binds, rng=rng)
        if source == "model_name":
            return "", f"effort={requested} not applied: your row's model name carries {level}, which holds in every mode.{leaf}"
        if source == "pin":
            return "", f"effort={requested} not applied: my human pinned your row at {level}; it holds outside Cyber Pro.{leaf}"
        moved = f" (requested {requested}, moved into my human's range {rng['min']}..{rng['max']})" if level != requested else ""
        return level, (moved + leaf).strip() if (moved or leaf) else ""
    from ouroboros.agent_dispatch import main_model_named_effort

    named = main_model_named_effort(metadata)
    if named:
        return "", f"effort={requested} not applied: the level in the model name ({named}) holds in every mode."
    if strong_role:
        level, source = choose_effort(requested, pin=str(metadata.get("reasoning_effort") or ""), binds=binds, rng=rng)
        if source == "pin":
            return "", f"effort={requested} not applied: my human pinned this task at {level}; it holds outside Cyber Pro."
        moved = f" (requested {requested}, moved into my human's range {rng['min']}..{rng['max']})" if level != requested else ""
        return level, moved.strip()
    if not binds:
        return requested, ""
    pinned = str(metadata.get("reasoning_effort") or "")
    holding = holding or pinned or resolve_effort("task")
    where = (f"the level my human pinned for this task ({holding})" if pinned
             else f"my human's recommended level ({holding})")
    return "", (f"effort={requested} not applied: Main works at {where}; deeper thinking is "
                "delegated — schedule_subagent(effort=…).")


def _spoke_live_to_my_human(ctx: ToolContext | None) -> bool:
    """A root with no place binding whose live text message of this run reached a conversation its human reads:
    the reply mark (``owner_delivery._retain_dialogue``), set only for a live ``send_message`` frame that lands there
    by the supervisor's rule (``lands_with_my_human``; zero included, reset per turn). A text stored in the hidden
    task record, whose reader is the caller, sets no mark. A place-bound root keeps its own case (a turn answering its
    place) and the base's behaviour otherwise."""
    from ouroboros.dialogue_provenance import presence_caller_binding
    from ouroboros.task_results import resolve_ctx_lineage

    return (getattr(ctx, "_owner_reply_revision", None) is not None and resolve_ctx_lineage(ctx)["is_root_task"]
            and presence_caller_binding(ctx) is None)


def _finish_task(ctx: ToolContext, action: str, answer: str | None = None,
                 answer_sha256: str | None = None, rationale: str = "",
                 acceptance_subject: object = None, pending_review: str | None = None,
                 silent: bool = False, swarm_comparison: str | None = None, summary: str = "",
                 fold_read: bool = False, about_work: str = "", told: list | None = None) -> str:
    """Stage an author act; a finish that owes no one words may choose silence: a self-started run (an
    own-clock or focused wake, a schedule-born root without a Presence binding), which may leave a gist
    for its human, a task that answers its place conversation or a program's note, a letter's own root, whose
    final is otherwise offered to the linked Ouroboros that wrote it, or a root with no place binding whose
    live text message of this run already reached a conversation its human reads, not the hidden task record
    (``_spoke_live_to_my_human``), and whose contract owes no answer; inherited binding authority alone names no
    speaker. ``acceptance_subject`` comes only from a transcript an older version wrote; it is not read."""
    request, error = completion_request(ctx, {
        "action": action, "answer": answer, "answer_sha256": answer_sha256, "rationale": rationale,
        "pending_review": pending_review, "silent": silent,
        "swarm_comparison": swarm_comparison, "summary": summary, "fold_read": fold_read, "about_work": about_work, "told": told,
    })
    if error:
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
                                                 text="ERROR: COMPLETION_ARGUMENT: " + error))
    # Staged as written; its diagrams are repaired once the answer is chosen and kept (``loop._first_display``).
    return _stage_checked_completion(ctx, request, source="finish_task", reply_later=False)


def completion_request(ctx: ToolContext | None, arguments: object) -> tuple[dict | None, str]:
    """The finish_task contract as one pure read: ``(request, "")`` ready to stage, or ``(None, error)``.

    It builds no ToolResult and writes no context, so a forced rail reads the same request from a
    native ``finish_task`` call or its serialized text and executes nothing (DEVELOPMENT "Forced
    resolution is pure"). The argument names are the handler's own signature."""
    from ouroboros.consciousness_authority import is_focus_wake, is_own_clock_wake
    from ouroboros.delivery_facts import settled
    from ouroboros.dialogue_provenance import presence_caller_binding
    from ouroboros.place_reply import carrier_now
    from ouroboros.task_results import resolve_ctx_lineage

    if not isinstance(arguments, dict) or "action" not in arguments or set(arguments) - _FINISH_TASK_ARGUMENTS:
        return None, "finish_task takes action and only its own arguments"
    metadata = getattr(ctx, "task_metadata", None) or {}
    occurrence = metadata.get("schedule_occurrence")
    self_started = (bool(getattr(ctx, "is_direct_chat", False)) and (is_own_clock_wake(metadata) or is_focus_wake(metadata))
                    or (isinstance(occurrence, dict)
                        and str(occurrence.get("schedule_id") or "").strip()
                        and str(occurrence.get("token") or "").strip()
                        and resolve_ctx_lineage(ctx)["is_root_task"]
                        and presence_caller_binding(ctx) is None))
    action, answer, selector = arguments.get("action"), arguments.get("answer"), arguments.get("answer_sha256")
    silent, summary = arguments.get("silent"), arguments.get("summary")
    # A native call's parsed arguments were never checked against the schema: read each at its schema type before
    # any truth test, so the string "false" is no silence and an object no sentence; null names nothing.
    if silent is not None and not isinstance(silent, bool):
        return None, "silent must be true or false"
    if summary is not None and not isinstance(summary, str):
        return None, "summary must be text"
    fold_read = arguments.get("fold_read")
    if fold_read is not None and not isinstance(fold_read, bool):
        return None, "fold_read must be true or false"
    summary = (summary or "").strip()
    if fold_read and not summary:
        return None, "fold_read folds what this run read into its summary: give the gist"
    if silent and action != "finish":
        return None, "silent requires action=finish"
    # A sentence for a human this run does not speak to is decorative: dropped and named, never a veto on the answer;
    # the fold it would stand for goes with it.
    ignored = ([*(["summary"] if summary else []), *(["fold_read"] if fold_read else [])]
               if summary and not (self_started or resolve_ctx_lineage(ctx)["is_root_task"]) else [])
    from ouroboros.peer_letters import is_letter_root
    from ouroboros.promotion_intent import ACT_REFUSED

    # A retained legacy binding resolves too; a letter's own root may keep its final from its sender (peer_letters).
    if silent and not (self_started or carrier_now(ctx, metadata) or getattr(ctx, "_admission_author", None)
                       or bool(getattr(ctx, "is_direct_chat", False)) and metadata.get(ACT_REFUSED)
                       or is_letter_root(metadata, str(getattr(ctx, "task_id", "") or ""))):
        if not _spoke_live_to_my_human(ctx):
            return None, ("silent needs a finish that owes no one words: a self-started run (a consciousness wake's "
                          "own turn, or a schedule-born root without a Presence binding), a task answering its own place "
                          "conversation, a program's note, a refused act or the root of a letter from a linked Ouroboros, or a root "
                          "without a place binding after its live text message of this run reached a conversation its "
                          "human reads (send_user_message, accepted live, not queued; the hidden task record does not "
                          "count)")
        from ouroboros.contracts.task_contract import answer_protocol_active, review_answer_required

        if review_answer_required(ctx) or answer_protocol_active(ctx):
            return None, ("answer_owed_to_contract: this task's contract requires its final answer (a review of the "
                          "answer or an answer protocol), so it finishes visibly: give the answer in finish_task")
    work = arguments.get("about_work")
    if work is not None and not isinstance(work, str):
        return None, "about_work must name one task by its id"
    work = (work or "").strip()
    if work and (action != "finish" or silent or not _handed_to(ctx, work)):
        return None, "about_work requires a visible finish and an exact task this owner turn started or told"
    if silent and answer is None and not selector:
        answer = ""  # silence needs no words; complete bytes given anyway stay an internal result
    return checked_completion_request(ctx, {
        "action": action, "answer": answer, "answer_sha256": selector,
        "rationale": arguments.get("rationale", ""),
        "pending_review": arguments.get("pending_review"), "wake_silent": bool(silent) or None,
        "wake_summary": (not ignored and summary) or None, "fold_read": True if fold_read and not ignored else None,
        "swarm_comparison": arguments.get("swarm_comparison"), "ignored": ignored or None,
        "about_work_task_id": work or None, "told": (action == "finish" and summary and not ignored and settled(ctx, arguments.get("told"))) or None,
    }, allow_empty=bool(silent), had_summary=bool(summary))


def staged_request_identity(ctx: ToolContext | None, tool: object, arguments: object) -> tuple:
    """What staging compares (``_stage_checked_completion``), read for one recorded completion call.

    A ``finish_task`` call is the normalized request it stages, so two spellings of one choice (an omitted or an
    empty unused field, a named default) are one identity, as they were to the staging that admitted both. Another
    command, or arguments this contract refuses, has no reader here: it is identical only to the same call."""
    request = completion_request(ctx, arguments)[0] if tool == "finish_task" else None
    return (tool, None, arguments) if request is None else (tool, request, None)


def stage_completion_request(ctx: ToolContext, request: dict, *, source: str = "finish_task",
                             allow_empty: bool = False, reply_later: bool = False) -> str:
    checked, error = checked_completion_request(ctx, request, allow_empty=allow_empty, reply_later=reply_later)
    if error:
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text="ERROR: COMPLETION_ARGUMENT: " + error))
    return _stage_checked_completion(ctx, checked, source=source, reply_later=reply_later)


def checked_completion_request(ctx: ToolContext | None, request: dict, *, allow_empty: bool = False,
                               reply_later: bool = False, had_summary: bool = False) -> tuple[dict | None, str]:
    """The pure half of staging: the normalized request (``None`` fields dropped, ``allow_empty`` set)
    or the argument error; nothing is written."""
    import copy
    from ouroboros.task_results import resolve_task_lineage

    action, answer, selector = request.get("action"), request.get("answer"), request.get("answer_sha256")
    # Strict tool schemas make a model fill the field it did not choose with "": an empty
    # selector beside an answer (or an empty answer beside a selector) names nothing.
    if isinstance(selector, str) and not selector.strip() and answer is not None:
        selector = None
        request = {**request, "answer_sha256": None}
    elif isinstance(answer, str) and not answer.strip() and isinstance(selector, str) and selector.strip():
        answer = None
        request = {**request, "answer": None}
    error = ""
    # Types before membership: an unhashable value in a set test raised TypeError out of a forced rail.
    if not isinstance(action, str) or action not in {"finish", "stop"}:
        error = "action must be finish or stop"
    elif request.get("rationale") is not None and not isinstance(request["rationale"], str):
        error = "rationale must be text"
    elif action == "stop" and not str(request.get("rationale") or "").strip():
        error = "stop requires a rationale naming unfinished work"
    elif not reply_later and ((answer is None) == (selector is None)):
        hint = (
            " (pass the complete final response in answer; summary is only a short card/gist, not the answer)"
            if answer is None and selector is None and (had_summary or request.get("wake_summary")) else ""
        )
        error = "select exactly one of answer and answer_sha256" + hint
    elif not reply_later and answer is not None and (not isinstance(answer, str) or (not allow_empty and not answer.strip())):
        error = "answer must be complete nonempty text"
    elif selector is not None and (not isinstance(selector, str) or not selector.strip()):
        error = "answer_sha256 must name an offered answer"
    elif request.get("pending_review") is not None and (not isinstance(request["pending_review"], str)
                                                        or request["pending_review"] not in {"wait", "finish"}):
        error = "pending_review must be wait or finish"
    elif request.get("swarm_comparison") is not None and not isinstance(request["swarm_comparison"], str):
        error = "swarm_comparison must be text"
    elif request.get("pending_review") is not None and not resolve_task_lineage(
        getattr(ctx, "task_id", ""), metadata=getattr(ctx, "task_metadata", {}),
        parent_task_id=getattr(ctx, "parent_task_id", None),
    )["is_root_task"]:
        error = "pending_review is available only on root tasks"
    elif request.get("pending_review") == "finish" and not str(request.get("rationale") or "").strip():
        # Finishing before the reviewers answer is a root's conscious, recorded exception (owner, 8 Nov 2026).
        error = "pending_review=finish requires a rationale: why you finish before the reviewers answer"
    if error:
        return None, error
    checked = {key: copy.deepcopy(value) for key, value in request.items() if value is not None}
    checked["allow_empty"] = allow_empty
    return checked, ""


def _stage_checked_completion(ctx: ToolContext, checked: dict, *, source: str, reply_later: bool) -> str:
    import json

    from ouroboros.loop_completion_schema import staged_selection

    staged = staged_selection(ctx, checked, source=source, reply_later=reply_later)
    previous = getattr(ctx, "_completion_request", None)
    if previous is not None and previous.get("observation") == staged["observation"] and previous != staged:
        ctx._completion_conflict = True
        return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
            text="ERROR: COMPLETION_CONFLICT: contradictory completion requests in one response; select again after seeing all results."))
    ctx._completion_request = staged
    # A stop waits for nothing: an accepted pending_review is named as its own key, never in ``ignored``,
    # whose emptiness keeps a root's summary and fold (``completion_request``).
    inert = ({"pending_review": f"{staged['pending_review']}: no effect on a stop, which waits for nothing"}
             if staged["action"] == "stop" and staged.get("pending_review") else {})
    return json.dumps({"status": "completion_requested", "completion_control": True, "action": staged["action"],
                       **({"ignored": staged["ignored"]} if staged.get("ignored") else {}), **inert}, ensure_ascii=False)


_FINISH_TASK_ARGUMENTS = frozenset(inspect.signature(_finish_task).parameters) - {"ctx"}
