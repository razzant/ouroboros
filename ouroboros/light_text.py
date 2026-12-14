"""Short text for the UI from the configured Light model, charged to the work it describes."""

from __future__ import annotations

import logging
import pathlib
from contextlib import nullcontext
from dataclasses import replace
from typing import Any

log = logging.getLogger(__name__)


def visible_light_text(msg: Any, usage: Any) -> str:
    """The text a model reply visibly carries, or "" when the reply is no usable answer.

    Reads the provider's own terminal facts (``reply_usability``: a refusal, filter or failed reply; a cut at the
    output limit) and only the reply's visible words: the round's one visible-text rule (``loop_messages``: no
    thinking, reasoning or Gemini ``thought`` part, whose marker may sit on an untyped part), and on a Responses reply
    that marks its phases only the ``final_answer`` text, never commentary."""
    from ouroboros._usage_response import (
        CONTENT_REFUSAL_FINISH_REASONS, OUTPUT_LIMIT_FINISH_REASONS, response_finish_reason, usage_reply_unfinished,
        usage_reply_usability,
    )
    from ouroboros.loop_messages import _visible_round_text
    from ouroboros.openai_responses_custody import final_answer_text

    if (not isinstance(msg, dict) or msg.get("refusal")
            or usage_reply_usability(usage, msg) != "usable" or usage_reply_unfinished(usage)):
        return ""
    if str(response_finish_reason(usage, msg)[1] or "").strip().lower() in OUTPUT_LIMIT_FINISH_REASONS | CONTENT_REFUSAL_FINISH_REASONS:
        return ""
    final = final_answer_text(msg)
    content = msg.get("content") if final is None else final
    if isinstance(content, list):
        content = [block for block in content if isinstance(block, dict) and not block.get("thought")]
    return _visible_round_text(content)


def light_usage_scope(drive_root: Any, task_id: str, category: str, *, task: dict | None = None):
    """Bind a short Light request to its task tree even from a daemon/gateway thread."""
    from ouroboros.config import runtime_setting
    from ouroboros.usage_accounting import UsageScope, current_usage_scope

    active = current_usage_scope()
    if active is not None:
        return replace(active, category=category, source=category)

    persisted = task or {}
    try:
        if task is None and drive_root is not None and task_id:
            from ouroboros.task_results import load_task_result

            persisted = load_task_result(drive_root, task_id) or {}
    except Exception:
        log.debug("Light request task scope lookup failed", exc_info=True)
    metadata = persisted.get("metadata") if isinstance(persisted.get("metadata"), dict) else {}
    scoped_task_id = str(persisted.get("task_id") or metadata.get("task_id") or task_id or category)
    root_task_id = str(persisted.get("root_task_id") or metadata.get("root_task_id") or scoped_task_id)
    parent_task_id = str(persisted.get("parent_task_id") or metadata.get("parent_task_id") or "")
    budget_root = persisted.get("budget_drive_root") or metadata.get("budget_drive_root") or drive_root
    try:
        root_limit = float(runtime_setting("OUROBOROS_PER_TASK_COST_USD", "0") or 0)
    except (TypeError, ValueError):
        root_limit = 0.0
    # No copy of the total budget: the reservation resolves the live limit (``usage_accounting._global_limit``).
    return UsageScope(
        drive_root=budget_root,
        task_id=scoped_task_id,
        root_task_id=root_task_id,
        parent_task_id=parent_task_id,
        category=category,
        source=category,
        root_limit_usd=root_limit if root_limit > 0 else None,
    )


def short_light_text(prompt: str, *, selected: tuple, deadline_ts: float, remaining: float,
                     single_attempt: bool, drive_root: Any, task_id: str, category: str,
                     llm_client=None, task: dict | None = None, poll_control=None) -> str:
    """Keep the caller's single route reading, time budget, attempt limit and attribution across the send."""
    from ouroboros import model_concurrency
    from ouroboros.llm import LLMClient
    from ouroboros.llm_observability import chat_observed
    from ouroboros.llm_openai_compatible import SERVICE_EFFORT
    from ouroboros.llm_routing import expect_connection
    from ouroboros.usage_accounting import physical_attempt_limit, usage_scope

    model, use_local, account, expected = selected
    client = llm_client or LLMClient()
    options = dict(
        messages=[{"role": "user", "content": prompt}], tools=None,
        model=model, use_local=use_local, model_role="light", model_account_override=account,
        reasoning_effort=SERVICE_EFFORT, max_tokens=256,
        timeout=max(0.0, remaining), caller_deadline_ts=deadline_ts,
    )
    if poll_control is not None:
        options["model_poll_control"] = poll_control
    if single_attempt:
        options["wait_for_resources"] = False
    limit = physical_attempt_limit(1) if single_attempt else nullcontext()
    guard = expect_connection(model, expected) if expected is not None else nullcontext()
    with (
        model_concurrency.model_call_scope(model, use_local, deadline_ts=deadline_ts),
        usage_scope(light_usage_scope(drive_root, task_id, category, task=task)),
        limit, guard,
    ):
        if drive_root is None:
            msg, usage = client.chat(**options)
        else:
            msg, usage = chat_observed(client, drive_root=drive_root, task_id=task_id or category,
                                       call_type=category, **options)
    return visible_light_text(msg, usage)


def refresh_root_cost(drive_root: Any, task_id: str) -> None:
    """Refresh a terminal root projection after a late Light attempt settles."""
    try:
        from types import SimpleNamespace

        from ouroboros.agent_task_pipeline import _set_root_post_task_checkpoint
        from ouroboros.task_results import load_task_result

        current = load_task_result(drive_root, task_id) or {}
        refreshed = {**current, "id": task_id, "budget_drive_root": str(drive_root)}
        _set_root_post_task_checkpoint(
            SimpleNamespace(drive_root=pathlib.Path(drive_root)), refreshed, "refresh",
        )
    except Exception:
        log.debug("Light cost refresh failed for %s", task_id, exc_info=True)
