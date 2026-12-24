"""The brief ONE seat is sent for a frozen subject, prepared by the gate itself: ``review._prepare_unified_review`` with
that seat alone in the pool. What the wave reads from its context (the owner's words, the earlier rounds, the tests
exhibit, the task's folders) is set on ``ctx``; without one, a plain context over ``drive_root`` stands in."""

from __future__ import annotations

import pathlib
from typing import Any
from unittest import mock


def seat_brief(frozen: Any, seat: dict, *, ctx: Any = None, drive_root: Any = None, task_id: str = "", goal: str = "",
               scope: str = "", commit_message: str = "", review_history: Any = (), coupling_history: Any = (),
               preflight_execution: Any = None, parts: tuple = ()) -> dict:
    """``{"system", "parts", "sha", "manifest", "stable_prefix_len", "prompt"}``: ``system`` is the whole text the seat
    is sent (a packet seat's system turn, a retrieving seat's session task), ``manifest`` what a retrieving brief says it
    delivered. ``ValueError`` carries the gate's own refusal."""
    from ouroboros import reviewer_slot_config
    from ouroboros.review_records import ReviewRouteKind
    from ouroboros.tools import review, review_admission
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_multi_model import TRIAD_USER_TURN, triad_api_messages

    root = pathlib.Path(frozen.spec.root)
    if ctx is None:
        drive = pathlib.Path(drive_root) if drive_root else root.parent / (root.name + "-drive")
        (drive / "logs").mkdir(parents=True, exist_ok=True)
        ctx = ToolContext(repo_dir=root, drive_root=drive, task_id=task_id)
    ctx._review_iteration_count, ctx._review_advisory = 0, []
    ctx._review_history, ctx._coupling_review_history_rounds = review_history or [], list(coupling_history)
    ctx._preflight_execution = preflight_execution
    row = {"models": seat["model"], "routes": ReviewRouteKind(seat.get("route") or "api_chat"), "efforts": "",
           "session_targets": seat["model"], "session_profiles": seat.get("session_profile") or "",
           "subagent_ids": seat.get("subagent_id") or "", "use_local": None, "slot_ids": seat["slot_id"],
           "retrieves": bool(seat["retrieves"]), **({"parts": parts} if parts else {})}
    built, retrieving = {}, review_admission.retrieving_brief_for_seat

    def recorded(**inputs):
        built["system"], built["manifest"] = made = retrieving(**inputs)
        return made

    with mock.patch.object(reviewer_slot_config, "commit_triad_delivery", lambda: {key: [value] for key, value in row.items()}), \
            mock.patch.object(review_admission, "retrieving_brief_for_seat", recorded), \
            mock.patch.object(review, "_preflight_check", lambda *_a: None):
        prepared, early, exited = review._prepare_unified_review(ctx, commit_message, goal=goal, scope=scope, subject=frozen)
    if exited:
        raise ValueError(early or ctx._last_review_block_reason)
    answer = {"parts": list(prepared["row_plan"]["parts"][0]), "prompt": prepared["prompt"],
              "stable_prefix_len": prepared["stable_prefix_len"]}
    if built:
        assert prepared["row_plan"]["session_tasks"] == [built["system"]]
        return {**answer, **built, "sha": built["manifest"]["sha"]}
    [system, _user], _bible = triad_api_messages(prepared["prompt"], prepared["stable_prefix_len"], TRIAD_USER_TURN,
                                                 layer=prepared["layer"])
    return {**answer, "system": "".join(block["text"] for block in system["content"]), "manifest": {}, "sha": {}}
