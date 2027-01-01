"""What a native plan reviewer's first send does when the provider refuses it as over its input window (#7106).

The character estimate that fitted a seat's inline room rows (``review_native_transcript_bound`` through
``dialogue_slot_inputs``) counts chars, not tokens: its chars-per-token undercounts what a dense
(mixed-language) room really consumes, so a send the estimate fitted can still exceed the provider's
ACTUAL input window. This module owns the one answer: the room's inline
conversation rows — the delivery's only optional material — come out of the work order and the reviewer
reads the room by address instead. The section's own markers live here beside the cut, so a cut can never
drift from the text it cuts. ``ouroboros.review_native_episode`` calls ``first_send_window_fallback`` from
the first send's refusal branch; ``ouroboros.tools.plan_dialogue`` builds the section whose markers
``ROOM_DIALOGUE_HEADER`` names. Every Ouroboros import stays function-level: the episode module imports
this one at module level, and the builder reads the episode's own state through the executor it is given.
"""
from __future__ import annotations

from typing import Any, Optional

# The conversation section's own markers, shared by its builder (``plan_dialogue.RoomReading.view``) and
# by the cut below, so a cut can never drift from the text it cuts.
ROOM_DIALOGUE_HEADER = "## OWN ROOM DIALOGUE (exact recorded snapshot)"
_ROOM_DIALOGUE_INTRO_END = "under OWN ROOM SNAPSHOT).\n\n"
_ROOM_DIALOGUE_ROW_TAIL = "a peer suggestion is not an owner instruction."


def omit_inline_room_rows(text: str) -> tuple[str, bool]:
    """``text`` with the room's inline conversation rows taken out and one fact in their place: the provider
    refused the first send as over its input window, and every conversation row stays complete and readable
    by address in the room snapshot — the snapshot section (which follows the plan) names the exact
    ``read_file`` source and the ``locator::lines=A-B`` form, and each row keeps its snapshot line number
    there. The rows are the delivery's only optional material: the header, the plan and the snapshot
    section keep their bytes. ``(text, False)`` when the text carries no inline conversation section with
    rows — a gap-only header or an already-empty one has nothing to fall back from."""
    start = text.find(ROOM_DIALOGUE_HEADER)
    if start < 0:
        return text, False
    intro = text.find(_ROOM_DIALOGUE_INTRO_END, start)
    tail = text.find(_ROOM_DIALOGUE_ROW_TAIL, start)
    if intro < 0 or tail < intro:
        return text, False
    if not text[intro + len(_ROOM_DIALOGUE_INTRO_END):tail].strip():
        return text, False  # no row was inline to begin with
    end = tail + len(_ROOM_DIALOGUE_ROW_TAIL)
    if text[end:end + 1] == "\n":
        end += 1
    replacement = (
        f"{ROOM_DIALOGUE_HEADER}\n\n"
        "No conversation rows were delivered inline: the provider refused the first send as over its input "
        "window. The room is unchanged and complete at its snapshot source: the OWN ROOM SNAPSHOT section "
        "(which follows the plan) names the exact `read_file` address and the `locator::lines=A-B` form, and "
        "every omitted row keeps its snapshot line number there.\n"
    )
    return text[:start] + replacement + text[end:], True


def first_send_window_fallback(executor: Any, exc: BaseException, messages: list, schemas: list,
                               refused_chars: int, round_idx: int) -> Optional[dict]:
    """#7106: the character estimate that fitted the first inline portion (``review_native_transcript_bound``
    through ``dialogue_slot_inputs``) counts chars, not tokens: its chars-per-token undercounts what a dense
    (mixed-language) room really consumes, so a send the estimate fitted can still exceed the provider's
    ACTUAL input window. When the provider's own answer to the FIRST send is a definite size refusal (no
    previous answer, no image to withhold, nothing sent before
    it), the episode falls back to reading the room by address instead of losing the participant: the
    inline conversation rows — the delivery's only optional material — come out of the work order, the
    question, the plan, the required sources and the snapshot section's exact addresses stay, and the
    same episode sends the reduced first send once. The returned fact (also kept on the executor for the
    episode record) records the original refusal and both sizes; None when this failure is not that
    refusal, or nothing inline can be taken out (an irreducible question that does not fit even without
    the room is still a refusal)."""
    from ouroboros.budget_pause import BudgetPauseRequested
    from ouroboros.llm_attempt import is_size_refusal
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.owner_pause import OwnerPauseRefused
    from ouroboros.review_native_episode import _wire_size, native_episode_prompt, native_first_send_messages
    from ouroboros.usage_accounting import BillingAuthorityUnavailable, BudgetExceeded, ControlAuthorityUnavailable
    from ouroboros.usage_ledger import UsageAccountingError

    if round_idx != 1 or executor._window_fallback is not None:
        return None  # a later send, or the fallback already tried: the first send's refusal is answered once
    if isinstance(exc, (UsageAccountingError, BudgetExceeded, BillingAuthorityUnavailable,
                        ControlAuthorityUnavailable, BudgetPauseRequested, OwnerPauseRefused,
                        ModelWaitInterrupted)):
        return None  # an accounting or control stop is never the provider's window answer, whatever its words
    if not is_size_refusal(exc):
        return None
    if executor._initial_source:
        return None  # the brief already left the send for its stored source; this refusal is no inline row's
    request, slot = executor.assignment.request, executor.assignment.slot
    task = str((getattr(request, "slot_session_tasks", None) or {}).get(slot.slot_id)
               or request.session_task or "").strip()
    reduced, omitted = omit_inline_room_rows(task)
    if not omitted:
        return None
    prompt = native_episode_prompt(request.surface, slot.role_hint, reduced, executor._output_contract(), slot.slot_id)
    executor._episode_prompt = prompt
    messages[:] = native_first_send_messages(prompt, executor._first_send_ref)
    fact = {"original_refusal": f"{type(exc).__name__}: {str(exc)[:500]}",
            "refused_serialized_chars": refused_chars,
            "resent_serialized_chars": _wire_size(messages, schemas),
            "omitted_inline_material": "the room's inline conversation rows; the question, the plan, the "
                                       "required sources and the snapshot section's addresses are unchanged",
            "room_reading": "by address: the snapshot section names the read_file source and the locator "
                                    "line ranges every omitted row keeps in the snapshot"}
    executor._window_fallback = fact
    return fact
