"""The one bounded review calibration attempt when no exact-model witness exists."""
from __future__ import annotations

import logging
from typing import Any, Optional

from ouroboros.utils import estimate_tokens

log = logging.getLogger(__name__)

# Cold-start density probe (owner decisions R60/R61 for the packed deep
# self-review; the commit gate runs the same rung since 2026-09-05): when a
# review pack is refused or degraded under the COLD floor, ONE bounded send on
# the exact model sources a real witness for the store above.
# Room for a reasoning model to finish thinking AND answer: a cap that ends the
# call mid-reasoning comes back with no content and no usage — no witness.
DENSITY_PROBE_MAX_TOKENS = 256
DENSITY_PROBE_EFFORT = "low"
DENSITY_PROBE_SYSTEM_PROMPT = "Token-density calibration probe: reply with the single word OK."


def cold_start_density_probe(
    drive_root: Any,
    llm: Any,
    emit_progress: Any,
    model: str,
    sample: str,
    *,
    task_id: str,
    call_type: str,
    model_role: str = "", model_account_override: Optional[str] = None,
    processing_preference: str | None = None, processing_connection: tuple[str, str] | None = None,
    tokenizer: Optional[str] = None, use_local: Optional[bool] = None, evidence_root: Any = None,
) -> str:
    """The cold-start density rung for the commit triad packet.
    Returns a typed outcome:

    ``"warm"`` — a fresh witness for the resolved tokenizer governs: nothing is sent;
    ``"no_sample"`` — nothing to measure on; ``"failed"`` / ``"no_usage"`` — the cold cap stands;
    ``"unrecorded"`` — no governing witness (an unbound route gets no sample);
    ``"measured"`` — the recorded witness lets the caller recompute the cap and rebuild ONCE.

    The calibrated input cap uses a fresh comparable witness, else the cold floor
    ``COLD_START_TOKEN_DENSITY``. A packet can fit with a measured density below
    the floor even though it would otherwise be refused before any send. This rung breaks
    that loop with ONE bounded send on the seat's model and transport (``sample``:
    a slice of the real pack, a few output tokens) through the ordinary observed call,
    under ``physical_attempt_limit(1)`` so the transport ladder's own retries
    (a body-error reroute, an encrypted-reasoning strip) cannot turn the ONE
    send into several paid attempts. It never runs on a warm store and never
    retries. ``BudgetExceeded`` propagates:
    the paid ledger's refusal is budget vocabulary the caller discloses in its
    own terms (the deep review lets it reach the agent's budget rail; the
    commit gate records a typed disclosure and keeps its existing refusal)."""
    from ouroboros import capability_evidence as evidence
    from ouroboros.llm_observability import chat_observed
    from ouroboros.reviewer_window import reviewer_tokenizer
    from ouroboros.usage_accounting import BudgetExceeded, last_physical_attempt_capture, physical_attempt_limit

    if tokenizer is None:
        tokenizer, use_local = reviewer_tokenizer(model, use_local=use_local, model_role=model_role,
                                                 credential_profile_id=model_account_override)
    root = drive_root if evidence_root is None else evidence_root
    _density, density_source = evidence.resolve_review_token_density(root, model, tokenizer=tokenizer)
    if density_source == "measured":
        return "warm"
    if not sample:
        return "no_sample"
    if not tokenizer:
        return "unrecorded"
    emit_progress(
        f"No fresh token-density witness for {model}: one bounded probe "
        f"(~{estimate_tokens(sample):,} estimated tokens) calibrates the input cap..."
    )
    previous = last_physical_attempt_capture()
    try:
        with physical_attempt_limit(1):
            _response, usage = chat_observed(
                llm,
                drive_root=drive_root,
                task_id=task_id,
                call_type=call_type,
                messages=[
                    {"role": "system", "content": DENSITY_PROBE_SYSTEM_PROMPT},
                    {"role": "user", "content": sample},
                ],
                model=model,
                model_role=model_role, model_account_override=model_account_override,
                processing_preference=processing_preference, processing_connection=processing_connection,
                use_local=bool(use_local),
                tools=None,
                reasoning_effort=DENSITY_PROBE_EFFORT,
                max_tokens=DENSITY_PROBE_MAX_TOKENS,
                temperature=None,
                no_proxy=True,
            )
    except BudgetExceeded:
        raise
    except Exception as exc:
        from ouroboros.llm_claudexor import propagate_model_error
        propagate_model_error(exc)
        log.warning("Token-density probe failed (%s): %s", call_type, exc, exc_info=True)
        emit_progress(f"Density probe failed ({type(exc).__name__}); the cold input cap stands.")
        return "failed"
    real = int((usage or {}).get("prompt_tokens") or 0)
    if real <= 0:
        emit_progress("Density probe returned no usage (prompt_tokens=0); the cold input cap stands.")
        return "no_usage"
    # Settlement files the physical request's own witness. Neither a switched model nor an old capture
    # can calibrate the pack this probe was requested for, even with a plausible usage count.
    capture = last_physical_attempt_capture()
    if (capture is previous or getattr(capture, "state", None) != "settled"
            or getattr(capture, "density_scope", None) != tokenizer):
        emit_progress("The probe did not measure the requested tokenizer route; the original input cap stands.")
        return "unrecorded"
    density, density_source = evidence.resolve_review_token_density(root, model, tokenizer=tokenizer)
    emit_progress(f"Token density for {model}: {density:.2f} ({density_source}).")
    # A witness the store refused (too few chars, an insane ratio) leaves the
    # cold cap standing — disclosed above by the unchanged source.
    return "measured" if density_source == "measured" else "unrecorded"
