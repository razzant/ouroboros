"""Pure response-envelope projection for multi-model review rows."""

from __future__ import annotations

import json
from typing import Any

from ouroboros.helper_receipt import service_gap_fact
from ouroboros.review_records import TYPED_FAILURE_FACT_KEYS, reported_review_cost
from ouroboros.utils import truncate_review_artifact


def review_operation_fields(actor: dict) -> dict:
    usage = actor.get("usage") if isinstance(actor.get("usage"), dict) else {}
    state = actor.get("operation_state") or "settled"
    return {
        "outcome": dict(actor.get("outcome") or {}),
        "operation_id": actor.get("operation_id") or "",
        "operation_state": state,
        "late_result_pending": bool(actor.get("late_result_pending")),
        "recovery_binding": dict(actor.get("recovery_binding") or {}),
        "error_event_logged": actor.get("error_event_logged") is True,  # #1578 append receipt
        **({"error_event_unconfirmed": True} if actor.get("error_event_unconfirmed") is True else {}),
        "review_wave_id": str(actor.get("review_wave_id") or ""),
        "pending_invocation_id": str(usage.get("pending_invocation_id") or ""),
        "delegated_run_id": str(usage.get("delegated_run_id") or ""),
        # Beside that identity, the bare code of the seat's failed host preparation, so a seat still open without an
        # outcome says it wherever its ledger row is written; never the detail or the usage it rode in. A seat nothing
        # was sent for says none: a start the daemon refused leaves no gap of its own.
        **({} if state == "not_dispatched" else
           service_gap_fact(actor) or service_gap_fact(usage.get("review_source_delivery"))),
    }


def unvoted_usage(usage: Any) -> dict:
    """#3813: of a seat's usage only the masked words it kept without voting and its run's recorded stop
    (``triad_review.unvoted_facts``) ride on to its parsed row, whatever branch parses it, so its room still receives
    them."""
    from ouroboros.triad_review import unvoted_facts

    kept = unvoted_facts(usage)
    return {"usage": kept} if kept else {}


def parse_model_response(model: str, result: Any, headers_dict: Any) -> dict:
    usage = result.get("usage", {}) if isinstance(result, dict) else {}
    usage = usage if isinstance(usage, dict) else {}
    resolved_model = str(usage.get("resolved_model") or model)
    provider = str(usage.get("provider") or "").strip() or "unknown"
    slot_id = str(result.get("slot_id") or "") if isinstance(result, dict) else ""
    operation_fields = review_operation_fields(result if isinstance(result, dict) else {})
    cost = reported_review_cost(usage, headers_dict)
    if isinstance(result, str) or (isinstance(result, dict) and result.get("error")):
        return {
            "model": "" if operation_fields["operation_state"] == "not_dispatched" else str(usage.get("resolved_model", model) or ""),
            "request_model": model,
            "provider": provider, "verdict": "PENDING" if operation_fields["late_result_pending"]
            and operation_fields["operation_state"] != "custody_lost" else "ERROR",
            "text": result if isinstance(result, str) else str(result.get("error") or ""),
            "tokens_in": 0, "tokens_out": 0, "cost_estimate": cost,
            "slot_id": slot_id,
            **operation_fields,
            "prompt_ref": result.get("prompt_ref", {}) if isinstance(result, dict) else {},
            "response_ref": result.get("response_ref", {}) if isinstance(result, dict) else {},
            **unvoted_usage(usage),
            **{
                key: result.get(key)
                for key in TYPED_FAILURE_FACT_KEYS
                if isinstance(result, dict) and result.get(key) not in (None, "")
            },
        }
    try:
        choices = result.get("choices", [])
        if not choices:
            text = (
                "(no choices in response: "
                f"{truncate_review_artifact(json.dumps(result), limit=4000)})"
            )
            verdict = "ERROR"
        else:
            text = choices[0]["message"]["content"]
            verdict = "UNKNOWN"
            for line in (() if operation_fields["outcome"] else text.split("\n")[:3]):
                line_upper = line.upper()
                if "PASS" in line_upper:
                    verdict = "PASS"
                    break
                if "CONCERNS" in line_upper:
                    verdict = "CONCERNS"
                    break
                if "FAIL" in line_upper:
                    verdict = "FAIL"
                    break
    except (KeyError, IndexError, TypeError):
        text = (
            "(unexpected response format: "
            f"{truncate_review_artifact(json.dumps(result), limit=4000)})"
        )
        verdict = "ERROR"

    if isinstance(result.get("outcome"), dict) and result["outcome"]:
        outcome = result["outcome"]
        verdict = "PENDING" if outcome.get("status") == "pending" else outcome.get("verdict") or "UNKNOWN"

    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    cached_tokens = usage.get("cached_tokens", 0)
    cache_write_tokens = usage.get("cache_write_tokens", 0)
    prompt_cache_ttl = str(usage.get("prompt_cache_ttl") or "")

    return {
        "model": resolved_model, "request_model": model,
        "provider": provider, "verdict": verdict, "text": text,
        "tokens_in": prompt_tokens, "tokens_out": completion_tokens,
        "cached_tokens": cached_tokens, "cache_write_tokens": cache_write_tokens,
        "prompt_cache_ttl": prompt_cache_ttl,
        "cost_estimate": cost,
        "slot_id": slot_id,
        **operation_fields,
        "prompt_ref": result.get("prompt_ref", {}) if isinstance(result, dict) else {},
        "response_ref": result.get("response_ref", {}) if isinstance(result, dict) else {},
        **unvoted_usage(usage),
        # A retrieving seat's observed read coverage of its required-source
        # manifest rides with the answer (the coupling part's diagnostic).
        **({"native_read_coverage": usage["native_read_coverage"],
            "read_provenance": str(usage.get("read_provenance") or usage.get("host_file_read_attestation") or "")}
           if isinstance(usage.get("native_read_coverage"), dict) else {}),
    }
