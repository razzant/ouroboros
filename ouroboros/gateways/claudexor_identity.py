"""Validate the engine's same-spawn Cursor catalog evidence without resolving a model.

``attempts[].observed_model_catalog_match`` is absent/null or contains the
strings ``label``, ``id``, ``source: account_catalog`` and ``profile_id``.
``final_attempt_facts`` first binds the containing telemetry to a held run and
one unique final attempt. This additive match belongs to that attempt's first
native model observation; a later profile rotation cannot lend it authority.
No request, summary, alias table or post-run catalog lookup supplies a match.

``submitted_model_argument`` reads the model id the engine SENT, only where its receipt is
that: on Antigravity and Cursor the engine's ``processing.submittedNative`` is the final
``--model`` argument (their effort carrier, so a family's chosen member). Elsewhere the same
field is a processing mode (Claude ``fast``, Codex ``priority``/``default``) and never a model.
"""
from __future__ import annotations

from typing import Any


def validated_catalog_match(value: Any, attempt: Any) -> dict | None:
    """A catalog ID supplements the raw ``model`` in a normalized observed attempt.

    The engine alone proves uniqueness in its account catalog. Validate its
    explicit source and exact label/profile binding, retaining absence for old
    engines or malformed evidence. Reused when reading a persisted receipt.
    """
    if not isinstance(value, dict) or not isinstance(attempt, dict):
        return None
    if any(not isinstance(value.get(key), str) or not value[key].strip()
           for key in ("label", "id", "source", "profile_id")):
        return None
    if (value["source"] != "account_catalog" or attempt.get("harness_id") != "cursor"
            or value["label"] != attempt.get("model")
            or value["profile_id"] != attempt.get("profile_id")):
        return None
    return {key: value[key] for key in ("label", "id", "source", "profile_id")}


# Harnesses whose final ``--model`` argument the engine records as ``processing.submittedNative``.
MODEL_ARGUMENT_HARNESSES = frozenset({"agy", "cursor"})


def submitted_model_argument(attempt: Any) -> str:
    """The native model id this final attempt submitted, '' when its receipt does not establish one.

    Only an Antigravity/Cursor attempt's own ``processing.submittedNative`` qualifies, and only as a
    concrete id (a family selector, a context selector on that attempt's own harness, a blank or padded value is
    not a submitted member). The receipt stays untouched where it is read; nothing is inferred from a request.
    """
    harness = attempt.get("harness_id") if isinstance(attempt, dict) else None
    if not isinstance(harness, str) or harness not in MODEL_ARGUMENT_HARNESSES:
        return ""
    processing = attempt.get("processing")
    value = processing.get("submittedNative") if isinstance(processing, dict) else None
    from ouroboros.route_spec import is_engine_model_selector

    if not isinstance(value, str) or not value or value != value.strip() or is_engine_model_selector(harness, value):
        return ""
    return value
