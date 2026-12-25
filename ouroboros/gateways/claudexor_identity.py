"""Read the engine's final-attempt identity and validate its same-spawn catalog evidence.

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

import pathlib
from typing import Any, Dict

from ouroboros.effort_evidence import validated_effort_resolution, validated_prompt_cache_ttl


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


def final_attempt_facts(detail: Dict[str, Any], run_id: str) -> Dict[str, Any]:
    """Read one final attempt's raw model/harness/profile and effort/cache facts.
    Summary/authRoute may borrow earlier attempts; request echoes never fill gaps.
    Catalog proof only supplements this run-bound row's observed identity.
    """
    summary = detail.get("summary") if isinstance(detail, dict) else None
    if not isinstance(summary, dict) or not isinstance(run_id, str) or not run_id.strip():
        return {}
    run_dir = summary.get("runDir")
    if not isinstance(run_dir, str) or not run_dir.strip():
        return {}
    import yaml  # type: ignore

    from ouroboros.delegate_custody_usage import held_run_names

    try:
        record = yaml.safe_load(
            (pathlib.Path(run_dir) / "final" / "telemetry.yaml").read_text(encoding="utf-8"))
    except (OSError, ValueError, RuntimeError, yaml.YAMLError):
        return {}
    if not isinstance(record, dict) or str(record.get("run_id") or "") not in held_run_names(detail, run_id):
        return {}
    final_id, attempts = record.get("final_attempt_id"), record.get("attempts")
    if not isinstance(final_id, str) or not final_id.strip() or not isinstance(attempts, list):
        return {}
    matching = [row for row in attempts if isinstance(row, dict) and row.get("attempt_id") == final_id]
    if len(matching) != 1:
        return {}
    row = matching[0]
    facts = {
        target: row.get(source) if isinstance(row.get(source), str) else ""
        for target, source in (
            ("attempt_id", "attempt_id"), ("harness_id", "harness_id"),
            ("model", "observed_model"), ("profile_id", "profile_id"),
        )
    }
    if submitted := submitted_model_argument(row):  # agy/cursor's sent ``--model``; a tier elsewhere is no model
        facts["submitted_model"] = submitted
    if isinstance(row.get("requested_model"), str) and row["requested_model"]:
        facts["requested_model"] = row["requested_model"]  # this attempt's own request (a fallback names its own)
    if "effort_resolution" in row:
        facts["effort_resolution"] = validated_effort_resolution(row["effort_resolution"])
    if "prompt_cache_ttl" in row:
        facts["prompt_cache_ttl"] = validated_prompt_cache_ttl(row["prompt_cache_ttl"])
    if "observed_model_catalog_match" in row:
        facts["observed_model_catalog_match"] = validated_catalog_match(row["observed_model_catalog_match"], facts)
    return facts
