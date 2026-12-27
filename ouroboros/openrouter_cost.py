"""Explicit OpenRouter generation-price evidence, outside the chat path.

One selected physical attempt owns its endpoint, credential fingerprint and
observed generation ID. A lookup is one bounded GET, never a generation or a
retry loop. Receipts live in the existing private call CAS before accounting
can apply them. A deterministic call address lets an interrupted explicit run
resume without another GET; neither ordinary sends nor maintenance fetch here.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.parse import unquote, urlsplit, urlunsplit

from ouroboros._usage_response import consumed_cost_value, provider_cost_value
from ouroboros.observability import call_manifest_path, persist_call, read_blob_ref, read_call_payload, write_blob
from ouroboros.openrouter_attribution import normalized_openrouter_api_base
from ouroboros.provider_models import clean_key
from ouroboros.utils import utc_now_iso

_IDENTITY = ("attempt_id", "provider", "generation_id", "endpoint", "credential_sha256")


def binding_for_target(target: dict) -> dict | None:
    """Secret-free identity of the actual route/key, never a mutable profile alias."""
    if target.get("provider") != "openrouter":
        return None
    key = str(target.get("api_key") or "")
    endpoint = normalized_openrouter_api_base(str(target.get("base_url") or ""))
    if not key or not endpoint:
        return None
    return {"endpoint": endpoint, "credential_sha256": hashlib.sha256(key.encode("utf-8")).hexdigest()}


def generation_binding(row: dict) -> dict | None:
    binding = row.get("provider_receipt_binding")
    if (row.get("provider") != "openrouter" or not isinstance(binding, dict)
            or binding.get("conflict") or not all(isinstance(binding.get(key), str) and binding[key]
                for key in ("generation_id", "endpoint", "credential_sha256"))):
        return None
    return {key: binding[key] for key in ("generation_id", "endpoint", "credential_sha256")}


def _compatible_legacy_base(legacy: str, exact: str) -> bool:
    historical = normalized_openrouter_api_base(legacy)
    return bool(not legacy.endswith("/") and historical and exact
                and historical.rstrip("/") == exact.rstrip("/"))


def legacy_lookup_recipient(row: dict, target: dict) -> str | None:
    """A configured, historically compatible GET recipient; never derived from CLI input."""
    binding = generation_binding(row)
    if not binding or binding["endpoint"].endswith("/"):
        return None
    current = binding_for_target(target)
    if not current or current["credential_sha256"] != binding["credential_sha256"]:
        return None
    # Reproduce the old writer's lossy projection over the configured spelling.
    parts = urlsplit(str(target.get("base_url") or ""))
    projected = urlunsplit((parts.scheme, parts.netloc.lower(), parts.path.rstrip("/"), "", ""))
    exact = current["endpoint"]
    if projected != binding["endpoint"] or not _compatible_legacy_base(projected, exact):
        return None
    recipient = exact + "generation"
    return None if clean_key("api_key", str(target["api_key"])) in unquote(recipient) else recipient


def is_bound_chat_post(binding: dict | None, response) -> bool:
    """A reply to the original SDK POST, not to a redirect or another recipient."""
    import httpx

    endpoint = (binding or {}).get("endpoint")
    if not endpoint or not isinstance(response, httpx.Response) or response.history:
        return False
    try:
        wire = response.request
    except RuntimeError:
        return False
    return wire.method == "POST" and wire.url == httpx.URL(endpoint + "chat/completions")


def http_error_generations(request, error, payload) -> tuple | None:
    """HTTP errors thrown before assembly see headers first, then the retained body. None leaves stream recovery alone."""
    import httpx

    response = getattr(error, "response", None)
    if request is None or request.provider != "openrouter" or not isinstance(response, httpx.Response) or not response.is_error:
        return None
    if not is_bound_chat_post(request.provider_receipt_binding, response):
        return ()
    headers = tuple(value for field in response.headers.get_list("x-generation-id")
                    if (value := field.strip(" \t")) and all("!" <= char <= "~" and char != "," for char in value))
    body_id = payload.get("id") if isinstance(payload, dict) else None
    alternate = getattr(error, "refusal_alternate_payload", None)
    # An alternate SDK view may contradict a bound ID, but cannot establish one by itself.
    return (*headers, body_id, alternate.get("id") if (headers or body_id) and isinstance(alternate, dict) else None)


def unbound_response_generations(error, payload) -> tuple:
    """Recover a stream's own uncommitted binding or the usual non-stream body ID."""
    receipt = (getattr(error, "stream_receipt", None) if error is not None else
               payload.get("_stream_receipt") if isinstance(payload, dict) else None)
    receipt = receipt if isinstance(receipt, dict) else {}
    if receipt.get("generation_bound"):
        return ()
    first = receipt.get("generation_id") or (payload.get("id") if isinstance(payload, dict) else None)
    return tuple(value for value in (first, receipt.get("conflicting_generation_id")) if value)


def generation_evidence(row: dict | None, *observed) -> dict:
    """One update for the first ID and first conflict; neither can be overwritten."""
    binding = (row or {}).get("provider_receipt_binding")
    if not row or row.get("provider") != "openrouter" or not binding or binding.get("conflict"):
        return {}
    updated = dict(binding)
    for generation_id in observed:
        if not isinstance(generation_id, str) or not generation_id or generation_id == updated.get("generation_id"):
            continue
        if updated.get("generation_id"):
            updated["conflict"] = {"observed_generation_id": generation_id}
            break
        updated["generation_id"] = generation_id
    return {"provider_receipt_binding": updated} if updated != binding else {}


def bind_generation(generation_id: str, *, reservation=None) -> None:
    """Bind the provider's observed identity to one explicit or ambient send."""
    from ouroboros import usage_accounting as usage

    capture = reservation or usage.last_physical_attempt_capture()
    root = reservation.drive_root if reservation is not None else usage.current_physical_attempt_drive_root()
    if not capture or capture.provider != "openrouter" or not root or not isinstance(generation_id, str) or not generation_id:
        return
    with usage._locked(root) as view:
        row = view.attempt(capture.attempt_id)
        if evidence := generation_evidence(row, generation_id):
            view.record_evidence(capture.attempt_id, evidence, expected_revision=row["revision"])


def apply_retained_receipt(root, attempt_id: str, receipt: dict, *, expected_revision=None) -> dict:
    """Prove provider bytes here, then submit a neutral exact-attempt price fact."""
    from ouroboros.usage_accounting import apply_provider_price_receipt

    if not validate_retained_receipt(root, attempt_id, receipt):
        return {"status": "ineligible", "reason": "invalid_retained_receipt"}
    fact = {key: receipt[key] for key in ("attempt_id", "provider", "cost_usd", "evidence_ref")}
    fact["binding"] = {key: receipt[key] for key in ("generation_id", "endpoint", "credential_sha256")}
    return apply_provider_price_receipt(root, attempt_id, fact, expected_revision=expected_revision)


def parse_generation_receipt(payload, generation_id: str, *, status_code: int = 200) -> dict:
    """GET outcomes are metadata, never chat error bodies or evidence of a free call."""
    if status_code != 200:
        return {"status": {0: "transport_error", 401: "unauthorized", 403: "forbidden", 404: "not_found",
                           429: "rate_limited"}.get(status_code, "http_error"), "status_code": status_code}
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        return {"status": "invalid_response", "status_code": status_code}
    if not generation_id or data.get("id") != generation_id:
        return {"status": "id_mismatch", "status_code": status_code}
    # total_cost is the account charge (scalar usage is a documented shape);
    # upstream_inference_cost never substitutes for it, and only a BYOK generation adds
    # it: the reply's own rule (consumed_cost_value), so a receipt cannot zero BYOK spend.
    raw = data.get("total_cost")
    if raw is None and isinstance(data.get("usage"), dict):
        raw = data["usage"].get("cost")
    consumed = consumed_cost_value({"cost": raw, "is_byok": data.get("is_byok"),
                                    "cost_details": {"upstream_inference_cost": data.get("upstream_inference_cost")}})
    cost = provider_cost_value(consumed)
    if cost is None:
        return {"status": "missing_price" if consumed is None else "invalid_price", "status_code": status_code}
    return {"status": "price", "status_code": status_code, "cost_usd": cost}


def _call_id(attempt_id: str, *, price: bool = True) -> str:
    return f"physical_{attempt_id}_openrouter_{'price' if price else 'lookup'}"


def retain_generation_receipt(root, row: dict, payload, *, status_code: int = 200,
                              retry_after: str | None = None, legacy_lookup: dict | None = None) -> dict:
    """Retain the exact response/binding before publishing its addressed receipt."""
    binding = generation_binding(row)
    if binding is None:
        return {"status": "binding_unavailable"}
    root = Path(root).resolve()
    identity = {"attempt_id": row["attempt_id"], "provider": "openrouter", **binding}
    if legacy_lookup is not None:
        identity["legacy_lookup"] = legacy_lookup
    outcome = parse_generation_receipt(payload, binding["generation_id"], status_code=status_code)
    evidence = {**identity, "status_code": status_code, "response": payload,
                "observed_at": utc_now_iso(), "retry_after": retry_after}
    evidence_ref = write_blob(root, evidence)
    receipt = {**identity, **outcome, "evidence_ref": evidence_ref}
    if retry_after is not None:
        receipt["retry_after"] = retry_after
    persist_call(root, task_id=str(row.get("task_id") or "llm"),
                 call_id=_call_id(row["attempt_id"], price=outcome["status"] == "price"),
                 call_type="openrouter_generation_price", payload=receipt, keep_raw=True)
    return receipt


def validate_retained_receipt(root, attempt_id: str, receipt: dict) -> bool:
    """Verify source bytes and derived money; the accounting owner checks the row binding. Evidence whose
    bytes cannot be located now raises ``EvidenceUnavailable``: such a receipt is neither valid nor invalid yet."""
    from ouroboros.evidence_packs import EvidenceUnavailable

    if (not isinstance(receipt, dict) or receipt.get("attempt_id") != attempt_id
            or receipt.get("provider") != "openrouter" or receipt.get("status") != "price"):
        return False
    try:
        evidence = read_blob_ref(Path(root).resolve(), receipt.get("evidence_ref"))
        if not isinstance(evidence, dict) or any(evidence.get(key) != receipt.get(key) for key in _IDENTITY):
            return False
        if "legacy_lookup" in evidence or "legacy_lookup" in receipt:
            lookup = receipt.get("legacy_lookup")
            if not isinstance(lookup, dict) or lookup != evidence.get("legacy_lookup"):
                return False
            recipient = lookup.get("recipient")
            if (not isinstance(recipient, str) or not recipient.endswith("/generation")
                    or lookup.get("confirmed_recipient") != recipient):
                return False
            exact = recipient.removesuffix("generation")
            legacy = receipt.get("endpoint")
            if (not isinstance(legacy, str) or normalized_openrouter_api_base(exact) != exact
                    or not _compatible_legacy_base(legacy, exact)):
                return False
        parsed = parse_generation_receipt(evidence.get("response"), receipt.get("generation_id"),
                                           status_code=evidence.get("status_code"))
        return (parsed.get("status") == "price" and provider_cost_value(receipt.get("cost_usd")) is not None
                and parsed["cost_usd"] == receipt["cost_usd"])
    except EvidenceUnavailable:
        raise
    except (OSError, ValueError, TypeError):
        return False


def read_retained_receipt(root, row: dict) -> dict | None:
    """Read only this attempt's deterministic price address; no history scan or key needed."""
    root = Path(root).resolve()
    task_id, call_id = str(row.get("task_id") or "llm"), _call_id(row["attempt_id"])
    # System probes have accounting scopes but no task/retained child drive.
    # An absent local receipt must not enter read_call_payload's task lookup.
    if (row.get("non_task_operation") is True and task_id.startswith("system:")
            and not call_manifest_path(root, task_id, call_id).exists()):
        return None
    try:
        _, receipt, _ = read_call_payload(root, task_id=task_id, call_id=call_id)
    except FileNotFoundError:
        return None
    if not validate_retained_receipt(root, row["attempt_id"], receipt):
        raise ValueError("retained_receipt_invalid")
    return receipt


def fetch_generation_receipt(root, row: dict, target: dict, *, confirmed_legacy_recipient: str | None = None) -> dict:
    """Explicit producer: exactly one GET with the original key and endpoint, no redirects."""
    binding = generation_binding(row)
    if binding is None:
        return {"status": "binding_unavailable"}
    legacy_lookup = None
    if not binding["endpoint"].endswith("/"):
        if row.get("cost_final") is True:
            return {"status": "already_final"}
        recipient = legacy_lookup_recipient(row, target)
        if not recipient or confirmed_legacy_recipient is None:
            return {"status": "legacy_endpoint_unverified",
                    **({"legacy_endpoint_candidate": recipient} if recipient else {})}
        if confirmed_legacy_recipient != recipient:
            return {"status": "legacy_endpoint_confirmation_mismatch", "legacy_endpoint_candidate": recipient}
        # The historical binding remains unchanged. The GET's actual address and
        # this invocation's confirmation are evidence, not a future permission.
        legacy_lookup = {"recipient": recipient, "confirmed_recipient": confirmed_legacy_recipient}
    else:
        if confirmed_legacy_recipient is not None:
            return {"status": "legacy_endpoint_not_applicable"}
        current = binding_for_target(target)
        if current is None:
            return {"status": "credential_unavailable"}
        if current != {key: binding[key] for key in ("endpoint", "credential_sha256")}:
            return {"status": "credential_mismatch"}
        recipient = binding["endpoint"] + "generation"
    import httpx
    from ouroboros.net_transport import verify_kwargs

    try:
        # The receipt may bind the original padded spelling. Only the wire value loses that padding.
        key = clean_key("api_key", target["api_key"])
        response = httpx.get(recipient, params={"id": binding["generation_id"]},
                             headers={"Authorization": f"Bearer {key}"},
                             timeout=httpx.Timeout(15.0, connect=5.0), follow_redirects=False, **verify_kwargs())
        try:
            try:
                payload = response.json()
            except ValueError:
                payload = {"unparsed_body": response.text}
            receipt = retain_generation_receipt(root, row, payload, status_code=response.status_code,
                                                 retry_after=response.headers.get("Retry-After"),
                                                 legacy_lookup=legacy_lookup)
        finally:
            try:
                response.close()
            except Exception:
                pass  # The retained response remains evidence even if socket cleanup fails.
        return receipt
    except httpx.RequestError as exc:
        # Exception messages may contain a URL/secret. Preserve only the class.
        return retain_generation_receipt(root, row, {"error_type": type(exc).__name__}, status_code=0,
                                         legacy_lookup=legacy_lookup)
