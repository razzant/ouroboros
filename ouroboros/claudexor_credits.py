"""Read the engine's paid-continuation consent for this installation (Claudexor #842).

Shared by owner controls and dispatch: derive the client, validate one engine snapshot and
project current consent revisions. Claudexor stores consent and decides admission; this
module has no store, retry or budget policy.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any
from urllib.parse import urlencode

from ouroboros import install_identity

CREDITS_PATH = "/v2/account-credits"
_CLIENT_DOMAIN = b"ouroboros:claudexor-account-credits-client:v1\x00"
_CLIENT_SLUG = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_MODES = ("native_credits", "provider_managed")
_FIELDS = ("harnessId", "profileId", "mode", "payerId", "payerLabel", "enabled", "revision", "eligible", "reason")
# An old binding exposed only so the owner can revoke it; never send it as approval.
_UNSENT_REASONS = ("payer_changed", "payer_unconfirmed")


def credit_client() -> str:
    """An installation-derived `ouroboros-<32 lowercase hex>`; empty until its ID is recorded."""
    install_id = install_identity.recorded_id(install_identity.canonical_root())
    if not install_id:
        return ""
    return "ouroboros-" + hashlib.sha256(_CLIENT_DOMAIN + install_id.encode("utf-8")).hexdigest()[:32]


def wire_identifier(value: Any, *, revision: bool = False) -> bool:
    """Accept an exact binding value without normalizing it; approval revisions cap at 256 UTF-16 units."""
    limit = 256 if revision else 512
    return (isinstance(value, str) and 0 < len(value) <= limit and value.isprintable()
            and value == value.strip() and (not revision or len(value.encode("utf-16-le")) <= 2 * limit))


def credits_supported(operations: list) -> bool:
    """Only the exact, unambiguous GET and PATCH declarations advertise the feature."""
    if not isinstance(operations, list):
        return False
    methods = []
    for row in operations:
        if not isinstance(row, dict) or not all(wire_identifier(row.get(key)) for key in ("method", "path")):
            return False
        if row["path"] == CREDITS_PATH:
            methods.append(row["method"])
    return sorted(methods) == ["GET", "PATCH"]


def _account(raw: Any) -> dict | None:
    """Read the agreed row shape, keeping nullable keys and discarding extensions."""
    if not isinstance(raw, dict) or not all(key in raw for key in _FIELDS):
        return None
    payer, revision, label, reason = (raw[key] for key in ("payerId", "revision", "payerLabel", "reason"))
    enabled, eligible = raw["enabled"], raw["eligible"]
    if (not all(wire_identifier(raw[key]) for key in ("harnessId", "profileId"))
            or raw["mode"] not in _MODES
            or not isinstance(enabled, bool) or not isinstance(eligible, bool)
            or (payer is not None and not wire_identifier(payer))
            or (revision is not None and not wire_identifier(revision, revision=True))
            or (label is not None and not wire_identifier(label))
            or (reason is not None and not wire_identifier(reason))
            or (payer is None) != (revision is None)
            or (enabled and revision is None)
            or (eligible != (reason is None))
            or (eligible and not enabled)
            or (raw["mode"] == "provider_managed" and (enabled or revision is not None))):
        return None
    return {key: raw[key] for key in _FIELDS}


def _matches_client(body: Any, client: str) -> bool:
    return (isinstance(client, str) and bool(_CLIENT_SLUG.fullmatch(client)) and isinstance(body, dict)
            and body.get("client") == client and isinstance(body.get("accounts"), list))


def _accounts(accounts: list) -> list | None:
    rows = [_account(raw) for raw in accounts]
    if any(row is None for row in rows):
        return None
    keys = {(row["harnessId"], row["profileId"]) for row in rows}
    revisions = [row["revision"] for row in rows if row["revision"] is not None]
    return rows if len(keys) == len(rows) and len(set(revisions)) == len(revisions) else None


def validate_credits(body: Any, client: str) -> dict:
    """An invalid or foreign envelope is not a usable partial snapshot."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if not _matches_client(body, client):
        raise ClaudexorUnavailable("malformed_response",
                                   "Claudexor returned an account-credits answer for another client "
                                   "or not in the published shape", status_code=200)
    if (rows := _accounts(body["accounts"])) is None:
        raise ClaudexorUnavailable("malformed_response",
                                   "Claudexor returned malformed or duplicate account-credit bindings", status_code=200)
    return {"client": client, "accounts": rows}


def read_credits(gateway, *, model: str = "", timeout_sec: float = 3.0) -> dict:
    """Read this installation's consent once; the caller has checked the catalog."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    client = credit_client()
    if not client:
        raise ClaudexorUnavailable("install_identity_unavailable",
                                   "This installation has no identity yet, so it cannot hold paid-continuation consent")
    query = {"client": client}
    if model:
        query["model"] = model
    body = gateway._request("GET", f"{CREDITS_PATH}?{urlencode(query)}", timeout_sec=timeout_sec)
    return validate_credits(body, client)


def credit_approval(snapshot: dict, *, harness_id: str, profile_id: str = "") -> dict | None:
    """Current native consent revisions for this request's harness and optional strict pin.

    `eligible` is an observation, not an admission: the engine checks coverage and policy
    at send time. A previous payer's revoke-only binding is never a revision to present.
    """
    client = credit_client()
    if (not _matches_client(snapshot, client) or not wire_identifier(harness_id)
            or (profile_id != "" and not wire_identifier(profile_id))):
        return None
    if (rows := _accounts(snapshot["accounts"])) is None:
        return None
    revisions = [row["revision"] for row in rows if row["mode"] == "native_credits" and row["enabled"]
                 and row["reason"] not in _UNSENT_REASONS and row["harnessId"] == harness_id
                 and (not profile_id or row["profileId"] == profile_id)]
    return {"client": client, "revisions": revisions} if revisions else None


__all__ = ["CREDITS_PATH", "credit_client", "credits_supported", "read_credits", "credit_approval",
           "validate_credits", "wire_identifier"]
