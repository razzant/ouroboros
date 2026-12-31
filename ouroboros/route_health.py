"""Bounded, revision-bound API connection health projection and wire refusal extraction.

Tracks non-transient API access/billing/route refusal episodes per
``(connection_id, connection_revision)`` in ``<drive_root>/state/route_health.json``
(``[bounded]``, capped at 64 entries, stat-gated O(1) reads) so ``GET /api/settings``,
``inspect_route``, and ``capability_breakage`` stay O(1) without scanning multi-GB
attempt ledgers.

Episodes clear on acceptance at their own revision and disappear from view when
the revision changes, without timers. Transient rate limits (429
without billing codes), 5xx outages, timeouts, content-policy refusals, and local
``ConnectionError``s never open a connection refusal episode.
"""
from __future__ import annotations

import logging
import pathlib
import threading
import uuid
from typing import Any, Dict, List, Mapping, Optional

from ouroboros.llm_probe import BILLING_CREDIT_CODES
from ouroboros.provider_connections import (
    CONNECTIONS_KEY,
    PROVIDER_KINDS,
    api_connection_for_model,
    connection_display,
    connection_id,
    connection_rows,
    live_connection_account,
    refused_dispatch_account,
    settings_snapshot,
)
from ouroboros.provider_models import parse_model_route
from ouroboros.utils import atomic_write_json, json_update_lock, read_json_dict, utc_now_iso
from ouroboros.zai_chat import private_batch_diagnostic

log = logging.getLogger(__name__)

ROUTE_HEALTH_FILENAME = "route_health.json"
MAX_TRACKED_CONNECTIONS = 64
_WORDS_LIMIT = 240
_UPSTREAM_LIMIT = 8
_PROCESS_BOOT_ID = uuid.uuid4().hex[:12]

_LOCK = threading.Lock()
_CACHE: Dict[str, tuple[tuple, Dict[str, Any]]] = {}

# Anthropic-via-OpenRouter BYOK returns HTTP 400 with no structured billing code.
ANTHROPIC_BYOK_LOW_CREDIT_PHRASE = "credit balance is too low"
_CONTENT_POLICY_CODES = frozenset({
    "content_filter",
    "content_policy_violation",
    "codex_content_policy_denied",
    "provider_policy_refusal",
})
_PROVIDER_TOS_403 = "prohibited due to a violation of provider terms of service"
API_KEY_AUTH = "api_key_auth"
API_KEY_BILLING = "api_key_billing"
API_KEY_WAIT_REASONS = frozenset({API_KEY_AUTH, API_KEY_BILLING})
_KEY_AUTH_CODES = frozenset({"invalid_api_key", "authentication_error"})
_OPENROUTER_KEY_LIMIT = "openrouter_key_limit"


def openrouter_key_limit(provider: str, status: Any, error: Any) -> bool:
    """Only the router's own error names the key, never an upstream, a previous attempt or scope alone."""
    # OpenRouter documents a pre-routing 403 (Errors and Debugging, Budget errors).
    # On 2026-12-25 we also observed its structured error.metadata.limit_source on a 402.
    meta = error.get("metadata") if isinstance(error, dict) else None
    return (provider == "openrouter" and type(status) is int and status in (402, 403)
            and isinstance(meta, dict) and meta.get("limit_source") == _OPENROUTER_KEY_LIMIT)


def _payer(attempt_id, binding):
    """Compare this send's price binding without publishing a key fingerprint or linking different attempts."""
    from ouroboros.utils import sha256_text

    if not (attempt_id and isinstance(binding, dict) and binding.get("endpoint") and binding.get("credential_sha256")):
        return ""
    return sha256_text(f"{attempt_id}:{binding['endpoint']}:{binding['credential_sha256']}")


def refused_key_stamp(request, attempt_id, status, exc, payload) -> str:
    """Keep the veto even when prior work leaves the bill open or the stream's words must stay private."""
    from ouroboros._usage_response import provider_body_error, provider_failure_payload

    if request.provider != "openrouter" or not request.provider_receipt_binding:
        return ""
    if exc is None:
        error = provider_body_error(payload)
        status = error and error.get("code")
    elif status in (402, 403):
        receipt = getattr(exc, "stream_receipt", None) or {}
        if (not isinstance(receipt, dict) or receipt.get("generation_conflict") or receipt.get("generation_binding_error")
                or receipt.get("attempt_id") not in (None, "", attempt_id)):
            return ""
        body = provider_failure_payload(exc)
        error = body.get("error", body) if isinstance(body, dict) else None  # SDK may unwrap it
    else:
        return ""
    return _payer(attempt_id, request.provider_receipt_binding) if openrouter_key_limit(request.provider, status, error) else ""


def same_refused_key(stamp, attempt_id, model, llm) -> bool:
    """A connection edit can change only routing. Compare the actual endpoint and credential."""
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_routing import resolve_target
    from ouroboros.openrouter_cost import binding_for_target

    if parse_model_route(model, use_local=False).kind != "openrouter":
        return False
    try:
        target = resolve_target(model, api_key_override=getattr(llm, "_api_key_override", None))
    except ConnectionUnavailable:
        return False  # the ordinary missing-connection path owns this route
    return bool(stamp and stamp == _payer(attempt_id, binding_for_target(target)))


def refused_key_in_round(usage, round_idx, model, use_local, llm=None) -> dict:
    """The unanswered round's refusal on this payer, across models, connection aliases and routing edits."""
    from ouroboros.transport_custody import round_call_tail

    for row in round_call_tail(usage, round_idx) if not use_local else ():
        if row.get("usable_reply"):
            break
        if (stamp := row.get("refused_key")) and same_refused_key(stamp, row.get("physical_attempt_id"), model, llm):
            return row
    return {}


def api_key_error_body(body: Any) -> bool:
    """Whether the returned JSON carries a terminal error envelope to read for key refusal, not its cause."""
    from ouroboros._usage_response import provider_body_error, responses_body

    return provider_body_error(body) is not None and (not responses_body(body) or body["status"] == "failed")


def provider_content_refusal(answer: Any, status: Optional[int]) -> bool:
    """A received 403's own policy evidence (#4284 or the exact ToS rejection), never display words or a cited error."""
    if status != 403 or answer is None or not answer.walk_complete:
        return False
    for index, obj in enumerate(answer.objects):
        if not answer.direct_error(index):
            continue
        metadata = obj.value.get("metadata")
        # OpenRouter types its own refusals of content, and its moderation answer names the input it flagged:
        # https://openrouter.ai/docs/api/reference/errors-and-debugging (2026-12-24).
        if (any(code.lower() in _CONTENT_POLICY_CODES for code in obj.codes)
                or isinstance(metadata, dict) and (metadata.get("error_type") in ("content_policy_violation", "refusal")
                                                   or "flagged_input" in metadata)
                or _PROVIDER_TOS_403 in obj.message.lower()):
            return True
    return False


def api_key_refusal_reason(status: Optional[int], codes: List[str], *, provider: str, qwencloud: bool = False,
                           answer: Any = None, kimi_kind: str = "") -> str:
    """The current provider answer's key refusal, narrower than a connection-health episode.

    The caller separately proves that this attempt received an uncontradicted terminal refusal, and says whether
    the send's own target was a QwenCloud profile row (``qwencloud``). ``status`` None is a body's or a stream
    frame's typed error without an HTTP-shaped code, read by its codes alone. Neither a rejected model/policy nor a
    temporary request or in-flight limit means the key failed.
    """
    from ouroboros.qwencloud import qwencloud_refusal

    declared = {code.strip().lower() for code in codes}
    if (provider not in PROVIDER_KINDS or status not in {None, 400, 401, 402, 403, 429}
            or declared & (_CONTENT_POLICY_CODES | {"openrouter_in_flight_budget"})
            or provider_content_refusal(answer, status)):
        return ""
    if provider == "openai-compatible" and status == 429:
        # The Code profile's own verdict outranks generic codes such as insufficient_quota.
        if kimi_kind == "subscription_window_exhausted":
            return ""
        if kimi_kind == "quota_exhausted":
            return API_KEY_BILLING
    if declared & {"rate_limit_exceeded", "rate_limit_error"}:
        return ""
    if status == 401 or (status in {None, 400, 403} and declared & _KEY_AUTH_CODES):
        return API_KEY_AUTH
    if answer and answer.objects and openrouter_key_limit(provider, status, answer.objects[0].value):
        return API_KEY_BILLING
    if qwencloud:  # its reference reads its own codes: `insufficient_quota` is its token rate, never money (qwencloud.py)
        if qwencloud_refusal(status, codes)[0] == "billing":
            return API_KEY_BILLING
        declared.discard("insufficient_quota")
    if status == 402:
        return API_KEY_BILLING
    return API_KEY_BILLING if status in {None, 400, 403, 429} and declared & BILLING_CREDIT_CODES else ""


class ApiKeyBodyRefusal(RuntimeError):
    """A completed, empty reply with a typed access refusal; the full body already belongs to its attempt.

    The private capture names the profile. For legacy QwenCloud captures, ``bind`` can still read its lane's own
    body-error stamp. A membership window can only be established by the capture itself."""

    def __init__(self, capture, answer, readings, kimi_refusal):
        from ouroboros.qwencloud import qwencloud_refusal
        from ouroboros.utils import sanitize_tool_result_for_log

        super().__init__(sanitize_tool_result_for_log(answer.innermost()[1] or "Provider refused API key access"))
        self.readings, self.reason = readings, readings[0]
        self.kimi_code_refusal = ((kimi_refusal[0], sanitize_tool_result_for_log(kimi_refusal[1]), str(self))
                                  if kimi_refusal else None)
        self._profile_refusal = qwencloud_refusal(answer.status, answer.own_codes()) if readings[1] == API_KEY_BILLING else ("", "")
        self.profile_refusal = ("", "")
        self.physical_attempt_capture, self.status_code = capture, answer.status
        self.body = {"error": {"code": answer.status, "message": str(self)}}

    def bind(self, qwencloud: bool):
        from ouroboros.qwencloud import KIND, PROFILE

        capture = self.physical_attempt_capture
        if capture.connection_profile is not None:
            qwencloud = capture.provider == KIND and capture.connection_profile == PROFILE
        self.reason = self.readings[1 if qwencloud else 0]
        self.profile_refusal = self._profile_refusal if qwencloud else ("", "")
        return self if self.reason or self.kimi_code_refusal else None

    @classmethod
    def from_received(cls, capture, payload):
        from ouroboros import kimi_code
        from ouroboros._usage_response import provider_answer
        from ouroboros.transport_custody import returned_refusal_conflicts

        if not api_key_error_body(payload):
            return None
        answer = provider_answer(payload)
        kimi_refusal = kimi_code.returned_refusal(capture.provider, capture.connection_profile, answer)
        readings = tuple(api_key_refusal_reason(answer.status, answer.own_codes(), provider=capture.provider,
                         qwencloud=profile, answer=answer, kimi_kind=kimi_refusal[0] if kimi_refusal else "")
                         for profile in (False, True))
        if (kimi_refusal or any(readings)) and answer.walk_complete and not returned_refusal_conflicts(capture, payload, answer.status):
            return cls(capture, answer, readings, kimi_refusal)


def received_resource_wait_reason(error: Exception, *, model: str) -> str:
    """The send observer can offer a returned subscription window or a key refusal to the wait owner."""
    from ouroboros.failure_classification import confirmed_api_key_refusal, confirmed_subscription_refusal

    if isinstance(error, ApiKeyBodyRefusal) and confirmed_subscription_refusal(error, model=model):
        return "quota"
    return confirmed_api_key_refusal(error, model=model, use_local=False)


def _health_path(drive_root: Any) -> pathlib.Path:
    return pathlib.Path(drive_root) / "state" / ROUTE_HEALTH_FILENAME


def _session_boot_id() -> str:
    """Shared server-generation boot id across server and spawned workers (fresh on restart)."""
    try:
        from ouroboros.process_custody import current_custody_session_id

        sid = str(current_custody_session_id() or "").strip()
        if sid:
            return sid[:12]
    except Exception:
        pass
    return _PROCESS_BOOT_ID


def connection_revision_key(
    model: str,
    *,
    dispatch_account: str = "",
    connection_document: str = "",
    use_local: bool = False,
) -> str:
    """Stable non-secret revision identity for an API connection.

    Saved UI/settings connections carry ``api:<conn>#<rev>`` from
    ``provider_connections``. When credentials come from environment variables or a
    hand-edited document (``dispatch_account == ""``), falls back to a server-session-scoped
    token ``proc:<boot_id>:<conn>:<doc_or_env>`` shared by server and spawned workers via
    ``process_custody.current_custody_session_id()`` without ever conflating rotated env
    credentials across restarts. Unproven/racy reads return ``""``.
    """
    if use_local:
        return ""
    return connection_revision_for_id(api_connection_for_model(model, False),
                                      dispatch_account=dispatch_account, connection_document=connection_document)


def connection_revision_for_id(conn_id: str, *, dispatch_account: str, connection_document: str) -> str:
    """Use the connection and document resolved for this send, even if the key has since changed."""
    account = str(dispatch_account or "").strip()
    if account:
        return account
    if not conn_id:
        return ""
    doc = str(connection_document or "").strip()
    if doc.startswith("unproven:"):
        return ""
    return f"proc:{_session_boot_id()}:{conn_id}:{doc or 'env'}"


def live_connection_revision_key(model: str, *, use_local: bool = False) -> str:
    """Current non-secret revision identity for ``model`` from live settings/document state."""
    if use_local:
        return ""
    model = str(model or "")
    try:
        account = live_connection_account(model)
    except Exception:
        account = ""
    snap = None if account else settings_snapshot()
    doc = "document:" + ":".join(map(str, snap[1:])) if snap else ""
    return connection_revision_key(model, dispatch_account=account, connection_document=doc)


def connection_display_for_route(
    model: str,
    *,
    use_local: bool = False,
    settings: Optional[Mapping[str, Any]] = None,
) -> str:
    """Owner-facing connection label for any API route (never raw ``"default"``)."""
    if use_local:
        return ""
    route = parse_model_route(str(model or ""), use_local=False)
    if not route.valid or route.kind not in PROVIDER_KINDS:
        return ""
    return connection_display_for_id(route.kind, route.connection, settings=settings)


def connection_display_for_id(
    provider: str,
    connection: str = "",
    *,
    settings: Optional[Mapping[str, Any]] = None,
) -> str:
    """Owner-facing connection label from ``(provider, connection)``."""
    kind = str(provider or "").strip().lower()
    if kind not in PROVIDER_KINDS:
        return ""
    conn = _norm_connection(connection)
    try:
        if settings is not None:
            raw_rows = settings.get(CONNECTIONS_KEY)
        else:
            from ouroboros.config import runtime_setting

            raw_rows = runtime_setting(CONNECTIONS_KEY, None)
        rows = connection_rows(raw_rows)
    except Exception:
        rows = []
    return connection_display(kind, conn, rows)


def extract_provider_words(
    exc: Any = None,
    payload: Any = None,
    *,
    limit: int = _WORDS_LIMIT,
) -> str:
    """Bounded provider words or a closed host diagnostic when the rejected body must stay private."""
    if closed := private_batch_diagnostic(exc):
        return closed[:limit]
    from ouroboros._usage_response import provider_answer
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.observability import redact_projection

    if isinstance(exc, ProviderStreamError) and (closed := exc.display_message):
        return closed[:limit]
    text = ""
    source = exc if exc is not None else (payload if isinstance(payload, Mapping) else None)
    if source is not None:
        try:
            answer = provider_answer(source)
            text = str(answer.innermost()[1] or "").strip()
        except Exception:
            text = ""
    if not text and isinstance(payload, Mapping):
        err = payload.get("error")
        if isinstance(err, Mapping):
            text = str(err.get("message") or "").strip()
        elif isinstance(err, str):
            text = err.strip()
    if not text and exc is not None:
        raw = str(exc or "").strip()
        if raw:
            text = raw
    if not text:
        return ""
    try:
        text = str(redact_projection(text).value or "")
    except Exception:
        return ""
    folded = " ".join(text.split()).strip()
    if not folded:
        return ""
    return _whole_words(folded, limit)


def _whole_words(text: str, limit: int) -> str:
    """``text`` within ``limit``, cut between words: these words are links on a card, and half an address leads elsewhere."""
    return text if len(text) <= limit else text[: max(1, limit - 1)].rsplit(" ", 1)[0].rstrip() + "…"


def extract_openrouter_attempts(
    exc: Any = None,
    payload: Any = None,
    *,
    limit: int = _UPSTREAM_LIMIT,
) -> List[List[Any]]:
    """Extract bounded ``[provider, status]`` pairs from OpenRouter failure metadata."""
    if private_batch_diagnostic(exc):
        return []  # Rejected tool-batch envelopes are private, including provider-shaped sidecars.
    from ouroboros._usage_response import provider_failure_payload

    body = payload if isinstance(payload, Mapping) else None
    if body is None and exc is not None:
        try:
            candidate = provider_failure_payload(exc)
            body = candidate if isinstance(candidate, Mapping) else None
        except Exception:
            body = None
    if not isinstance(body, Mapping):
        return []
    attempts = None
    or_meta = body.get("openrouter_metadata")
    if isinstance(or_meta, Mapping) and isinstance(or_meta.get("attempts"), list):
        attempts = or_meta["attempts"]
    else:
        err = body.get("error")
        err_meta = err.get("metadata") if isinstance(err, Mapping) else None
        if isinstance(err_meta, Mapping) and isinstance(err_meta.get("attempts"), list):
            attempts = err_meta["attempts"]
        elif isinstance(body.get("metadata"), Mapping) and isinstance(body["metadata"].get("attempts"), list):
            attempts = body["metadata"]["attempts"]
    if not attempts:
        return []
    pairs: List[List[Any]] = []
    for item in attempts[:limit]:
        if isinstance(item, Mapping):
            name = str(item.get("provider_name") or item.get("provider") or item.get("tag") or "").strip()[:64]
            status = item.get("status_code") if item.get("status_code") is not None else item.get("status")
            if isinstance(status, bool):
                status = None
            elif isinstance(status, str) and status.isdigit():
                status = int(status)
            elif not isinstance(status, int):
                status = str(status)[:16] if status is not None else None
            if name or status is not None:
                pairs.append([name or "unknown", status])
    return pairs


def _is_tos_or_content_refusal(exc: Any, words: str, code: str) -> bool:
    low_code = str(code or "").strip().lower()
    if low_code in _CONTENT_POLICY_CODES:
        return True
    if exc is not None:
        from ouroboros._usage_settlement import _is_tos_rejection

        if _is_tos_rejection(exc):
            return True
    low = str(words or "").lower()
    return _PROVIDER_TOS_403 in low or "content moderation" in low


def is_connection_refusal_episode(
    *,
    status_code: Optional[int] = None,
    error_kind: str = "",
    code: str = "",
    provider_code: str = "",
    codes: Optional[List[str]] = None,
    words: str = "",
    is_policy_refusal: bool = False,
    is_in_flight_budget: bool = False,
    exc: Any = None,
) -> bool:
    """Whether a failure opens/updates a connection-level refusal episode.

    Strictly excludes transient rate limits (429 without billing codes), 5xx,
    timeouts, content/ToS refusals, local ConnectionErrors, and subscription
    windows so only genuine access/billing/route refusals surface.
    """
    low_kind = str(error_kind or "").strip().lower()
    low_code = str(code or "").strip().lower()
    low_pcode = str(provider_code or "").strip().lower()
    all_codes = {c.strip().lower() for c in (codes or []) if str(c or "").strip()}
    if low_code:
        all_codes.add(low_code)
    if low_pcode:
        all_codes.add(low_pcode)
    if is_policy_refusal or is_in_flight_budget:
        return False
    if "openrouter_in_flight_budget" in all_codes:
        return False
    if low_kind in ("subscription_window_exhausted", "context_overflow", "request_too_large",
                    "provider_transient", "transport_unavailable", "provider_outcome_unknown"):
        return False
    if all_codes & _CONTENT_POLICY_CODES or status_code not in (401, 402) and _is_tos_or_content_refusal(
            exc, words, low_code or low_pcode):  # a 401 or a 402 is about the key or its money whatever its words say
        return False
    if "connection_unavailable" in all_codes:
        return True
    if status_code in (401, 402, 404):
        return True
    if status_code == 403:
        return True
    billing_hit = (
        bool(all_codes & BILLING_CREDIT_CODES)
        or ANTHROPIC_BYOK_LOW_CREDIT_PHRASE in str(words or "").lower()
        or low_kind == "quota_exhausted"
    )
    if status_code in (400, 429) and billing_hit:
        return True
    return low_kind in ("auth_error", "quota_exhausted")


def names_the_key(status: Any, code: str, error_kind: str = "", words: str = "") -> bool:
    """Whether a refusal types a cause in the key, its money or the connection itself: a person's news once.

    A bare 403 or 404 refuses one request (a banned model, no eligible endpoint, a filter), and its error class is
    read off that status alone. Its episode is current state and clears on the next accepted call; a row stays."""
    return (status not in (403, 404) or str(code or "").strip().lower() in (
                _KEY_AUTH_CODES | API_KEY_WAIT_REASONS | BILLING_CREDIT_CODES | {_OPENROUTER_KEY_LIMIT})
            or error_kind == "quota_exhausted" or ANTHROPIC_BYOK_LOW_CREDIT_PHRASE in str(words or "").lower())


def _read_store(drive_root: Any, *, bypass_memo: bool = False) -> Dict[str, Any]:
    path = _health_path(drive_root)
    key = str(path.resolve(strict=False))
    try:
        st = path.stat()
    except OSError:
        _CACHE.pop(key, None)
        return {"version": 1, "connections": {}}
    sig = (st.st_ino, st.st_mtime_ns, st.st_size)
    if not bypass_memo:
        cached = _CACHE.get(key)
        if cached is not None and cached[0] == sig:
            return cached[1]
    raw = read_json_dict(path)
    conns = raw.get("connections") if isinstance(raw, dict) and isinstance(raw.get("connections"), dict) else {}
    data = {"version": 1, "connections": {str(k): dict(v) for k, v in conns.items() if isinstance(v, dict)}}
    _CACHE[key] = (sig, data)
    return data


def _write_store(drive_root: Any, data: Dict[str, Any]) -> None:
    path = _health_path(drive_root)
    conns = data.get("connections") or {}
    if len(conns) > MAX_TRACKED_CONNECTIONS:
        ordered = sorted(conns.items(), key=lambda kv: str(kv[1].get("last_seen") or ""), reverse=True)
        conns = dict(ordered[:MAX_TRACKED_CONNECTIONS])
    payload = {"version": 1, "connections": conns}
    atomic_write_json(path, payload)
    key = str(path.resolve(strict=False))
    try:
        st = path.stat()
        _CACHE[key] = ((st.st_ino, st.st_mtime_ns, st.st_size), payload)
    except OSError:
        _CACHE.pop(key, None)


def _norm_connection(connection: str) -> str:
    clean = str(connection or "").strip()
    return "" if clean == "default" else clean


def _revision_is_current(stored_rev: str, current_rev: str) -> bool:
    stored = str(stored_rev or "").strip()
    current = str(current_rev or "").strip()
    if not stored or not current:
        return False
    if stored.startswith("proc:") and not stored.startswith(f"proc:{_session_boot_id()}:"):
        return False
    return stored == current


def _current_revision_for_id(provider: str, connection: str) -> str:
    kind = str(provider or "").strip().lower()
    if kind not in PROVIDER_KINDS:
        return ""
    conn = _norm_connection(connection)
    probe_model = f"{kind}@{conn}::probe" if conn else f"{kind}::probe"
    return live_connection_revision_key(probe_model, use_local=False)


def record_connection_accepted(
    drive_root: Any,
    *,
    provider: str,
    connection_revision: str,
    connection: str = "",
) -> bool:
    """Clear only the refusal episode for the accepted send's revision."""
    kind = str(provider or "").strip().lower()
    if kind not in PROVIDER_KINDS or not drive_root or not connection_revision:
        return False
    cid = connection_id(kind, _norm_connection(connection))
    if cid not in _read_store(drive_root)["connections"]:
        return False
    path = _health_path(drive_root)
    with _LOCK, json_update_lock(path):
        conns = dict(_read_store(drive_root, bypass_memo=True)["connections"])
        if not _revision_is_current(conns.get(cid, {}).get("connection_revision", ""), connection_revision):
            return False
        del conns[cid]
        try:
            _write_store(drive_root, {"version": 1, "connections": conns})
            return True
        except Exception:
            log.debug("Failed to clear route_health entry %s", cid, exc_info=True)
            return False


def record_connection_refusal(
    drive_root: Any,
    *,
    provider: str,
    connection_revision: str,
    connection: str = "",
    status_code: Optional[int] = None,
    code: str = "",
    words: str = "",
    upstream: Optional[List[List[Any]]] = None,
    model: str = "",
    now: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Open or update a revision-bound refusal episode for an API connection."""
    kind = str(provider or "").strip().lower()
    rev = str(connection_revision or "").strip()
    if kind not in PROVIDER_KINDS or not drive_root or not rev:
        return None
    conn = _norm_connection(connection)
    cid = connection_id(kind, conn)
    ts = str(now or utc_now_iso())
    path = _health_path(drive_root)
    with _LOCK, json_update_lock(path):
        conns = dict(_read_store(drive_root, bypass_memo=True)["connections"])
        prev = conns.get(cid, {})
        same_episode = prev.get("connection_revision") == rev
        # Revision tokens are identities, not clocks. Replacing another revision needs a live match.
        if prev and not same_episode and not _revision_is_current(rev, _current_revision_for_id(kind, conn)):
            return None
        episode = {
            "connection_id": cid,
            "provider": kind,
            "connection": conn,
            "connection_revision": rev,
            "status_code": status_code if isinstance(status_code, int) else None,
            "code": str(code or "")[:80],
            "words": str(words or "")[:_WORDS_LIMIT],
            "upstream": list(upstream[:_UPSTREAM_LIMIT]) if upstream else [],
            "model": str(model or "")[:160],
            "failing_since": str(prev.get("failing_since") or ts) if same_episode else ts,
            "last_seen": ts,
            "count": int(prev.get("count") or 0) + 1 if same_episode else 1,
        }
        conns[cid] = episode
        try:
            _write_store(drive_root, {"version": 1, "connections": conns})
        except Exception:
            log.debug("Failed to persist route_health entry %s", cid, exc_info=True)
            return None
        return dict(episode)


def active_connection_refusal(
    drive_root: Any,
    provider: str,
    connection: str = "",
    *,
    current_revision: str = "",
) -> Optional[Dict[str, Any]]:
    """Return active refusal episode for ``(provider, connection)``, or None if clean/stale."""
    kind = str(provider or "").strip().lower()
    if kind not in PROVIDER_KINDS or not drive_root:
        return None
    conn = _norm_connection(connection)
    cid = connection_id(kind, conn)
    store = _read_store(drive_root)
    entry = store["connections"].get(cid)
    if not isinstance(entry, dict):
        return None
    cur_rev = str(current_revision or "").strip() or _current_revision_for_id(kind, conn)
    if not _revision_is_current(str(entry.get("connection_revision") or ""), cur_rev):
        return None
    return dict(entry)


def active_refusal_episodes(
    drive_root: Any,
    *,
    live_revisions: Optional[Mapping[str, str]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return ``{connection_id: episode}`` for all currently active refusal episodes."""
    if not drive_root:
        return {}
    store = _read_store(drive_root)
    active: Dict[str, Dict[str, Any]] = {}
    for cid, entry in store["connections"].items():
        if not isinstance(entry, dict):
            continue
        provider = str(entry.get("provider") or "")
        conn = str(entry.get("connection") or "")
        cur_rev = (
            str(live_revisions.get(cid) or "")
            if live_revisions is not None
            else _current_revision_for_id(provider, conn)
        )
        if _revision_is_current(str(entry.get("connection_revision") or ""), cur_rev):
            active[cid] = dict(entry)
    return active


def observe_attempt_outcome(
    reservation: Any,
    *,
    accepted: bool,
    exc: Any = None,
    payload: Any = None,
    facts: Optional[Mapping[str, Any]] = None,
    connection_profile: str = "",
) -> None:
    """Best-effort hook from physical attempt settlement to ``route_health.json``."""
    try:
        provider = str(getattr(reservation, "provider", "") or "").strip().lower()
        if provider not in PROVIDER_KINDS or private_batch_diagnostic(exc):
            # A rejected generation cannot testify about whether this connection admits requests.
            return
        drive_root = getattr(reservation, "drive_root", None)
        connection = str(getattr(reservation, "connection", "") or "")
        rev = str(getattr(reservation, "connection_revision", "") or "")
        if not rev:
            return
        if accepted:
            record_connection_accepted(drive_root, provider=provider, connection=connection, connection_revision=rev)
            return
        from ouroboros._usage_response import provider_answer, typed_values
        from ouroboros.failure_classification import raised_refusal_conflicts
        from ouroboros import kimi_code
        from ouroboros.llm_stream import ProviderStreamError
        from ouroboros.qwencloud import KIND, PROFILE, qwencloud_refusal
        from ouroboros.transport_custody import http_response_on_chain, returned_refusal_conflicts, stream_refusal_pre_output

        stream = isinstance(exc, ProviderStreamError)
        if stream and (not stream_refusal_pre_output(reservation, exc)
                       or getattr(exc, "refusal_alternate_payload", None) is not None):
            return  # read the frame against its reservation: settlement has not yet attached the final capture

        status = (facts or {}).get("provider_status_code") if isinstance(facts, Mapping) else None
        if status is None and exc is not None:
            raw_status = getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)
            if isinstance(raw_status, int):
                status = raw_status
        body = exc.body if stream else payload
        answer = provider_answer(body if isinstance(body, Mapping) else exc)
        if stream and exc.stream_rejected:
            status = None  # the frame's 200 sentinel is not its own refusal status
        elif exc is None:
            if status is None or (type(status) is int and 200 <= status < 300):
                status = answer.status or status
            if returned_refusal_conflicts(reservation, body, answer.status):
                return
        if not answer.walk_complete or provider_content_refusal(answer, status):
            return
        words = str((facts or {}).get("words") or "") or extract_provider_words(exc=exc, payload=payload)
        upstream = (facts or {}).get("upstream")
        if upstream is None:
            upstream = extract_openrouter_attempts(exc=exc, payload=payload)
        unnumbered = exc.stream_rejected if stream else exc is None and answer.status is None and (
            status is None or type(status) is int and 200 <= status < 300)
        codes = typed_values(exc, answer) if exc is not None and not stream else answer.own_codes()
        qwencloud = provider == KIND and connection_profile == PROFILE
        vendor_kind, vendor_code = qwencloud_refusal(status, codes) if qwencloud else ("", "")
        kimi_refusal = (kimi_code.returned_refusal(provider, connection_profile, answer) if exc is None and api_key_error_body(body)
                        else getattr(exc, "kimi_code_refusal", None) if connection_profile == kimi_code.PROFILE else None)
        kimi_kind = kimi_refusal[0] if kimi_refusal else ""
        if vendor_kind == "rate" or kimi_kind in {"subscription_window_exhausted", "provider_transient"}:
            return
        reading = api_key_refusal_reason(None if unnumbered else status, codes, provider=provider, qwencloud=qwencloud,
                                         answer=answer, kimi_kind=kimi_kind)
        http = not stream and reading and http_response_on_chain(exc)
        if http and raised_refusal_conflicts(exc, status, payload=body, provider=provider):
            return  # an actual received reply with contrary work must not open a key episode
        key_reason = reading if stream or http or (exc is None and api_key_error_body(body)) else ""
        kind = {API_KEY_AUTH: "auth_error", API_KEY_BILLING: "quota_exhausted"}.get(key_reason, "")
        if key_reason and unnumbered:
            status = None  # Accounts shows the provider's typed code, not the transport's HTTP 200
        elif not key_reason and not unnumbered and vendor_kind == "billing":
            kind = "quota_exhausted"
        first_code = codes[0] if codes else str((facts or {}).get("provider_code") or "")
        in_flight = any(c.lower() == "openrouter_in_flight_budget" for c in codes)
        matching = _KEY_AUTH_CODES if key_reason == API_KEY_AUTH else (
            BILLING_CREDIT_CODES | {_OPENROUTER_KEY_LIMIT} if key_reason == API_KEY_BILLING and provider == "openrouter"
            else BILLING_CREDIT_CODES)
        preferred = (vendor_code or kimi_kind) if key_reason == API_KEY_BILLING else vendor_code if not key_reason else ""
        matched_code = preferred or next((c for c in codes if c.lower() in matching), first_code)
        if not is_connection_refusal_episode(
            status_code=status if isinstance(status, int) else None,
            error_kind=kind,
            code=matched_code,
            provider_code=first_code,
            codes=codes,
            words=words,
            is_in_flight_budget=in_flight,
            exc=exc,
        ):
            return
        record_connection_refusal(
            drive_root,
            provider=provider,
            connection=connection,
            connection_revision=rev,
            status_code=status if isinstance(status, int) else None,
            code=matched_code,
            words=words,
            upstream=list(upstream) if isinstance(upstream, list) else [],
            model=str(getattr(reservation, "model", "") or ""),
        )
    except Exception:
        log.debug("route_health observation skipped", exc_info=True)


def is_org_fixed_connection(conn_id: str) -> bool:
    """Whether ``conn_id`` is managed by deployment policy's fixed Safety Supervisor checker."""
    cid = str(conn_id or "").strip()
    if not cid:
        return False
    try:
        from ouroboros.deployment_policy import policy_state

        state = policy_state()
        checker = ((state or {}).get("deployment") or {}).get("checker") if isinstance(state, Mapping) else None
        fixed = checker.get("connections") if isinstance(checker, Mapping) else None
        return isinstance(fixed, list) and cid in fixed
    except Exception:
        return False


def announce_api_key_wait(waiter: Any, error: Exception, model: str, reason: str) -> None:
    """Report the refused connection through the normal outbox before waiting; a new revision retires the notice."""
    from ouroboros.failure_classification import exception_status_code
    from ouroboros.llm_substitution import announce_api_connection_refusal

    capture = getattr(error, "physical_attempt_capture", None)
    if getattr(capture, "refused_key", ""):  # the card can follow a new alias, the refusal cannot
        model = capture.model
    refused = refused_dispatch_account(error, model)
    status = error.status_code if isinstance(error, ApiKeyBodyRefusal) else (
        None if getattr(error, "stream_rejected", False) is True else exception_status_code(error))
    announce_api_connection_refusal(
        waiter.canonical_root, model=model, task_id=waiter.task_id, task=waiter.task, event_queue=waiter.event_queue, waits=True,
        failure={"ts": utc_now_iso(), "status_code": status, "provider_code": reason,
                 "physical_attempt_id": getattr(capture, "attempt_id", ""), "upstream": extract_openrouter_attempts(exc=error),
                 "failure_code": "auth_error" if reason == API_KEY_AUTH else "quota_exhausted",
                 "connection_revision": refused,
                 "provider_display": {"_last_llm_provider_message": extract_provider_words(exc=error)}},
    )


def connection_refusal_conflict(error: BaseException, status: int | None) -> bool | None:
    """Whether work contradicts a raised connection refusal; None leaves legacy non-wire errors unchanged."""
    from ouroboros.failure_classification import raised_refusal_conflicts
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.transport_custody import http_response_on_chain

    if private_batch_diagnostic(error):  # an interrupted direct tool batch is evidence of work
        return True
    if isinstance(error, ProviderStreamError) or http_response_on_chain(error):
        return raised_refusal_conflicts(error, status)
    return None


def failure_health(drive_root: Any, route: Any, failure: Mapping[str, Any]) -> tuple[bool, Optional[dict]]:
    """May this failure speak about the connection now, and which episode can it cite? Unknown binding can cite
    only the request itself; an earlier key or a contradicted refusal cannot open a connection notice."""
    bound = failure.get("connection_revision")
    if failure.get("connection_refusal_unproven") or (bound and bound != _current_revision_for_id(route.kind, route.connection)):
        return False, None
    return True, (active_connection_refusal(drive_root, route.kind, route.connection, current_revision=bound or "")
                  if drive_root and bound != "" else None)


def refusal_notice_facts(failure: Mapping[str, Any], episode: Optional[dict]) -> tuple:
    """Status, code, words, upstream, and source. Never mix an addressed send with the latest episode's answer."""
    if episode is not None and not failure.get("physical_attempt_id"):
        return (episode.get("status_code"), str(episode.get("code") or "").strip(), str(episode.get("words") or "").strip(),
                episode.get("upstream"), True)
    display = failure.get("provider_display")
    words = str(display.get("_last_llm_provider_message") or "").strip() if isinstance(display, Mapping) else ""
    if not words:
        words = extract_provider_words(payload={"error": {"message": str(failure.get("error") or "")}}, limit=160)
    return failure.get("status_code"), str(failure.get("provider_code") or "").strip(), words, failure.get("upstream"), False


def attach_connection_refusals(connections: List[Dict[str, Any]], drive_root: Any) -> List[Dict[str, Any]]:
    """Attach active ``refusal_episode`` facts onto ``GET /api/settings`` ``_meta.connections`` rows."""
    if not drive_root or not isinstance(connections, list):
        return connections
    try:
        episodes = active_refusal_episodes(drive_root)
    except Exception:
        return connections
    if not episodes:
        return connections
    out: List[Dict[str, Any]] = []
    for row in connections:
        if not isinstance(row, Mapping):
            out.append(row)
            continue
        cid = str(row.get("id") or "")
        ep = episodes.get(cid)
        if ep and row.get("enabled", True) is not False and row.get("configured", True) is not False:
            out.append({**row, "refusal_episode": ep})
        else:
            out.append(dict(row))
    return out


def api_connection_recovery_hint(failure: Mapping[str, Any]) -> str:
    """Owner-facing connection suffix for ``provider_recovery_hint`` when an API key refused."""
    model = str((failure or {}).get("model") or "").strip()
    if not model or (failure or {}).get("use_local"):
        return ""
    cid = api_connection_for_model(model, False)
    if not cid:
        return ""
    disp = connection_display_for_route(model, use_local=False) or cid
    where = "managed by your organization (contact your administrator)" if is_org_fixed_connection(cid) else "Settings → Accounts and keys"
    return f" Connection: {disp} ({where})."


def terminal_connection_refusal_fact(
    drive_root: Any,
    model: str,
    failure: Optional[Mapping[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Compact non-secret refusal fact for a failed task card's ``completion_notice``."""
    if not model:
        return None
    fail = dict(failure or {})
    if fail.get("use_local") is True:
        return None
    parsed = parse_model_route(str(model or ""), use_local=False)
    if not parsed.valid or parsed.kind not in PROVIDER_KINDS:
        return None
    cid = connection_id(parsed.kind, parsed.connection)
    eligible, ep = failure_health(drive_root, parsed, fail)
    if not eligible:
        return None
    status, code, words, _upstream, from_episode = refusal_notice_facts(fail, ep)
    if not from_episode and not is_connection_refusal_episode(
        status_code=status if isinstance(status, int) else None,
        error_kind=str(fail.get("failure_code") or ""),
        code=code,
        provider_code=code,
        words=words,
        is_in_flight_budget=(code.lower() == "openrouter_in_flight_budget"),
    ):
        return None
    return {
        "connection_id": cid,
        "connection_display": connection_display_for_id(parsed.kind, parsed.connection) or cid,
        "status_code": status if isinstance(status, int) else None,
        "words": _whole_words(" ".join(words.split()), 200),
        "org_fixed": is_org_fixed_connection(cid),
    }


def observe_connection_unavailable(
    drive_root: Any,
    model: str,
    exc: Any,
    *,
    use_local: bool = False,
) -> None:
    """Record a ``connection_unavailable`` episode for a named API route."""
    try:
        if use_local or not drive_root:
            return
        route = parse_model_route(str(model or ""), use_local=False)
        if not route.valid or route.kind not in PROVIDER_KINDS:
            return
        rev = live_connection_revision_key(str(model or ""), use_local=False)
        if not rev:
            return
        record_connection_refusal(
            drive_root,
            provider=route.kind,
            connection=route.connection,
            connection_revision=rev,
            code="connection_unavailable",
            words=extract_provider_words(exc=exc),
            model=str(model or ""),
        )
    except Exception:
        log.debug("route_health connection_unavailable observation skipped", exc_info=True)
