"""Capability Evidence — sourced, auditable knowledge of a route's context window.

Replaces the stale static per-model window table (deleted in v6.33.0). Every
window claim is EVIDENCE with a status and a source, scoped to a route
fingerprint (provider + base_url + model + headers/beta + relevant options):

  status:
    confirmed   — a trustworthy live/local source reported it
                  (source = provider_metadata | server_metadata | local_health)
    asserted    — the owner acknowledged it for an EXACT route fingerprint
                  (source = owner_ack); auditable, invalidated on ANY route change
    unprobeable — no metadata source and no owner-ack (e.g. OpenAI/Anthropic
                  direct, whose 1M is an undiscoverable per-request beta header)
    failed      — a probe was attempted and errored (transient; retried later)

``unknown`` (unprobeable | failed | no record) keeps sizing evidence unknown.

Remote probes are opportunistic and cached (24h for confirmed, 10 min for failed). Gate
readers pass ``allow_fetch=False`` so the hot path never blocks on a network
call. A provider outage marks evidence stale; it never erases a prior confirmed/
asserted record. The owner-ack is route-fingerprinted and NEVER a repo-wide
"trust this model" flag. Local capacity is read from the current owned serving
instance (a worker reads its owner's published, identity-checked binding), never
from training metadata or the persistent probe cache.
"""

from __future__ import annotations
from ouroboros.server_window import (SOURCE_LOCAL_HEALTH, SOURCE_SERVER_METADATA, SOURCE_PROVIDER_METADATA,
    MetadataWindow, physical_statement as _physical_statement, local_health_window as _local_health_window)


from ouroboros.density_probe import (  # noqa: F401 — public compatibility surface
    cold_start_density_probe, DENSITY_PROBE_MAX_TOKENS, DENSITY_PROBE_EFFORT, DENSITY_PROBE_SYSTEM_PROMPT,
)

import hashlib
import json
import logging
import pathlib
import re
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ouroboros.deadline_utils import parse_deadline_ts, utc_now
from ouroboros.utils import (
    atomic_write_json,
    is_credential_header_name,
    json_snapshot,
    json_update_lock,
    read_json_strict,
    utc_now_iso,
)
from ouroboros.context_budget import _parse_ctx_limit_number  # noqa: F401 — shared overflow parser

log = logging.getLogger(__name__)

_STORE_LOCK = threading.RLock()
_STORE_LOCK_WAIT_SEC = 4.0  # the platform lock's established bounded wait

STATUS_CONFIRMED = "confirmed"
STATUS_ASSERTED = "asserted"
STATUS_UNPROBEABLE = "unprobeable"
STATUS_FAILED = "failed"

SOURCE_OWNER_ACK = "owner_ack"
SOURCE_USER_SETTING = "user_setting"
SOURCE_NONE = "none"

#: The refused request's whole input where the provider states it beside the limit: OpenAI ("your messages
#: resulted in N tokens"), Anthropic ("prompt is too long: N tokens", "context limit: N + R"), Gemini
#: ("input token count (N)") and vLLM ("your request has N input tokens").
_CTX_MESSAGES_COUNT = re.compile(r"resulted in\s*([0-9][0-9,]*)\s*tokens", re.I)
_CTX_INPUT_PATTERNS: Tuple[re.Pattern[str], ...] = (
    _CTX_MESSAGES_COUNT,
    re.compile(r"prompt is too long:\s*([0-9][0-9,]*)\s*tokens", re.I),
    re.compile(r"context limit:\s*([0-9][0-9,]*)\s*\+", re.I),
    re.compile(r"(?:input length|the input)\s*\(\s*([0-9][0-9,]*)\s*tokens?\b", re.I),
    re.compile(r"([0-9][0-9,]*)\s*tokens? from the input messages", re.I),
    re.compile(r"input token count\s*\(?\s*([0-9][0-9,]*)", re.I),
    re.compile(r"request has\s*([0-9][0-9,]*)\s*input tokens", re.I),
)
#: Shares of the input where only the parts are stated: OpenAI's messages and functions (tool definitions),
#: OpenRouter's "N of <kind> input".
_CTX_INPUT_PART = re.compile(r"([0-9][0-9,]*)\s*(?:of [a-z]+ input|in the (?:messages|functions))", re.I)
#: The reply the refused request reserved ("R in the completion" / "in the output", Anthropic's "+ R", vLLM's
#: "max_tokens … is too large: R").
_CTX_REPLY_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"([0-9][0-9,]*)\s*tokens? for the completion", re.I),
    re.compile(r"([0-9][0-9,]*)\s*in the (?:completion|output)", re.I),
    re.compile(r"context limit:\s*[0-9][0-9,]*\s*\+\s*([0-9][0-9,]*)", re.I),
    re.compile(r"max(?:_completion)?_tokens'?\s+is too large:\s*([0-9][0-9,]*)", re.I),
)
#: OpenAI's and OpenRouter's "you requested (about) N tokens" is a total: the input plus that reserved reply.
_CTX_TOTAL_PATTERN = re.compile(r"you requested (?:(?:about|a total of)\s*)?([0-9][0-9,]*)\s*tokens", re.I)


def gateway_double_counted_cache(prompt_tokens: int, cached_tokens: int) -> bool:
    """A cache-inclusive total landing on 2 x cached (+-1): a gateway adding the cache read on top.

    Neither a density witness nor a conversation's size anchor (``context_anchor``) learns from it
    (``observe_token_density`` names the paid run that showed it)."""
    return bool(cached_tokens) and abs(int(prompt_tokens) - 2 * int(cached_tokens)) <= 1


def _parse_ctx_requested(text: str) -> Tuple[int, int, int]:
    """``(input, reply, total)`` of a refused request as the provider stated them beside its limit; 0 = unstated.

    A total beside its reply share gives the input as the difference, whatever parts it lists (messages,
    functions, images); else a stated whole input; else the sum of the stated input parts. A bare total stays a
    total: it already holds the reply that request reserved.
    """
    text = str(text or "")

    def first(patterns: Tuple[re.Pattern[str], ...]) -> int:
        for pat in patterns:
            m = pat.search(text)
            if m:
                return int(m.group(1).replace(",", ""))
        return 0

    reply = first(_CTX_REPLY_PATTERNS)
    total = first((_CTX_TOTAL_PATTERN,))
    if reply and total > reply:
        return total - reply, reply, total
    stated = first(_CTX_INPUT_PATTERNS) or sum(int(n.replace(",", "")) for n in _CTX_INPUT_PART.findall(text))
    if not (stated or reply or total):  # a server form the patterns above do not know (``size_refusal.FORMS``)
        from ouroboros.size_refusal import form_numbers

        found = form_numbers(text)
        if found is not None and found.units == "tokens":
            return found.requested, found.reply, 0
    return stated, reply, total


_KNOWN_STATUS = {STATUS_CONFIRMED, STATUS_ASSERTED}
_ACCOUNT_BINDING_FIELDS = ("source_id", "credential_profile_id", "account_fingerprint")

_CONFIRMED_TTL_SEC = 24 * 3600
_FAILED_TTL_SEC = 10 * 60


@dataclass
class CapabilityEvidence:
    window_tokens: int
    status: str
    source: str
    route_fp: str
    model: str = ""
    provider: str = ""
    ts: str = ""
    detail: str = ""
    stale: bool = False
    source_id: str = ""
    credential_profile_id: str = ""
    account_fingerprint: str = ""
    provenance: str = ""
    response_limit: Dict[str, Any] = field(default_factory=dict)
    route_facts: Dict[str, Any] = field(default_factory=dict)
    density_scope: str = ""  # owned launch witness, not the configured model name
    window_kind: str = "total"  # metadata may explicitly state an input-only limit
    retired_ack: Dict[str, Any] = field(default_factory=dict)
    server_window: Dict[str, Any] = field(default_factory=dict)
    window_read_id: str = ""
    window_instance_id: str = ""
    window_sequence: int = 0  # captured publication order, scoped to one observation route
    window_sequence_route: str = ""
    read: str = ""  # this resolution's own metadata read (``answered``/``failed``/none): a receipt fact, never stored
    # Fresh catalog bytes before an owner assertion can replace their size/date. Never a pool estimate.
    account_window: Optional[Tuple[str, int, str, str]] = None  # route fingerprint, tokens, kind, observed_at

    def to_json(self) -> Dict[str, Any]:
        stored = {**asdict(self), "window_tokens": int(self.window_tokens or 0), "stale": bool(self.stale)}
        stored.pop("read")
        stored.pop("account_window")
        stored.pop("density_scope")
        return stored


def is_known(evidence: Any, *, require_fresh: bool = False) -> bool:
    """Whether ``evidence`` is a KNOWN (confirmed/asserted) sourced observation.

    The SSOT for "does this record count as evidence at all". ``require_fresh``
    additionally rejects a STALE record — one past its TTL that the probe could not
    re-verify (an expired remote cache read on the no-fetch hot path, or a prior
    record kept across a provider outage). Callers share this predicate rather
    than restating the known/fresh distinction.

    Accepts any evidence-shaped record (``status`` / ``window_tokens`` / ``stale``),
    so a surface that carries the same fields — e.g. ``reviewer_window.ReviewerWindow``
    — reuses this predicate instead of re-deriving it."""
    if evidence is None:
        return False
    return (
        str(getattr(evidence, "status", "") or "") in _KNOWN_STATUS
        and int(getattr(evidence, "window_tokens", 0) or 0) > 0
        and not (require_fresh and bool(getattr(evidence, "stale", False)))
    )


# --- Route fingerprint ---------------------------------------------------------

def _canonical_headers(headers: Optional[Dict[str, Any]]) -> Tuple[Tuple[str, str], ...]:
    if not isinstance(headers, dict):
        return ()
    # Credentials are dispatch authentication, not route capability identity.
    # Omitting both value and presence keeps key rotation (or late key loading)
    # from invalidating otherwise identical route evidence.  Non-secret beta /
    # routing headers remain fingerprinted because they can change the window.
    return tuple(sorted(
        (str(k).lower(), str(v))
        for k, v in headers.items()
        if not is_credential_header_name(k)
    ))


def _canonical_options(options: Optional[Dict[str, Any]]) -> Tuple[Tuple[str, str], ...]:
    if not isinstance(options, dict):
        return ()
    # Only options that can change the effective window/route are fingerprinted.
    relevant = (
        "beta", "anthropic_beta", "context_1m", "max_tokens", "tenant",
        *_ACCOUNT_BINDING_FIELDS,
    )
    return tuple(sorted((k, str(options[k])) for k in relevant if k in options))


def _fingerprint_endpoint(base_url: Any, provider: Any) -> str:
    """OpenRouter uses the SDK's API namespace; others keep their shipped key."""
    text = str(base_url or "").strip()
    if not text or str(provider or "").strip().lower() != "openrouter":
        return text.rstrip("/").lower()
    from ouroboros.openrouter_attribution import INVALID_OPENROUTER_API_BASE, normalized_openrouter_api_base

    endpoint = normalized_openrouter_api_base(text)
    # Remove only the SDK's final separator from the hash to keep existing single-separator keys.
    return endpoint.removesuffix("/") if endpoint else INVALID_OPENROUTER_API_BASE


def _ack_names_endpoint(ack: Any, provider: Any, base_url: Any) -> bool:
    """Whether a window confirmation was written for this endpoint (its record keeps the URL it named).

    An older OpenRouter key folded path case, so a record under this key may name another gateway: no proof here."""
    route = ack.get("route") if isinstance(ack, dict) else None
    stored = route.get("base_url") if isinstance(route, dict) else None
    if str(provider or "").strip().lower() == "openrouter":
        from ouroboros.openrouter_attribution import INVALID_OPENROUTER_API_BASE, openrouter_capability_base_url

        endpoint = openrouter_capability_base_url(base_url) if base_url else ""
        saved = openrouter_capability_base_url(stored) if stored else stored
        return isinstance(stored, str) and endpoint != INVALID_OPENROUTER_API_BASE and saved == endpoint
    return stored is None or _fingerprint_endpoint(stored, provider) == _fingerprint_endpoint(base_url, provider)


def route_fingerprint(
    *,
    provider: str,
    base_url: str = "",
    model: str = "",
    headers: Optional[Dict[str, Any]] = None,
    options: Optional[Dict[str, Any]] = None,
) -> str:
    """Stable, NON-generic fingerprint of an exact route. Any change to provider,
    base_url, model, beta/headers, or relevant options yields a new fingerprint —
    so an owner-ack can never silently outlive the configuration it approved."""
    return _route_hash(provider, _fingerprint_endpoint(base_url, provider), model, headers, options)


def _route_hash(provider, endpoint, model, headers, options) -> str:
    payload = json.dumps({
        "provider": str(provider or "").strip().lower(),
        "base_url": endpoint,
        "model": str(model or "").strip(),
        "headers": _canonical_headers(headers),
        "options": _canonical_options(options),
    }, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _engine_route(model_id: Any) -> bool:
    """A Claudexor engine route, on the owned engine or a named remote one, read as its send resolves it."""
    from ouroboros.provider_models import parse_model_route

    return parse_model_route(model_id, use_local=False).kind == "claudexor"


def model_account_options(model: str, *, role: str = "", settings: Any = None,
                          credential_profile_id: Optional[str] = None,
                          model_route: Any = None) -> Dict[str, Any]:
    """Exact account identity shared by Main and reviewer capacity readers.

    A catalog's advertised account and an operation's observed account use the
    same shape. Accept a carried identity only when source, model and pin match;
    a profile name alone never supplies the missing account fingerprint.
    """
    from ouroboros.claudexor_model_source import SOURCE_ID
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option
    from ouroboros.provider_models import parse_claudexor_model, parse_model_route

    if not parse_model_route(model, use_local=False).valid:  # a typed refusal, never a crash of the reader
        from ouroboros.llm_attempt import ConnectionUnavailable

        raise ConnectionUnavailable(str(model)[:120], "invalid")
    source, native_model = parse_claudexor_model(model)
    pin = (credential_profile_id if credential_profile_id is not None else
           model_role_option(MODEL_ACCOUNTS_KEY, role, settings=settings, model=model, use_local=False))
    options = {"source_id": source, "credential_profile_id": str(pin or "")}
    observed = model_route if isinstance(model_route, dict) else {}
    profile = observed.get("credentialProfileId") if observed.get("source") == source else ""
    if profile and (not pin or profile == pin):
        if observed.get("accountFingerprint") and observed.get("model") == native_model:
            options.update(credential_profile_id=profile, account_fingerprint=observed["accountFingerprint"])
        elif source == SOURCE_ID:  # it names no account: whose catalog row to read, and no identity
            options["credential_profile_id"] = profile
    return options


def evidence_model_route(evidence: Any, model: str) -> Dict[str, str]:
    """The receipt-shaped route a Claudexor plan carries: the evidence's account and the native model."""
    return {"source": str(getattr(evidence, "source_id", "") or ""), "model": str(model).partition("=")[2],
            "credentialProfileId": str(getattr(evidence, "credential_profile_id", "") or ""),
            "accountFingerprint": str(getattr(evidence, "account_fingerprint", "") or "")}


def carried_model_route(plan: Any, model: str) -> Dict[str, str]:
    """The route ``plan`` observed, carried to a send of ``model`` only on the engine it was observed on (as
    ``llm_substitution.plan_account`` names it for a send): a move to another engine asks that
    engine for its own (``{}``). A rebind holding an explicit receipt passes that instead and never asks here."""
    from ouroboros.provider_models import claudexor_engine

    planned, sent = (claudexor_engine(route, use_local=False) for route in (getattr(plan, "model", ""), model))
    return getattr(plan, "model_route", {}) if planned == sent else {}


# --- Persistence ---------------------------------------------------------------

def canonical_evidence_root() -> pathlib.Path:
    """The ONE observation store's root (host data dir, never a child drive).

    Density witnesses are written at settlement through the usage-accounting
    fallback root (`usage_ledger._drive_root(None)`); readers must resolve the
    same root, or a forked/child task with its own empty drive would read
    cold 1.0 forever while its own sends teach the canonical store.
    """
    from ouroboros.usage_ledger import _drive_root

    return _drive_root(None)


def _store_path(drive_root: Any) -> pathlib.Path:
    return pathlib.Path(drive_root) / "state" / "capability_evidence.json"


def _load(drive_root: Any) -> Dict[str, Any]:  # one not read stops the write (``OSError``); a damaged one starts anew
    data = read_json_strict(_store_path(drive_root), anew=True) or {}
    # Preserve legacy model-global effort and rejected-parameter rows; request_wire_recovery owns adaptation now.
    for kind in ("probes", "owner_acks", "effort_ceilings", "effort_floors", "rejected_params", "token_density", "image_input"):
        data.setdefault(kind, {})
    return data


def _read(drive_root: Any) -> Dict[str, Any]:
    """The store as readers share it: one parse per file identity (``json_snapshot``), never
    mutated; a writer's ``_load`` takes its own fresh copy inside ``_store_transaction``."""
    return json_snapshot(_store_path(drive_root)) or {}


def _save(drive_root: Any, data: Dict[str, Any]) -> bool:
    path = _store_path(drive_root)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, data)  # atomic rename — never a torn/partial file
        return True
    except OSError:
        return False


@contextmanager
def _store_transaction(drive_root: Any) -> Iterator[None]:
    """Serialize load→mutate→save (atomic rename alone cannot prevent lost updates).

    The process RLock precedes the bounded JSON sidecar, shared with ``update_json_locked``.
    Same-store nesting times out on the sidecar. Network stays outside; on timeout
    best-effort writers skip the write, owner operations report the failure."""
    with _STORE_LOCK, json_update_lock(_store_path(drive_root), timeout_sec=_STORE_LOCK_WAIT_SEC):
        yield


def _store_evidence(drive_root: Any, kind: str, fp: str, value: Dict[str, Any], *, previous=...) -> bool:
    """One ``_store_transaction`` writing one evidence entry of namespace ``kind``.

    It re-reads the CURRENT file inside the transaction, so no writer in any process saves a
    stale snapshot over another's record; the network read runs OUTSIDE it. An entry the store
    already holds is not written again. Later facts win; subscription probes reduce the window
    and account binding separately. Returns whether the entry is stored and never
    raises: a write that fails or finds the store busy leaves the previous file as it was,
    including an older record of this key. The measured window counts a write (``evidence_writes``)."""
    from ouroboros.context_timing import counted

    if (_read(drive_root).get(kind) or {}).get(fp) == value:
        return True
    try:
        with _store_transaction(drive_root):
            data = _load(drive_root)
            held = data.get(kind, {}).get(fp)
            if held == value:
                return True
            if previous is not ... and held != previous:
                return False
            if kind == "probes" and value.get("provider") == "claudexor":
                value = _merge_catalog_probe(held, value)
                if held == value:
                    return True
            elif not _physical_statement(value) and _later_statement(held, value):
                return False
            _drop_expired_probes(data)
            data.setdefault(kind, {})[fp] = value
            counted("evidence_writes", key=(kind, fp))
            return _save(drive_root, data)
    except Exception:
        log.debug("capability evidence store failed (%s)", kind, exc_info=True)
        return False


def _drop_expired_probes(data: Dict[str, Any]) -> None:
    """Write-side expiry for ``probes`` (CPL4-C8); other namespaces own their lifetimes, owner acks never expire.

    Negative rows cease throttling at ``_FAILED_TTL_SEC``. A binding lasts ``_CONFIRMED_TTL_SEC`` from its own
    date, even beside an expired window or a failed read: it can still displace another account behind the pin.
    Confirmed rows outlive their read TTL as stale outage evidence; after unified GC retention the route must
    establish evidence anew. An unreadable timestamp or unknown status never authorizes deletion.
    """
    from ouroboros.retention import get_gc_retention_days

    probes = data.get("probes")
    if not isinstance(probes, dict):
        return
    confirmed_max_age_sec = get_gc_retention_days() * 86400.0
    for fp in list(probes):
        record = probes.get(fp)
        if not isinstance(record, dict):
            continue
        if parse_deadline_ts(str(record.get("ts") or "")) is None:
            continue  # unreadable timestamp: fail-closed, keep
        age = _probe_age(record)
        status = str(record.get("status") or "")
        expiry = confirmed_max_age_sec if status == STATUS_CONFIRMED else _FAILED_TTL_SEC
        if status in (STATUS_CONFIRMED, STATUS_FAILED, STATUS_UNPROBEABLE) and age > expiry and _age_seconds(
                (_observation(record) or {}).get("observed_at", "")) > _CONFIRMED_TTL_SEC:
            probes.pop(fp, None)


def _later_statement(held: Any, value: Dict[str, Any]) -> bool:
    """``held`` states an observation dated after ``value``'s: an answer read earlier never replaces it (two reads
    finishing out of order). A failed attempt states nothing: a ``failed`` probe, or an output limit a failed read wrote
    (named by its source, as rows written before this rule are too); an unreadable date or one from the future decides
    nothing."""
    from ouroboros.response_limits import FAILED_READ

    if not isinstance(held, dict) or held.get("status") == STATUS_FAILED or str(held.get("source") or "").endswith(FAILED_READ):
        return False
    dates = [parse_deadline_ts(str(row.get("ts") or row.get("observed_at") or "")) for row in (held, value)]
    return None not in dates and dates[1] < dates[0] <= utc_now()


def _age_seconds(ts: str) -> float:
    """Seconds since ``ts``; infinite for an unreadable date and for one later than now: a date from the future
    proves no freshness (every TTL reads it as expired, and the write seam's expiry drops such a probe)."""
    parsed = parse_deadline_ts(ts)
    age = (utc_now() - parsed).total_seconds() if parsed is not None else -1.0
    return age if age >= 0 else float("inf")


def _probe_age(row: Dict[str, Any]) -> float:
    if _physical_statement(row):
        parsed = parse_deadline_ts(str(row.get("ts") or ""))
        return max(0.0, (utc_now() - parsed).total_seconds()) if parsed else float("inf")
    return _age_seconds(str(row.get("ts") or ""))


def stamp_receipt(evidence, *, instance_id=""):
    """New transport receipt, not a new claim: publication coalesces equal claims."""
    from uuid import uuid4
    if evidence.window_tokens > 0 and _physical_statement(evidence.to_json()):
        evidence.window_read_id = uuid4().hex
        evidence.window_instance_id = instance_id
        evidence.stale = _probe_age(evidence.to_json()) > _CONFIRMED_TTL_SEC
    return evidence


# --- Measured tokenizer density -------------------------------------------------
# Serving-tokenizer buckets; normalized model labels are legacy diagnostics.
# Reducers choose retained pairs, never an independently refreshed scalar.

# 90 days: a model's tokenizer does not drift week to week, and an install that
# idles past the TTL would otherwise fall back to the cold floor and refuse the
# packed deep self-review it could assemble warm (owner decision R60/R61).
_TOKEN_DENSITY_TTL_SEC = 90 * 24 * 3600.0
_TOKEN_DENSITY_FRESH_SEC = 6 * 3600.0
_TOKEN_DENSITY_MAX_PAIRS = 5
_TOKEN_DENSITY_DRIFT_TOLERANCE = 0.05
_TOKEN_DENSITY_MIN_CHARS = 20_000
_TOKEN_DENSITY_SANE_RANGE = (0.5, 4.0)

# The witness basis the MAIN fit resolver calibrates on: the fit estimator's own
# count of the payload (images at the billing proxy, a top-level ``system``
# counted as a leading system message). Renamed from "bounded_proxy" when the
# ``system`` count joined the basis: the no-drift suppression below keeps an old
# witness alive for its freshness window, so old rows are ignored instead of
# mixed (a cold 1.0 until the first settled call). Money's raw estimate keeps
# "raw"; this is the witness ``basis`` string, never the physical context's
# ``measurement_basis`` literals.
MAIN_DENSITY_BASIS = "bounded_proxy_v2"

# Review cold floor from the measured code-heavy pack; Main never consumes it.
COLD_START_TOKEN_DENSITY = 1.65
MEASURED_DENSITY_SAFETY_FACTOR = 1.05

_DENSITY_MEMO: Dict[str, Tuple[float, str, int]] = {}


def _density_observation_seq(pair: Dict[str, Any]) -> int:
    """Persisted insertion order for witnesses that share one clock tick."""
    try:
        return max(0, int(pair.get("observation_seq") or 0))
    except (TypeError, ValueError):
        return 0


def _density_recency_key(pair: Dict[str, Any]) -> Tuple[float, int]:
    """Chronological key without letting the tie-breaker refresh witness TTL."""
    observed = parse_deadline_ts(pair.get("observed_at"))
    epoch = observed.timestamp() if observed is not None else float("-inf")
    return epoch, _density_observation_seq(pair)


def _density_of(prompt_chars: Any, prompt_tokens: Any) -> float:
    """Real tokens per chars/4 estimated token, or 0.0 when not measurable."""
    try:
        chars = int(prompt_chars or 0)
        tokens = int(prompt_tokens or 0)
    except (TypeError, ValueError):
        return 0.0
    if chars < _TOKEN_DENSITY_MIN_CHARS or tokens <= 0:
        return 0.0
    density = tokens / max(1.0, chars / 4.0)
    low, high = _TOKEN_DENSITY_SANE_RANGE
    return density if low <= density <= high else 0.0


def record_token_density(
    drive_root: Any,
    fingerprint: str,
    *,
    prompt_chars: Any,
    prompt_tokens: Any,
    source: str = "dispatch_usage",
    route_fp: str = "",
    basis: str = "raw",
    view_kind: str = "",
    local_start: Optional[Dict[str, Any]] = None,
    tokenizer: Optional[str] = None,
) -> None:
    """Keep a timestamped witness, best-effort. Production keys its bucket by tokenizer, not label.

    An empty tokenizer key teaches nothing. Basis separates raw and bounded counts; ``local_start``
    adds digests and section prices, so stable density alone cannot throttle its write."""
    fp = str((fingerprint if tokenizer is None else tokenizer) or "").strip()
    route = str(route_fp or "").strip()
    density = _density_of(prompt_chars, prompt_tokens)
    if not fp or density <= 0:
        return
    # ``basis`` is part of the witness identity end-to-end: the main resolver
    # accepts only MAIN_DENSITY_BASIS rows, so a fresh row of another basis at
    # the same numeric density must not throttle the FIRST witness as "no drift" —
    # that left the resolver cold for the whole freshness window on an
    # upgraded store (final-lane finding, probe-reproduced).
    carried = bool(local_start)
    memo_key = f"{drive_root}\0{fp}\0{route}\0{basis}\0{view_kind}\0{carried}"
    memo = _DENSITY_MEMO.get(memo_key)
    if (
        not carried and memo and _age_seconds(memo[1]) < _TOKEN_DENSITY_FRESH_SEC
        and abs(density - memo[0]) <= _TOKEN_DENSITY_DRIFT_TOLERANCE * memo[0]
        and int(prompt_chars) / 2 <= memo[2] <= int(prompt_chars) * 2
    ):
        return
    try:
        with _store_transaction(drive_root):
            data = _load(drive_root)
            store = data.setdefault("token_density", {})
            entry = store.get(fp) or {}
            pairs = [
                pair for pair in (entry.get("pairs") or [])
                if isinstance(pair, dict)
                and _age_seconds(str(pair.get("observed_at") or "")) < _TOKEN_DENSITY_TTL_SEC
                and _density_of(pair.get("prompt_chars"), pair.get("prompt_tokens")) > 0
            ]
            route_pairs = [
                pair for pair in pairs
                if str(pair.get("route_fp") or "") == route
                and str(pair.get("basis") or "raw") == str(basis or "raw")
                and str(pair.get("view_kind") or "") == view_kind
            ]
            newest = max(
                enumerate(route_pairs),
                key=lambda item: (*_density_recency_key(item[1]), item[0]),
                default=(0, None),
            )[1]
            known = _density_of(
                (newest or {}).get("prompt_chars"), (newest or {}).get("prompt_tokens"),
            )
            if (
                newest is not None
                and _age_seconds(str(newest.get("observed_at") or "")) < _TOKEN_DENSITY_FRESH_SEC
                and abs(density - known) <= _TOKEN_DENSITY_DRIFT_TOLERANCE * known
                and int(prompt_chars) / 2 <= int(newest["prompt_chars"]) <= int(prompt_chars) * 2
                and (not carried or local_start == newest.get("local_start"))
            ):
                _DENSITY_MEMO[memo_key] = (known, str(newest.get("observed_at") or ""), int(newest["prompt_chars"]))
                return
            observed_at = utc_now_iso()
            observation_seq = max(
                (_density_observation_seq(pair) for pair in pairs), default=0,
            ) + 1
            pairs.append({
                "prompt_chars": int(prompt_chars or 0),
                "prompt_tokens": int(prompt_tokens or 0),
                "observed_at": observed_at,
                "observation_seq": observation_seq,
                "source": str(source or "dispatch_usage"),
                "route_fp": route,
                "basis": str(basis or "raw"),
                "view_kind": view_kind,
                **({"local_start": dict(local_start)} if carried else {}),
            })
            other_views = [pair for pair in pairs if str(pair.get("view_kind") or "") != view_kind]
            indexed_pairs = list(enumerate(pair for pair in pairs if str(pair.get("view_kind") or "") == view_kind))
            densest_index, densest = max(
                indexed_pairs,
                key=lambda item: (
                    _density_of(item[1].get("prompt_chars"), item[1].get("prompt_tokens")),
                    *_density_recency_key(item[1]),
                    item[0],
                ),
            )
            newest_rest = [
                pair
                for index, pair in sorted(
                    indexed_pairs,
                    key=lambda item: (*_density_recency_key(item[1]), item[0]),
                    reverse=True,
                )
                if index != densest_index
            ][:_TOKEN_DENSITY_MAX_PAIRS - 1]
            if tokenizer:
                from ouroboros.density_identity import PREFIX
                for expired in [k for k, v in store.items() if k.startswith(PREFIX) and isinstance(v, dict)
                                and _age_seconds(v.get("latest", "")) >= _TOKEN_DENSITY_TTL_SEC]:
                    del store[expired]  # obsolete launch buckets otherwise grow with restarts
            store[fp] = {"pairs": [*other_views, densest, *newest_rest], **({"latest": observed_at} if tokenizer else {})}
            if _save(drive_root, data):
                _DENSITY_MEMO[memo_key] = (density, observed_at, int(prompt_chars))
    except Exception:
        log.debug("record_token_density failed", exc_info=True)


def get_token_density(drive_root: Any, fingerprint: str) -> float:
    """Densest fresh raw witness for a model identity, else 0.0."""
    fp = str(fingerprint or "").strip()
    if not fp:
        return 0.0
    try:
        return max((ratio for _, ratio in _fresh_density_pairs(_read(drive_root).get("token_density", {}) or {}, fp)),
                   default=0.0)
    except Exception:
        return 0.0


def _normalized_density_model(model_id: str) -> str:
    try:
        from ouroboros.provider_models import normalize_model_identity
        return normalize_model_identity(str(model_id or ""))
    except Exception:
        return str(model_id or "").strip()


def _fresh_density_pairs(
    store: Dict[str, Any], model_id: str = "", *, basis: str = "",
) -> List[Tuple[Dict[str, Any], float]]:
    # Main requires the bounded-image basis; raw base64 rows underprice a fit. Review allows both text-heavy bases.
    entries = [store.get(model_id) or {}] if model_id else list(store.values())
    return [
        (pair, density)
        for entry in entries if isinstance(entry, dict)
        for pair in (entry.get("pairs") or []) if isinstance(pair, dict)
        if _age_seconds(str(pair.get("observed_at") or "")) < _TOKEN_DENSITY_TTL_SEC
        and (not basis or str(pair.get("basis") or "") == basis)
        for density in [_density_of(pair.get("prompt_chars"), pair.get("prompt_tokens"))]
        if density > 0
    ]


_SUBAGENT_TREE_VIEWS = frozenset({"child", "nanny"})


def _density_views(view_kind):
    return (view_kind, "owner_turn") if view_kind in _SUBAGENT_TREE_VIEWS else (view_kind,)


def _comparable(row, size):
    return size is None or 2 * size <= int(row["prompt_chars"]) <= 8 * size


def main_density_witnesses(store, route_fp, model_id, view_kind, *, tokenizer=None):
    """Read the bound tokenizer's view pairs once. ``None`` keeps the legacy diagnostic reader."""
    if tokenizer == "":
        return [], []
    from ouroboros.density_identity import PREFIX

    route = str(route_fp or "").strip()
    views = _density_views(view_kind)
    pairs = [item for item in _fresh_density_pairs(store, tokenizer or "", basis=MAIN_DENSITY_BASIS)
             if item[0].get("route_fp") and str(item[0].get("view_kind") or "") in views]
    shared = tokenizer.startswith((f"{PREFIX}owned:", f"{PREFIX}claudexor:")) if tokenizer else _engine_route(model_id)
    same_model = (pairs if tokenizer else [item for item in _fresh_density_pairs(
        store, _normalized_density_model(model_id), basis=MAIN_DENSITY_BASIS)
        if item[0].get("route_fp") and str(item[0].get("view_kind") or "") in views]) if shared else []
    return [item for item in pairs if item[0]["route_fp"] == route], same_model


def _recency(item):
    return (*_density_recency_key(item[1][0]), item[0])


def lowest_main_token_density(drive_root: Any, route_fp: str, model_id: str, *, view_kind: str,
                              tokenizer: Optional[str] = None) -> Optional[float]:
    """Lowest fresh witness of this route/view (plus ``owner_turn`` for child/nanny) capped at 1.0; ``None`` if unreadable.
    Lower bound of ``resolve_main_token_density`` for ``context_start_bound``."""
    try:
        store = (json_snapshot(_store_path(drive_root), strict=True) or {}).get("token_density", {}) or {}
        witnesses = main_density_witnesses(store, route_fp, model_id, view_kind, tokenizer=tokenizer)
    except Exception:
        log.debug("Density witnesses unreadable; no lower bound", exc_info=True)
        return None
    return min([1.0, *(density for pairs in witnesses for _pair, density in pairs)])


def resolve_main_token_density(drive_root: Any, route_fp: str, model_id: str, *, estimate_tokens: Optional[int] = None,
                               view_kind: str = "", tokenizer: Optional[str] = None, witnesses=None) -> Tuple[float, str]:
    """Newest comparable witness (0.5x..2x raw input) of this exact route/view, else cold estimate.
    ``owner_turn``/``own_wake``/``focus`` stay isolated (THESIS I-8); ``child``/``nanny`` fall back only to ``owner_turn``."""
    try:
        if witnesses is None:
            store = (_read(drive_root).get("token_density") or {}) if tokenizer != "" else {}
            witnesses = main_density_witnesses(store, route_fp, model_id, view_kind, tokenizer=tokenizer)
        for pairs, basis in zip(witnesses, ("fresh_route_usage", "fresh_model_usage")):
            for view in _density_views(view_kind):
                newest = max(((i, (row, ratio)) for i, (row, ratio) in enumerate(pairs)
                              if str(row.get("view_kind") or "") == view and _comparable(row, estimate_tokens)),
                             key=_recency, default=None)
                if newest is not None:
                    return newest[1][1], basis
    except Exception:
        pass
    from ouroboros.density_identity import cold_density
    return cold_density(model_id), "cold_estimate"


def comparable_main_density_witnesses(
    drive_root: Any, route_fp: str, model_id: str, view_kind: str, *, estimate_tokens: Optional[int] = None,
    calibration: str = "",
) -> List[Dict[str, Any]]:
    """The exact route/view's whole comparable density witnesses, newest first, without role or model fallback."""
    try:
        store = _read(drive_root).get("token_density", {}) or {}
        route, _ = main_density_witnesses(store, route_fp, model_id, view_kind)
        return [row for _, (row, _) in sorted(enumerate(route), key=_recency, reverse=True)
                if str(row.get("view_kind") or "") == view_kind and _comparable(row, estimate_tokens)
                and (not calibration or (row.get("local_start") or {}).get("calibration") == calibration)]
    except Exception:
        return []


def resolve_review_token_density(drive_root: Any, model_id: str, *, tokenizer: Optional[str] = None) -> Tuple[float, str]:
    """Densest fresh comparable witness, even below the cold floor (#284); otherwise stay cold.

    ``None`` reads history for diagnostics. Production passes a bound key or ``""`` for no witness."""
    key = _normalized_density_model(model_id) if tokenizer is None else tokenizer
    if key:
        try:
            exact = _fresh_density_pairs(_read(drive_root).get("token_density", {}) or {}, key)
            if exact:
                return max(item[1] for item in exact) * MEASURED_DENSITY_SAFETY_FACTOR, "measured"
        except Exception:
            pass
    return COLD_START_TOKEN_DENSITY, "cold_conservative"


def resolve_token_density(drive_root: Any, model_id: str) -> Tuple[float, str]:
    """Compatibility alias for the conservative review reducer."""
    return resolve_review_token_density(drive_root, model_id)


# --- Owner acknowledgement (asserted) -----------------------------------------


def _openrouter_window_key(fp):
    # The old lowercase key can still belong to another path; never write over it.
    return f"openrouter-window:{fp}"


def _openrouter_window_base(base_url):
    from ouroboros.openrouter_attribution import openrouter_capability_base_url

    return openrouter_capability_base_url(base_url) if base_url else ""


def _window_ack_rows(acks, fp, *, provider="", base_url="", model="", headers=None, options=None):
    """Matching keys only; no store scan. An old hash is a lookup hint, not proof."""
    if not acks:
        return
    if provider.strip().lower() != "openrouter":
        ack = acks.get(fp)
        route = ack.get("route") if isinstance(ack, dict) else None
        if not provider and isinstance(route, dict) and str(route.get("provider") or "").strip().lower() == "openrouter":
            return
        if isinstance(ack, dict) and (not provider or _ack_names_endpoint(ack, provider, base_url)):
            yield fp, ack
        return

    from urllib.parse import urlsplit

    from ouroboros.openrouter_attribution import PUBLIC_OPENROUTER_BASE_URL

    endpoint = _openrouter_window_base(base_url)
    canonical = _route_hash(provider, _fingerprint_endpoint(endpoint, provider), model, headers, options)
    identity = (provider.strip().lower(), model.strip(), list(map(list, _canonical_headers(headers))),
                list(map(list, _canonical_options(options))))

    def keys():
        yield _openrouter_window_key(canonical)
        # The prior writer stored the declared URL; httpx joins the same path and omits :80/:443.
        url = urlsplit(endpoint or PUBLIC_OPENROUTER_BASE_URL)
        default_ports = {"http": 80, "https": 443}
        raw = url.geturl().rstrip("/")
        with_port = (url._replace(netloc=f"{url.netloc}:{default_ports[url.scheme]}").geturl().rstrip("/")
                     if url.scheme in default_ports and url.port is None else raw)
        yield from dict.fromkeys((fp, canonical, *(_route_hash(provider, spelling.lower(), model, headers, options)
                                                  for spelling in (raw, with_port))))

    for key in keys():
        ack = acks.get(key)
        if not _ack_names_endpoint(ack, provider, base_url):
            continue
        route = ack["route"]
        if (str(route.get("provider") or "").strip().lower(), str(route.get("model") or "").strip(),
            route.get("headers"), route.get("options")) == identity:
            yield key, ack


def stored_window_ack(data, fp, *, provider="", base_url="", model="", headers=None, options=None):
    rows = _window_ack_rows(data.get("owner_acks", {}), fp, provider=provider, base_url=base_url,
                            model=model, headers=headers, options=options)
    key, ack = next(rows, ("", None))
    if ack and provider.strip().lower() == "openrouter" and not key.startswith("openrouter-window:"):
        # An endpoint could have several old spellings: prefer its most recent recorded confirmation.
        return max((ack, *(row for _, row in rows)), key=lambda row: str(row.get("ts") or ""))
    return ack


def record_owner_ack(
    drive_root: Any,
    *,
    provider: str,
    base_url: str = "",
    model: str = "",
    window_tokens: int,
    owner: str = "owner",
    headers: Optional[Dict[str, Any]] = None,
    options: Optional[Dict[str, Any]] = None,
    note: str = "",
    expected_route_fp: str = "",
) -> Dict[str, Any]:
    """Persist a route-fingerprinted owner acknowledgement of a context window.

    Returns the record only once it is saved; a busy or unwritable store raises ``OSError``."""
    fp = route_fingerprint(provider=provider, base_url=base_url, model=model, headers=headers, options=options)
    if expected_route_fp and expected_route_fp != fp:
        raise ValueError("Capability acknowledgement route fingerprint mismatch")
    binding_evidence = None
    if provider == "claudexor":
        if not isinstance(options, dict) or not all(options.get(key) for key in (
            "source_id", "credential_profile_id", "account_fingerprint",
        )):
            raise ValueError("Subscription capability acknowledgement requires an exact account binding")
        binding_evidence = _claudexor_metadata_evidence(model, base_url, headers, options, evidence_root=drive_root)
        if binding_evidence.stale or not binding_evidence.provenance or binding_evidence.route_fp != fp:
            raise ValueError("Subscription account binding is not current; refresh the selected route")
    record = {
        "route_fp": fp,
        "window_tokens": int(window_tokens or 0),
        "owner": str(owner or "owner"),
        "ts": utc_now_iso(),
        "note": str(note or ""),
        "route": {
            "provider": str(provider or ""),
            "base_url": str(base_url or ""),
            "model": str(model or ""),
            "headers": list(_canonical_headers(headers)),
            "options": list(_canonical_options(options)),
        },
    }
    if binding_evidence is not None:
        record["binding_evidence"] = binding_evidence.to_json()
    key = _openrouter_window_key(route_fingerprint(provider=provider, base_url=_openrouter_window_base(base_url),
        model=model, headers=headers, options=options)) if provider.strip().lower() == "openrouter" else fp
    if not _store_evidence(drive_root, "owner_acks", key, record):
        raise OSError("Could not persist the capability acknowledgement")
    return record


def retired_owner_ack(record: Any) -> bool:
    """Retire only the fixed 1M acknowledgements from the removed dialogs."""
    return isinstance(record, dict) and record.get("window_tokens") == 1_000_000 and record.get("note") in {
        "owner-confirmed via settings save", "owner-confirmed via context-mode toggle",
        "owner-confirmed scope reviewer window",
    }


def list_owner_acks(drive_root: Any) -> List[Dict[str, Any]]:
    return [{**row, "retired": retired_owner_ack(row)} for row in _read(drive_root).get("owner_acks", {}).values()]


def revoke_owner_ack(drive_root: Any, route_fp: str, **route) -> bool:
    """Remove matching spellings of one route. OpenRouter requires its route fields, not just a legacy hash."""
    with _store_transaction(drive_root):
        data = _load(drive_root)
        acks = data.get("owner_acks", {})
        keys = [key for key, _ in _window_ack_rows(acks, route_fp, **route)]
        if keys:
            for key in keys:
                del acks[key]
            if not _save(drive_root, data):
                raise OSError("Could not persist the capability acknowledgement removal")
            return True
    return False


# --- Probing (opportunistic, cached) ------------------------------------------

def record_route_facts(drive_root, *, provider, model, base_url, facts):
    """Publish the selected catalog's dated conversation bound, independent of acceptance.

    A catalog can withdraw a window by declaring it unknown. Its labelled facts
    stay beside the ordinary capability record; accepted input never raises W.
    """
    fp = route_fingerprint(provider=provider, model=model, base_url=base_url)
    evidence = CapabilityEvidence(
        window_tokens=facts.conversation_window_tokens or 0,
        status=STATUS_CONFIRMED if facts.conversation_window_tokens is not None else STATUS_UNPROBEABLE,
        source="route_catalog", route_fp=fp, model=model, provider=provider,
        ts=utc_now_iso(), detail=facts.source, route_facts=asdict(facts))
    _store_evidence(drive_root, "probes", fp, evidence.to_json())
    return evidence


def _cached_evidence(record: Dict[str, Any], fp: str, model: str, provider: str,
                     *, stale: bool = False, detail: str = "") -> CapabilityEvidence:
    """Keep account provenance attached on every cached/stale projection."""
    return CapabilityEvidence(
        window_tokens=int(record.get("window_tokens") or 0),
        status=str(record.get("status") or STATUS_UNPROBEABLE),
        source=str(record.get("source") or SOURCE_NONE), route_fp=fp,
        model=model, provider=provider, ts=str(record.get("ts") or ""),
        detail=detail or str(record.get("detail") or ""), stale=stale,
        source_id=str(record.get("source_id") or ""),
        credential_profile_id=str(record.get("credential_profile_id") or ""),
        account_fingerprint=str(record.get("account_fingerprint") or ""),
        provenance=str(record.get("provenance") or ""),
        route_facts=dict(record.get("route_facts") or {}),
        window_kind=str(record.get("window_kind") or "total"),
        window_read_id=str(record.get("window_read_id") or ""),
        window_instance_id=str(record.get("window_instance_id") or ""),
        window_sequence=int(record.get("window_sequence") or 0),
        window_sequence_route=str(record.get("window_sequence_route") or ""),
    )


def _claudexor_metadata_evidence(model: str, base_url: str, headers: Any,
                                options: Any, *, evidence_root=None, record: bool = True, for_dispatch: bool = False) -> CapabilityEvidence:
    """Resolve advertised capacity on the catalog's actual account, never CLI policy.

    Auto discovery may select an account, but does not pin the subsequent operation.
    The caller carries this binding as advertised preparation evidence and rebinds
    on the operation's actual route before its next call. A profile name without
    an account fingerprint cannot reuse a prior account's cached capacity. The same
    read's output maximum is returned beside it and stored unless ``record`` is off.
    """
    from ouroboros.claudexor_model_source import replied_row
    from ouroboros.context_timing import counted
    from ouroboros.llm import LLMClient
    from ouroboros.provider_models import claudexor_engine_kwargs, parse_claudexor_model
    from ouroboros.response_limits import metadata_limit, positive_limit, record_metadata_limit

    source, native_model = parse_claudexor_model(model)
    options = dict(options or {})
    requested_profile = str(options.get("credential_profile_id") or "")
    counted("catalog_calls", key=(source, requested_profile, native_model))
    catalog = LLMClient.claudexor_model_catalog(source, requested_profile or None,
        requested_model=native_model, **claudexor_engine_kwargs(model), **({"for_dispatch": True} if for_dispatch else {}))
    profile = str(catalog.get("credentialProfileId") or "")
    fingerprint = str(catalog.get("accountFingerprint") or "")
    provenance = str(catalog.get("provenance") or "")
    matches = [item for item in catalog.get("models", []) if isinstance(item, dict) and item.get("id") == native_model]
    replied = None if fingerprint else replied_row(source, matches)
    matches = [replied] if replied else matches  # its numbers and their date are one statement
    observed = str(replied["limitsObservation"]["observedAt"] if replied else catalog.get("observedAt") or "")
    if (
        catalog.get("source") != source
        or (options.get("source_id") and options["source_id"] != source)
        or (requested_profile and profile != requested_profile)
        or (options.get("account_fingerprint") and fingerprint != options["account_fingerprint"])
    ):
        raise ValueError("Claudexor model catalog account binding mismatch")
    options.update(source_id=source, credential_profile_id=profile, account_fingerprint=fingerprint)
    fp = route_fingerprint(provider="claudexor", model=model, base_url=base_url, headers=headers, options=options)
    bound = bool(profile and (fingerprint or replied) and provenance and parse_deadline_ts(observed))
    window = max((positive_limit(item.get(key)) for item in matches
                  for key in ("contextWindow", "maxContextWindow")), default=0) if bound else 0
    output = dict(provider="claudexor", model=model, base_url=base_url, options=options,
                  maximum=max((positive_limit(item.get("maxOutputTokens")) for item in matches), default=0) if bound else 0,
                  source="Claudexor model catalog maxOutputTokens", observed_at=observed)
    limit = record_metadata_limit(evidence_root or canonical_evidence_root(), **output) if record else metadata_limit(**output)
    return CapabilityEvidence(
        window, STATUS_CONFIRMED if window else STATUS_UNPROBEABLE,
        SOURCE_PROVIDER_METADATA, fp, model, "claudexor", ts=observed,
        detail=("stated in this sign-in's last reply" if replied else "advertised account capacity") if window else "account capacity unknown",
        stale=_age_seconds(observed) > _CONFIRMED_TTL_SEC,
        source_id=source, credential_profile_id=profile,
        account_fingerprint=fingerprint, provenance=provenance, response_limit=asdict(limit),
    )


def _retain_catalog_window(evidence: CapabilityEvidence, prior: Any) -> Tuple[CapabilityEvidence, str]:
    """An incomplete read can bind its account and state output without re-dating its window."""
    if (not evidence.window_tokens and not evidence.stale and evidence.provenance and isinstance(prior, dict)
            and prior.get("status") == STATUS_CONFIRMED and type(prior.get("window_tokens")) is int
            and prior["window_tokens"] > 0 and _age_seconds(str(prior.get("ts") or "")) <= _CONFIRMED_TTL_SEC
            and all(prior.get(key) and prior[key] == getattr(evidence, key) for key in _ACCOUNT_BINDING_FIELDS)):
        kept = _cached_evidence(prior, evidence.route_fp, evidence.model, evidence.provider)
        return replace(kept, response_limit=evidence.response_limit), ""
    return evidence, "answered"


def _openai_compatible_metadata_window(
    model: str, base_url: str, allow_fetch: bool, api_key: Optional[str] = None, *, provider: str = "", evidence_root=None,
) -> int:
    """Read through the server owner, binding the key and persistence root here, as a number that names its source."""
    if not allow_fetch or not str(base_url or "").strip() or not str(model or "").strip():
        return MetadataWindow(0)
    from ouroboros.server_window import read_metadata_window
    window, source = read_metadata_window(model, base_url, _route_api_key(model) if api_key is None else api_key,
                                          provider=provider, evidence_root=evidence_root or canonical_evidence_root())
    return MetadataWindow(window, source or SOURCE_PROVIDER_METADATA)


def _route_api_key(model: str) -> str:
    """The key of the connection ``model`` names, from the one resolver: never another
    connection's (a default key sent to a named endpoint), '' when the route cannot serve."""
    try:
        from ouroboros.llm_routing import resolve_target
        return str(resolve_target(model).get("api_key") or "")
    except Exception:
        return ""


def _uses_public_router_metadata(provider: str, model: str, base_url: str) -> bool:
    from ouroboros.openrouter_attribution import is_public_openrouter_api

    p = str(provider or "").strip().lower()
    return ("openrouter" in p or (not p and "/" in str(model or ""))) and (
        not base_url or is_public_openrouter_api(base_url))


def _provider_metadata_window(
    provider: str, model: str, base_url: str, allow_fetch: bool, api_key: Optional[str] = None
) -> Tuple[int, str]:
    """Provider window and its observation time; cached facts keep their original date."""
    p = str(provider or "").strip().lower()
    # OpenRouter publishes context_length in /models (one cached fetch).
    if _uses_public_router_metadata(provider, model, base_url):
        try:
            from ouroboros.llm import LLMClient
            from ouroboros.provider_models import parse_model_route
            # The catalog lists native ids; a route spelling (``openrouter[@name]::``) names the same model.
            native = parse_model_route(model, use_local=False).model
            window = LLMClient.openrouter_context_length(native, allow_fetch=allow_fetch)
            return int(window or 0), LLMClient._CONTEXT_LENGTH_OBSERVED_AT
        except Exception:
            return 0, ""
    # CW6: OpenAI-compatible /models probe (vLLM/Ollama/...) before falling to unprobeable.
    if p in {"openai-compatible", "minimax"}:
        window = _openai_compatible_metadata_window(model, base_url, allow_fetch, api_key=api_key, provider=p)
        source = getattr(window, "source", SOURCE_PROVIDER_METADATA)
        return (int(window), utc_now_iso(), source) if window else (0, "")
    # GigaChat's /models (aget_models) lists model ids but does NOT publish a per-model
    # context window, so a gigachat route stays unprobeable (owner-ack path) — no probe.
    return 0, ""


def _metadata_fetch_transport_failed(provider: str, model: str, base_url: str, allow_fetch: bool) -> bool:
    """True only when a metadata fetch was ATTEMPTED and failed at transport level
    (provider unreachable) — distinct from a route that simply has no metadata source.
    Only the OpenRouter /models fetch reports transport failure; the CW6 OpenAI-compatible
    probe instead fails closed to a 0 window (-> unprobeable -> owner-ack), so a flaky
    OpenAI-compatible endpoint reads as 'unknown', not as a hard connectivity error."""
    if not allow_fetch or not _uses_public_router_metadata(provider, model, base_url):
        return False
    try:
        from ouroboros.llm import LLMClient
        return bool(LLMClient.metadata_fetch_attempted_and_failed())
    except Exception:
        return False


def _probe_window(
    drive_root: Any,
    *,
    provider: str,
    model: str,
    base_url: str = "",
    headers: Optional[Dict[str, Any]] = None,
    options: Optional[Dict[str, Any]] = None,
    use_local: bool = False,
    allow_fetch: bool = True,
    force: bool = False,
    target: Optional[dict] = None,
    api_key: Optional[str] = None,
    serving_window: Optional[int] = None,
    catalog_window: Optional[CapabilityEvidence] = None, for_dispatch: bool = False, refresh_cached_quota: bool = False,
) -> Tuple[CapabilityEvidence, str]:
    """Resolve Capability Evidence for a route, using the cache unless ``force``; with the fact of this call's
    own metadata read: ``answered``, ``failed`` (the failure of the attempt, also when a prior record is kept), or
    ``""`` when nothing was read.

    Local capacity is read from the serving instance on every
    call. Remote routes use fresh cache -> provider metadata -> unprobeable.
    Network probing is skipped when allow_fetch=False (hot-path callers)."""
    fp = route_fingerprint(provider=provider, base_url=base_url, model=model, headers=headers, options=options)
    if catalog_window and not catalog_window.stale and catalog_window.route_fp == fp:
        prior = (_read(drive_root).get("probes") or {}).get(fp) if not catalog_window.window_tokens else None
        return _retain_catalog_window(catalog_window, prior)
    data = _read(drive_root)
    account_options = options if isinstance(options, dict) else {}
    subscription = provider == "claudexor" and not use_local
    account_bound = all(account_options.get(key) for key in _ACCOUNT_BINDING_FIELDS)

    if use_local or serving_window is not None:
        # The meter brings a physical MetadataWindow from its own bound read. Never publish or re-probe it here.
        window = _local_health_window(model) if serving_window is None else serving_window
        return stamp_receipt(CapabilityEvidence(
            int(window), STATUS_CONFIRMED if window > 0 else STATUS_UNPROBEABLE,
            getattr(window, "source", SOURCE_LOCAL_HEALTH) if window > 0 else SOURCE_NONE, fp, model, provider,
            density_scope=getattr(window, "density_scope", ""),
            ts=utc_now_iso(), detail="live serving window" if window > 0 else "serving window unknown",
        ), instance_id=getattr(window, "instance_id", "")), "answered" if window > 0 else ""

    from ouroboros.kimi_code import is_kimi_profile, metadata_cache_key
    from ouroboros.provider_models import parse_model_route
    from ouroboros.server_window import ollama_window_request, private_host, read_bound_metadata_window, read_metadata_window, read_ollama_window
    from ouroboros.llm_ollama import OllamaRouteUnsettledError, OllamaUpgradeRequired
    cache_key = metadata_cache_key(fp, target, model)
    try:
        native = ollama_window_request(provider, model, base_url, api_key=api_key, headers=headers,
                                       target=target, allow_fetch=allow_fetch, force=force, probes=data.get("probes"))
    except OllamaUpgradeRequired:
        raise
    except OllamaRouteUnsettledError as exc:
        return CapabilityEvidence(0, STATUS_FAILED, SOURCE_NONE, fp, model, provider, detail=str(exc)), "failed"
    if native is not None:
        from ouroboros.llm_ollama_policy import load_detail, native_target_key, planned_window, record_window
        cache_key = native_target_key(native[0])
        if native[1] and not allow_fetch:
            record = native[0].get("ollama_record") or {}
            maximum = (record.get("maximum") or 0) if _age_seconds(record.get("shown_at", "")) <= _CONFIRMED_TTL_SEC else 0
            return planned_window(native[1], min(native[1], maximum), fp, model, provider), ""
    cached = data.get("probes", {}).get(cache_key)
    detail = str((cached or {}).get("detail", ""))
    if (native is not None and not detail.startswith(load_detail())
            or native is None and detail.startswith("Ollama /api/")):
        cached = None  # Neither a legacy /show setting nor a pre-binding row is evidence of this runner.

    if subscription and not account_bound and str((cached or {}).get("status") or "") in _KNOWN_STATUS:
        # Model-only legacy evidence cannot certify any subscription account.
        cached = None
    # A quota refusal says nothing about capacity once this live read can consider credits.
    failure_facts = (cached or {}).get("route_facts")
    refresh_quota = (refresh_cached_quota and allow_fetch and for_dispatch and subscription and
        account_options.get("source_id") == "codex" and isinstance(failure_facts, dict) and
        failure_facts.get("catalog_quota_refused") is True and
        (route := parse_model_route(model, use_local=False)).kind == "claudexor" and route.valid and not route.connection)
    if cached and not (force or refresh_quota or (native and allow_fetch)):
        age = _probe_age(cached)
        ttl = _CONFIRMED_TTL_SEC if cached.get("status") == STATUS_CONFIRMED else _FAILED_TTL_SEC
        if age <= ttl:
            return _cached_evidence(cached, fp, model, provider), ""

    if not allow_fetch:
        # Hot path: never block on the network. Return the (possibly stale) cache
        # marked stale, else unprobeable — both retain unknown sizing evidence.
        if cached:
            return _cached_evidence(cached, fp, model, provider, stale=True,
                                    detail="stale (no fetch on hot path)"), ""
        return CapabilityEvidence(0, STATUS_UNPROBEABLE, SOURCE_NONE, fp, model, provider, detail="not probed"), ""

    if subscription:
        try:
            ev = _claudexor_metadata_evidence(model, base_url, headers, options, evidence_root=drive_root,
                                              **({"for_dispatch": True} if for_dispatch else {}))
        except Exception as exc:
            # Prior evidence may survive only on this exact account binding, as it was: the failed attempt is
            # this call's fact, never a new dated row. Catalog/auth failures never authorize a probe or fallback.
            if cached and str(cached.get("status") or "") in _KNOWN_STATUS:
                return _cached_evidence(cached, fp, model, provider, stale=True,
                                        detail="kept prior account evidence (catalog unavailable)"), "failed"
            from ouroboros.gateways.claudexor import ClaudexorUnavailable
            from ouroboros.model_wait import model_wait_reason

            quota_refused = isinstance(exc, ClaudexorUnavailable) and model_wait_reason(exc, caller_reason=False) == "quota"
            ev = CapabilityEvidence(0, STATUS_FAILED, SOURCE_NONE, fp, model, provider, ts=utc_now_iso(),
                                    detail=f"model catalog unavailable: {type(exc).__name__}",
                                    route_facts={"catalog_quota_refused": True} if quota_refused else {})
            _store_evidence(drive_root, "probes", fp, ev.to_json())
            return ev, "failed"
        _store_evidence(drive_root, "probes", ev.route_fp, ev.to_json())
        held = (_read(drive_root).get("probes") or {}).get(ev.route_fp) if not ev.window_tokens else None
        return _retain_catalog_window(ev, held)

    if native is not None:
        from ouroboros.llm_ollama import OllamaProgramChanged
        try:
            window, observed_at, stated = read_ollama_window(*native), utc_now_iso(), [SOURCE_SERVER_METADATA]
            if native[1]:
                return planned_window(native[1], window, fp, model, provider, observed_at, native[0].get("ollama_plan_baseline")), "answered" if window else "failed"
        except OllamaProgramChanged:
            native, cached, cache_key = None, None, fp
        except OllamaUpgradeRequired:
            raise
        except OllamaRouteUnsettledError as exc:
            return CapabilityEvidence(0, STATUS_FAILED, SOURCE_NONE, fp, model, provider, detail=str(exc)), "failed"
    if native is None and is_kimi_profile(target):
        window, source = read_bound_metadata_window(model, target, evidence_root=drive_root)
        observed_at, stated = utc_now_iso(), [source]
    elif native is None and headers and target and provider == "openai-compatible" and private_host(base_url):
        # A private gateway uses the routing headers of its resolved connection.
        window, source = read_metadata_window(model, base_url, target.get("api_key", ""), provider=provider,
                                              evidence_root=drive_root, headers=headers)
        observed_at, stated = utc_now_iso(), [source]
    elif native is None:
        window, observed_at, *stated = _provider_metadata_window(provider, model, base_url, allow_fetch=allow_fetch,
                                                                 api_key=api_key)
    if native is not None and window == 0:
        # The current selected model has no reported load. An earlier /ps
        # cannot size this call, or a subsequent cache-only projection.
        ev = CapabilityEvidence(0, STATUS_UNPROBEABLE, SOURCE_NONE, fp, model, provider,
                                ts=observed_at, detail=load_detail())
        record_window(native[0], 0, root=drive_root, previous=data.get("probes", {}).get(cache_key))
        return ev, "answered"
    if window and window > 0:
        if native is not None:
            # A positive native read publishes through the load's own conditional
            # writer, under the same transaction as an empty read: a probe whose
            # network read paused cannot overwrite (or re-number) the statement a
            # concurrent sender published meanwhile. On a win, the assigned order
            # rides back to the planner on the stored row; a losing read returns
            # the winner's current statement instead of replacing the current load.
            sequence = record_window(native[0], window, root=drive_root, previous=data.get("probes", {}).get(cache_key))
            held = _read(drive_root).get("probes", {}).get(cache_key)
            if (isinstance(held, dict) and str(held.get("detail", "")).startswith(load_detail())
                    and (sequence is not None or str(held.get("status") or "") in _KNOWN_STATUS)):
                # This call's own answer only while the stored row still carries the order its
                # write was given: a statement published since is recorded, never just measured.
                return _cached_evidence(held, fp, model, provider, stale=_probe_age(held) > _CONFIRMED_TTL_SEC), (
                    "answered" if sequence is not None and held.get("window_sequence") == sequence else "")
            # The winning statement was itself retired (a concurrent Auto read found
            # no load): this call's sizing stays unknown, never its superseded read.
            return CapabilityEvidence(0, STATUS_UNPROBEABLE, SOURCE_NONE, fp, model, provider,
                                      ts=observed_at, detail=load_detail()), "answered"
        ev = CapabilityEvidence(window, STATUS_CONFIRMED, (stated or [SOURCE_PROVIDER_METADATA])[0], fp, model, provider,
                                ts=observed_at, stale=_age_seconds(observed_at) > _CONFIRMED_TTL_SEC,
                                detail="provider metadata")
        stamp_receipt(ev)
        _store_evidence(drive_root, "probes", cache_key, ev.to_json())
        return ev, "answered"

    # window <= 0. A failed read must NEVER erase a prior known record (the module
    # invariant): it is kept unwritten, with this read named ``failed``. Inside its TTL
    # it still sizes the route, as the unforced probe would return it (shown as recorded,
    # with its own date, never live); past the TTL it is stale. Without a prior,
    # distinguish a transient outage (STATUS_FAILED, so the owner sees an error: "no
    # connection") from a route with no metadata source (STATUS_UNPROBEABLE -> owner-ack).
    prior = cached if isinstance(cached, dict) else None
    prior_win = int((prior or {}).get("window_tokens") or 0)
    prior_status = str((prior or {}).get("status") or "")
    if prior is not None and prior_status in _KNOWN_STATUS and prior_win > 0:
        if _probe_age(prior) <= (_CONFIRMED_TTL_SEC if prior_status == STATUS_CONFIRMED else _FAILED_TTL_SEC):
            return _cached_evidence(prior, fp, model, provider, detail=(
                f"kept the record of {prior.get('ts') or 'unknown date'}: this read stated no window")), "failed"
        return _cached_evidence(prior, fp, model, provider, stale=True,
                                detail="kept prior evidence (probe blip)"), "failed"
    if _metadata_fetch_transport_failed(provider, model, base_url, allow_fetch):
        ev = CapabilityEvidence(0, STATUS_FAILED, SOURCE_NONE, fp, model, provider, ts=utc_now_iso(),
                                detail="provider unreachable during probe")
    else:
        ev = CapabilityEvidence(0, STATUS_UNPROBEABLE, SOURCE_NONE, fp, model, provider, ts=utc_now_iso(),
                                detail="no provider window metadata; sizing evidence is unknown")
    if native is None:  # No observation of a native load; do not replace a concurrent /ps receipt.
        _store_evidence(drive_root, "probes", cache_key, ev.to_json())
    return ev, "failed" if ev.status == STATUS_FAILED or is_kimi_profile(target) else ""  # do not repeat Kimi's read for output


def with_role_window(evidence: CapabilityEvidence, window: int) -> CapabilityEvidence:
    """The role declaration wins without borrowing a metadata observation date."""
    if not window:
        return evidence
    facts = evidence.route_facts
    return replace(evidence, window_tokens=min(window, facts.get("next_load") or window), window_kind="total",
                   status=STATUS_ASSERTED, source=SOURCE_USER_SETTING, stale=False, ts="",
                   detail="role Window set by owner",
                   route_facts={**facts, "role_window": window} if "requested_load" in facts else facts)


def _pool_bound(drive_root: Any, evidence: CapabilityEvidence, route: Dict[str, Any]) -> Optional[CapabilityEvidence]:
    """An unpinned Auto route whose catalog read failed: the smallest window this model's accounts stated within the
    confirmed TTL, as one plan's bound (source ``pool``), never an account's witness: no account fields, nothing
    stored, no server statement. A pin, even one without its fingerprint, is no Auto; no fresh statement: unknown."""
    options = route.get("options") or {}
    if route.get("provider") != "claudexor" or options.get("credential_profile_id") or options.get("account_fingerprint"):
        return None
    stated = [row for row in (_read(drive_root).get("probes") or {}).values() if isinstance(row, dict)
              and row.get("provider") == "claudexor" and row.get("model") == route.get("model")
              and row.get("account_fingerprint") and row.get("status") == STATUS_CONFIRMED
              and int(row.get("window_tokens") or 0) > 0 and _age_seconds(str(row.get("ts") or "")) <= _CONFIRMED_TTL_SEC]
    if not stated:
        return None
    newest = str(min(stated, key=lambda row: _age_seconds(str(row.get("ts") or ""))).get("ts") or "")
    return CapabilityEvidence(min(int(row["window_tokens"]) for row in stated), STATUS_CONFIRMED, "pool",
                              evidence.route_fp, evidence.model, evidence.provider, ts=newest, detail=(
                                  f"smallest advertised capacity of {len(stated)} accounts, newest stated "
                                  f"{newest.replace('T', ' ')[:16]} (catalog unavailable)"))


def _observation(row: Any) -> Optional[Dict[str, str]]:
    """The account's own date, including from legacy ``account:`` and failed rows."""
    if not isinstance(row, dict):
        return None
    kept = row.get("kept_observation")
    if not isinstance(kept, dict) and row.get("status") != STATUS_FAILED:
        kept = {**{key: row.get(key) for key in _ACCOUNT_BINDING_FIELDS}, "observed_at": row.get("ts")}
    return ({key: str(kept.get(key) or "") for key in (*_ACCOUNT_BINDING_FIELDS, "observed_at")}
            if isinstance(kept, dict) and kept.get("account_fingerprint") else None)


def _merge_catalog_probe(held: Any, value: Dict[str, Any]) -> Dict[str, Any]:
    """Reduce one exact route under the store lock, keeping the binding's and window's own dates.

    Omission can cache an unknown window once the prior number was already expired when the catalog answered.
    Failure never teaches a number or a binding. Output limits have their own dated rows (``response_limits``)."""
    if not isinstance(held, dict):
        return value
    row, other = (held, value) if _later_statement(held, value) else (value, held)
    if row.get("status") != STATUS_CONFIRMED and other.get("status") == STATUS_CONFIRMED:
        stated, partial = (parse_deadline_ts(str(item.get("ts") or "")) for item in (other, row))
        now = utc_now()
        if row.get("status") == STATUS_FAILED or (stated is not None and stated <= now and (
                partial is None or partial > now or (partial - stated).total_seconds() <= _CONFIRMED_TTL_SEC)):
            row = other
    seen = min(filter(None, (_observation(value), _observation(held))),
               key=lambda item: _age_seconds(item["observed_at"]), default=None)
    return {**row, "kept_observation": seen} if seen and seen != _observation(row) else row


def _pinned_record(drive_root: Any, route: Dict[str, Any], fingerprint: str = "") -> Optional[CapabilityEvidence]:
    """A route bound to a profile whose catalog read failed (a pin, or an Auto receipt rebind carrying the account that
    served): the fresh statement of the same profile AND the same account fingerprint for this model, as that account's
    own record (its own date; nothing stored). The fingerprint is the route's identity when it carries one, else the
    newest one observed behind that profile on any model of its source, each by its observation's date
    (``_observation``): a profile name alone proves no account, so a statement of another fingerprint, a stale one,
    or Auto leave the window unknown."""
    options = route.get("options") or {}
    profile = options.get("credential_profile_id")
    if route.get("provider") != "claudexor" or not profile:
        return None
    source = options.get("source_id")
    probes = [(fp, row) for fp, row in (_read(drive_root).get("probes") or {}).items()
              if isinstance(row, dict) and row.get("provider") == "claudexor"]
    fingerprint = fingerprint or options.get("account_fingerprint")
    if not fingerprint:
        seen = min((obs for _, row in probes if (obs := _observation(row))
                    and (obs["source_id"], obs["credential_profile_id"]) == (source, profile)),
                   key=lambda obs: _age_seconds(obs["observed_at"]), default=None)
        if seen and _age_seconds(seen["observed_at"]) <= _CONFIRMED_TTL_SEC:
            fingerprint = seen["account_fingerprint"]
    stated = [(fp, row) for fp, row in probes if fingerprint and row.get("account_fingerprint") == fingerprint
              and row.get("source_id") == source and row.get("credential_profile_id") == profile
              and row.get("model") == route.get("model") and row.get("status") == STATUS_CONFIRMED
              and int(row.get("window_tokens") or 0) > 0 and _age_seconds(str(row.get("ts") or "")) <= _CONFIRMED_TTL_SEC]
    if not stated:
        return None
    fp, row = min(stated, key=lambda pair: _age_seconds(str(pair[1].get("ts") or "")))
    return _cached_evidence(row, fp, str(route.get("model") or ""), "claudexor",
                            detail="recorded capacity of the pinned account (catalog unavailable)")


def probe(drive_root: Any, *, ask: Optional[Dict[str, Any]] = None, target: Optional[dict] = None,
          include_response_limit: bool = True, **route) -> CapabilityEvidence:
    """Resolve independent context and output facts; one owner's window ack cannot suppress output discovery.

    The route's acknowledgement precedes fresh metadata and a failed Auto read's pool minimum. Role declarations
    apply in ``response_limits.resolve_role_window``; ``context_window.window_authority`` combines the chosen
    declaration with serving facts and settled observations.

    One catalog read serves both: a read that answered also states the output limit, and a read that failed (live, its
    ten-minute record, or a live failure that kept an exact prior record stale) is named by it, so neither is
    repeated. After a failed read a fetching probe of an unpinned
    Auto route plans by the pool's smallest fresh statement (``_pool_bound``); a reader that may not fetch keeps it unknown.
    A pin keeps the fresh record of its profile and account fingerprint instead (``_pinned_record``), and that
    account's output limit only from its own records: the failed read is the pin's, never written as that account's.

    ``ask``: the route's own question (Auto, or the pin) when ``options`` name the exact account a send will prefer
    (its identity). That account's fresh record answers without a question; otherwise ``ask`` is asked, so a
    preference never becomes a pin, and the pool bound or the pin's record follow that question.
    """
    from ouroboros.response_limits import probe_response_limit

    from ouroboros.qwencloud import is_qwencloud_target
    from ouroboros.kimi_code import is_kimi_profile
    from ouroboros.server_window import private_host
    if is_qwencloud_target(target):  # its endpoint serves no model list (``ouroboros.qwencloud``): nothing to read
        route["allow_fetch"] = False
    elif is_kimi_profile(target):
        # The installed app's honest User-Agent goes over HTTP, not into the route's capability identity.
        route.update(base_url=target["base_url"], api_key=target["api_key"])
    elif target and route["provider"] == "openai-compatible" and private_host(target.get("base_url")):
        if target.get("default_headers"):
            route["headers"] = target["default_headers"]
        if not (target.get("api_key") or target.get("keyless")):
            route["allow_fetch"] = False
    identity = str((route.get("options") or {}).get("account_fingerprint") or "") if ask is not None else ""
    evidence, read = _probe_window(drive_root, target=target, **{**route, "allow_fetch": False}) if identity else (None, "")
    if evidence is None or evidence.stale or evidence.source == SOURCE_NONE:  # no usable record of the identity
        route = {**route, "options": ask} if identity else route
        evidence, read = _probe_window(drive_root, target=target, **route)
    catalog = route.get("catalog_window")
    stated = dict((catalog if catalog and catalog.route_fp == evidence.route_fp else evidence).response_limit or {})
    read_failed = read == "failed" or evidence.status == STATUS_FAILED
    if evidence.source != SOURCE_USER_SETTING and is_known(evidence, require_fresh=True):
        evidence.server_window = dict(tokens=evidence.window_tokens, kind=evidence.window_kind,
                                      source=evidence.source, observed_at=evidence.ts, read_id=evidence.window_read_id,
                                      instance_id=evidence.window_instance_id, sequence=evidence.window_sequence,
                                      sequence_route=evidence.window_sequence_route)
    lent = None  # the pin's own record after a failed read: that account's output is read only from its records
    if read_failed and route.get("allow_fetch", True):  # after the server's word: the pool's bound or the pin's record
        pool = _pool_bound(drive_root, evidence, route)
        lent = None if pool else _pinned_record(drive_root, route, identity)
        evidence = pool or lent or evidence
    if (evidence.provider == "claudexor" and evidence.status == STATUS_CONFIRMED
            and evidence.source == SOURCE_PROVIDER_METADATA and is_known(evidence, require_fresh=True)
            and all((evidence.route_fp, evidence.source_id, evidence.credential_profile_id, evidence.account_fingerprint))):
        # The accepted catalog identity and its original date survive either owner override, even at equal sizes.
        evidence.account_window = (evidence.route_fp, evidence.window_tokens, evidence.window_kind, evidence.ts)
    ack = stored_window_ack(_read(drive_root), evidence.route_fp, **{
        key: route[key] for key in ("provider", "base_url", "model", "headers", "options") if key in route})
    options = {**(route.get("options") or {}), **{key: getattr(evidence, key)
               for key in _ACCOUNT_BINDING_FIELDS if getattr(evidence, key)}}
    bound = route["provider"] != "claudexor" or all(options.get(key) for key in _ACCOUNT_BINDING_FIELDS)
    if retired_owner_ack(ack):
        evidence.retired_ack = {key: ack.get(key) for key in ("window_tokens", "ts", "note")}
    elif ack and bound:
        asserted = int(ack.get("window_tokens") or 0)
        evidence = replace(evidence, window_tokens=min(asserted, evidence.route_facts.get("next_load") or asserted),
            window_kind="total", status=STATUS_ASSERTED, source=SOURCE_OWNER_ACK, stale=False,
            ts=str(ack.get("ts") or ""), detail=f"owner-ack by {ack.get('owner') or 'owner'}", route_facts=(
                {**evidence.route_facts, "ack_window": asserted} if evidence.route_facts.get("requested_load") else evidence.route_facts),
            **{key: str(options.get(key) or "") for key in _ACCOUNT_BINDING_FIELDS})
    if include_response_limit:  # A bound Nano meter needs only the window, not a new response-limit target read.
        evidence.response_limit = asdict(probe_response_limit(drive_root, evidence, route if lent is None else {
            **route, "allow_fetch": False}, read_failed=read_failed, read=stated, target=target))  # not that account's failure
    evidence.read = read
    return evidence


def window_evidence(evidence: Any, record: Any) -> Tuple[str, str]:
    """``(kind, observed_at)`` of what sized a plan's window (the limiting limit of its ``record``), for its receipt:
    ``live`` (this resolution's own metadata read stated it), ``recorded`` (a stored statement, an owner's assertion,
    accepted sizes or a refusal), ``pool`` (a failed Auto read's pool bound) or ``unknown`` (no known window)."""
    limit = getattr(record, "limiting", None)
    if limit is None:
        return "unknown", ""
    kind = "pool" if limit.source == "pool" else "live" if (getattr(evidence, "read", "") == "answered"
                                                            and limit.source in {SOURCE_PROVIDER_METADATA, SOURCE_SERVER_METADATA,
                                                                                    SOURCE_LOCAL_HEALTH}) else "recorded"
    return kind, str(limit.observed_at or "")


# Cache-inclusive prompt totals are measurable; GigaChat's and MiniMax's
# semantics remain unknown. DeepSeek probed 2026-09-01: prompt_tokens =
# prompt_cache_hit_tokens + prompt_cache_miss_tokens, i.e. cache-inclusive —
# and its automatic cache makes nearly every warm call cache-bearing, so
# excluding it would starve the route of density witnesses entirely.
_CACHE_INCLUSIVE_PROMPT_TOKEN_PROVIDERS = frozenset({
    "openrouter", "openai", "openai-compatible", "cloudru", "local", "anthropic",
    "deepseek", "zai", "claudexor",
})


def observe_token_density(request: Any, usage: Optional[Dict[str, Any]], response_payload: Any = None, *,
                          drive_root_resolver: Any) -> Optional[str]:
    """Return the reply's tokenizer scope; a priced error or unbound reply teaches neither density nor window."""
    from ouroboros._usage_response import _response_failed
    from ouroboros.density_identity import settled_scope

    if _response_failed(response_payload):
        return ""
    usage = usage or {}
    tokenizer = settled_scope(request, usage)
    if tokenizer != "":  # None preserves the legacy observer where no explicit scope was supplied.
        _record_settled_density(request, usage, drive_root_resolver, tokenizer)
    return tokenizer


def _record_settled_density(request, normalized, drive_root_resolver, tokenizer):
    try:
        cached = int(normalized.get("cached_tokens") or 0)
        cache_bearing = bool(cached or int(normalized.get("cache_write_tokens") or 0))
        provider = str(request.provider or "").strip().lower()
        if cache_bearing and provider not in _CACHE_INCLUSIVE_PROMPT_TOKEN_PROVIDERS:
            return
        from ouroboros._usage_response import text_token_counts

        # The ledger's inclusive prompt. An explicit unknown (a native reply whose writes have no total) is no
        # measurement: its ``input_tokens`` is then only the fresh subtotal, never the window's size or a density.
        real = normalized.get("_density_input_tokens", text_token_counts(normalized)[0]) or 0  # of a Claude Code launch: its first response's
        # A cache-inclusive total landing on 2 x cached_tokens (+-1) is a gateway
        # adding the cache read on top of an already inclusive total, not a
        # tokenizer measurement (paid run 2026-09-04: 22 openrouter gemini rows
        # at exactly 2 x cached - 1, beside honest rows of the same prompt at
        # 1.00-1.17 x cached). One such row, promoted by the densest-wins review
        # reducer, governs the exact model for the 90-day TTL (1.81 against a
        # real 0.88-1.03), so it is no witness. An honest row with
        # uncached == cached +-1 is a coincidence whose loss costs nothing
        # (writes are throttled and five pairs retained); uncached ABOVE cached
        # is ordinary and stays measurable.
        count_basis = getattr(request, "prompt_count_basis", "prompt")
        if not count_basis or count_basis == "prompt" and gateway_double_counted_cache(real, cached):
            return
        # The witness MUST calibrate the basis the fit estimator measures on
        # (MAIN_DENSITY_BASIS: bounded image proxy, system counted) — the
        # raw-base64 basis fed a self-consistent ~27% under-prediction:
        # measure_main_fit multiplied a BOUNDED estimate by a RAW-basis density.
        # `prompt_tokens_estimate` stays raw on purpose — `_reservation_cost`
        # reads it and budget reservation wants the conservative over-count
        # (owner decision 3=A); do NOT unify the two consumers onto one basis.
        estimate = int(request.prompt_tokens_bounded_estimate or 0)
        basis = MAIN_DENSITY_BASIS
        if estimate <= 0:
            estimate = int(request.prompt_tokens_estimate or 0)
            basis = "raw"
        if real <= 0 or estimate <= 0:
            return
        from ouroboros.provider_models import normalize_model_identity

        physical = request.physical_context
        main = bool(getattr(physical, "view_kind", ""))
        route = str(getattr(physical, "route_fp", "") or "")
        bound = provider != "claudexor" and bool(getattr(physical, "window_witness_bound", True))
        if getattr(physical, "first_contact_plan", None) and not bound:
            return  # a moved Chat candidate has no bound route density or window witness
        if main and bound and route and count_basis == "prompt":
            # Backend evaluation can include padding beyond the serving window.
            from ouroboros.context_window import record_observation
            record_observation(drive_root_resolver(request.drive_root),
                getattr(physical, "window_observation_fp", ""), accepted=real, kind="input",
                reserve=int(getattr(physical, "response_reserve_tokens", 0) or 0),
                transmitted=int(getattr(request, "max_completion_tokens", 0) or 0))
        record_token_density(
            drive_root_resolver(request.drive_root),
            normalize_model_identity(str(request.model or "")),
            prompt_chars=estimate * 4,
            prompt_tokens=real,
            source="dispatch_usage",
            route_fp=route if main and bound else "",
            basis=basis,
            **({"tokenizer": tokenizer} if tokenizer is not None else {}),
            **({"view_kind": physical.view_kind} if main and bound else {}),
        )
    except Exception:
        log.debug("token-density observation skipped", exc_info=True)
