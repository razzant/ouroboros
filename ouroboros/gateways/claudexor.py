"""Claudexor v3 control-plane transport.

Pure I/O, like every gateway (docs/DEVELOPMENT.md "Gateway Boundary Pattern"): discover the
loopback daemon, negotiate the protocol, and translate the typed ``/v2`` surface
into Python primitives. No routing, no policy, no harness identity branches — the
caller asks for a CAPABILITY (an access profile, an opaque route id) and reads the
manifest Claudexor publishes.

Two Claudexor I/O surfaces live here, not one: the HTTP control plane, and the run
tree Claudexor writes on disk. The engine deliberately records some APPLIED facts
only as run artifacts (an attempt's harness HOME is one), so a caller that has to
verify what was enforced has nowhere else to read them — and the path layout is
Claudexor's, which makes it this module's business rather than a policy caller's.

Token custody: the daemon bearer token grants the ENTIRE ``/v2`` surface. It is
read here, held in this process only, and never returned to a caller, written into
a ``ToolContext``, put in a child's environment, or handed to a harness sandbox.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlencode

import httpx

from ouroboros.config import (
    CLAUDEXOR_MIN_VERSION,
    CLAUDEXOR_PROTOCOL_MAJOR,
    CLAUDEXOR_TRUST_SOURCE_MIN_VERSION,
    get_claudexor_quota_refresh_timeout_sec,
)
from ouroboros.gateways import claudexor_metadata as metadata
from ouroboros.gateways.claudexor_metadata import (  # noqa: F401 -- operation-catalog predicates, re-exported
    account_catalog_supported, account_resource_capabilities, model_failure_evidence_supported,
    operation_query_supported,
    RUN_MESSAGE_OPERATION, run_message_supported,
)
from ouroboros.gateways.claudexor_identity import final_attempt_facts
from ouroboros.gateways.claudexor_maintenance import ClaudexorMaintenanceGateway
from ouroboros.gateways.claudexor_observation import (
    ClaudexorObservationGateway,
    note_problem_provenance,
    pre_admission_continuation_snapshot,
    tag_absent_run_read,
    tag_pre_admission_continuation_rejection,
    tag_unsent_create,
)
from ouroboros.gateways.claudexor_threads import ClaudexorThreadGateway
from ouroboros.gateways.claudexor_uploads import ClaudexorUploadGateway, upload_timeout
from ouroboros.observability import timed_phase

log = logging.getLogger(__name__)

CONTROL_API_REL = ".claudexor/v3/daemon/control-api.json"
PROTOCOL_HEADER = "X-Claudexor-Protocol-Major"
PROFILE_REASONS_HEADER = "X-Claudexor-Profile-Reasons"  # opt-in to credential-profile verification reasons
MODEL_OPERATION_LOOKUP_PATH = "/v2/model-operations/lookup"
_CONNECT_TIMEOUT_SEC = 5.0
# The client-wide read default, and the CEILING on any polling/self-bounding caller's ask
# (`delegate_progress.poll_bound` reads it): a per-request value above it is not a bound
# at all, it is a hung read granted more rope than it would have had. Generous on
# purpose: most calls here would rather wait than fail, and a run start can take a while
# to answer.
_READ_TIMEOUT_SEC = 60.0
# The FLOOR under non-strict bounded wait/admission asks. Owned-daemon startup also
# imports it as the CEILING for each fast loopback liveness probe. Every ordinary
# `delegate_wait` poll asks for what its window has left; this is where that narrowing
# stops, because a nearly spent window asking for its own 0.2s turns a healthy daemon
# into a timeout, while the 60s default would outrun the very deadline the wait clamps
# itself to (measured, 4.51s of wall against a 4.2s window, and that was a fast daemon).
# Five seconds is a real answer from a healthy loopback daemon and a rounding error
# against the finalization grace the clamp reserves. It bounds the READ phase only:
# `_request` applies the caller bound to every HTTPX phase. Strict review polls add their
# total wall-clock bound outside this phase-local adapter. Passed per request, never the default.
SHORT_POLL_TIMEOUT_SEC = 5.0
# The httpx failures a READ-ONLY observer may retry as the same unresolved read: the
# socket delivered no daemon answer, so nothing is known about the run and nothing
# was claimed. Classified by exception TYPE plus received status, never by prose; a
# received 4xx/5xx still wins (see ``_request``).
_OBSERVATION_RETRYABLE_ERRORS = (
    httpx.ReadTimeout, httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout,
    httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError,
)
# ...and WHICH hole it was, for the observer that has to tell the owner apart a
# daemon that is merely slow from one that is not there. Our own read bound
# expiring says nothing about the daemon; a socket that could not be opened or
# that broke mid-exchange says it did not answer. Classified by exception TYPE,
# never by prose, and carried beside ``code`` rather than replacing it: the
# model-control retry loop, the daemon liveness probe and the definite-unrun set
# all key on ``daemon_unreachable`` for reasons that have nothing to do with an
# observation.
_OBSERVATION_READ_TIMEOUT = "observation_read_timeout"
# The engine's typed 503 answers that it cannot serve now (its local RPC timed out or is
# down, or it serves recovery only). For a GET they are the same retryable observation
# hole, under the engine's own code: never an outage line or a model wake. A POST keeps
# the refusal, since a lost answer never proves a mutation was not accepted.
DAEMON_BUSY_CODES = frozenset({"daemon_busy", "daemon_unavailable", "daemon_recovery_only",
                               "daemon_unreachable"})


def _observation_reason(exc: BaseException) -> str:
    """The typed reason for a read-only observation hole."""
    return _OBSERVATION_READ_TIMEOUT if isinstance(exc, httpx.ReadTimeout) else "daemon_unreachable"


def _request_timeout(timeout_sec: Optional[float]) -> Dict[str, Any]:
    if timeout_sec is None:
        return {}
    bounded = max(0.000001, float(timeout_sec))
    return {"timeout": httpx.Timeout(bounded, connect=min(_CONNECT_TIMEOUT_SEC, bounded))}


_ATTEMPTS_REL = "attempts"
_ATTEMPT_RECORD = "attempt.yaml"


class ClaudexorUnavailable(RuntimeError):
    """Typed engine or transport failure; callers classify by ``code``, not prose.

    ``problem`` retains the received ControlProblem; ``required_actions`` is its
    bounded top-level compatibility projection. Neither executes recovery actions.
    """

    # What the engine reported about a failed run or request; diagnostic, never policy.
    reported_cause = ""
    retry_after = ""  # The received HTTP Retry-After header, never a local backoff.
    observation_answered = False  # The engine itself answered the read (a typed 503): the transport is intact.
    store_refusal_route: Optional[str] = None  # Host-proved route where only the store failed to match.

    def __init__(self, code: str, message: str, *, status_code: int = 0,
                 required_actions: tuple[str, ...] = (), observation_timeout: bool = False,
                 observation_reason: str = "") -> None:
        super().__init__(message)
        self.code = str(code or "claudexor_unavailable")
        self.status_code = int(status_code or 0)
        self.required_actions = tuple(required_actions or ())
        # Read-only observers may retry this exact HTTP read without claiming anything
        # about the worker. A received refusal still wins, except a GET's DAEMON_BUSY_CODES.
        self.observation_timeout = bool(observation_timeout)
        # Which hole it was, for the observer only (``_observation_reason``):
        # a read bound that expired against a live daemon is not the same fact
        # as a socket that never carried an answer, and only the second is
        # worth an owner-facing outage line.
        self.observation_reason = str(observation_reason or "")


# Cross-repo contract (B1): the engine's window-exhausted RunFailure codes. A
# spent window always heals on a timer (the engine dates it); a pool maps only
# when dated (`resetsAt`): an undated pool (every enabled account refused the
# model, or every account is disabled) is structural. `_window_exhausted_refusal`
# is the one reader; original codes stay intact. Any other code stays a generic
# ClaudexorUnavailable: fail-open, old engines emitting code:null included.
WINDOW_EXHAUSTED_CODES = ("subscription_window_exhausted", "credential_pool_exhausted")


class ClaudexorSubscriptionWindowExhausted(ClaudexorUnavailable):
    """The subscription window is spent and heals on a timer, not on payment."""

    def __init__(self, message: str, *, reset_at: str = "", status_code: int = 0,
                 code: str = "subscription_window_exhausted") -> None:
        super().__init__(code, message, status_code=status_code)
        self.reset_at = str(reset_at or "")


def _window_exhausted_refusal(code: str, message: str, resets_at: Any, *,
                              status_code: int = 0) -> Optional[ClaudexorSubscriptionWindowExhausted]:
    """The timer-healing class for a window-exhausted code, or None for the caller's
    plain refusal. Keyed on the structured ``resetsAt`` field only, never on prose: a
    pool maps only when the engine dated it (a non-empty string), so an undated pool
    never masquerades as a quota timer."""
    dated = isinstance(resets_at, str) and bool(resets_at.strip())
    if code not in WINDOW_EXHAUSTED_CODES or (
            code != "subscription_window_exhausted" and not dated):
        return None
    return ClaudexorSubscriptionWindowExhausted(
        message, reset_at=str(resets_at or ""), status_code=status_code, code=code)


REPORTED_CAUSE_CHARS = 512  # strict bound of the record field, omission marker included


def run_failure_cause(failure: Any) -> str:
    """What the engine REPORTED about a failed run (``failure.safeMessage``), whitespace-
    collapsed, secret-redacted and strictly bounded; "" when it reported nothing. An OPAQUE
    fact: stored and displayed, never parsed or branched on (BIBLE P5) — presence is the
    only test a caller may make; a person's quote separates the host's own cut from the
    engine's words through ``reported_cause_words``."""
    from ouroboros.utils import sanitize_tool_result_for_log, truncate_within_limit

    words = (failure if isinstance(failure, dict) else {}).get("safeMessage")
    return truncate_within_limit(
        sanitize_tool_result_for_log(" ".join(str(words or "").split())), REPORTED_CAUSE_CHARS)


def reported_cause_words(cause: Any) -> tuple[str, bool]:
    """``(words, shortened)`` of a stored ``run_failure_cause``: the engine's words
    without the bound's own omission marker (``truncate_within_limit``), and whether
    that bound cut them. The words were whitespace-collapsed before the bound, so a
    newline can only open the host's marker; the engine's words are never read."""
    text = str(cause or "")
    words, marker, length = text.rpartition(
        f"\n⚠️ OMISSION NOTE: truncated at {REPORTED_CAUSE_CHARS} chars; original length ")
    if marker and "\n" not in words and length.isdigit() and int(length) > len(text) == REPORTED_CAUSE_CHARS:
        return words, True
    return text, False


def run_failure_error(run_id: str, run_state: str, failure: Any) -> ClaudexorUnavailable:
    """The typed refusal for a delegated review run that did not succeed. A null engine code
    keeps the host-derived ``run_<state>`` code: a STATE fact, never a cause — the cause the
    engine reported rides beside it as ``reported_cause``."""
    failure = failure if isinstance(failure, dict) else {}
    message = (f"delegated review session {run_id} ended {run_state or 'unknown'}"
               + (f": {json.dumps(failure, ensure_ascii=False)}" if failure else ""))
    code = str(failure.get("code") or "")
    exc = (_window_exhausted_refusal(code, message, failure.get("resetsAt"))
           or ClaudexorUnavailable(code or f"run_{run_state or 'unknown'}", message))
    exc.reported_cause = run_failure_cause(failure)
    from ouroboros.observability import redact_projection

    exc.failure_details = redact_projection(failure).value
    return exc


@dataclass(frozen=True)
class DaemonEndpoint:
    """Loopback control-plane address. ``token`` stays host-side (see module doc)."""

    host: str
    port: int
    token: str
    descriptor_path: str = ""
    descriptor_identity: tuple = ()


def engine_at_least(version: str, minimum: str, *, release: bool = False) -> bool:
    """Is the reported engine at or past ``minimum``? THE version-floor predicate.

    One reader, so the handshake's transport floor and a lane's own feature floor
    cannot disagree about what "old enough to refuse" means. An unparsable or absent
    version compares as ``(0,)`` — below every floor, so it fails CLOSED. ``release``:
    only a validated ``X.Y.Z`` release passes, for a floor that changes what an answer means.
    """
    if release and not re.fullmatch(r"\d+\.\d+\.\d+", str(version or "")):
        return False
    pair: List[tuple] = []
    for value in (version, minimum):
        parts: List[int] = []
        for chunk in str(value or "").split("."):
            digits = "".join(c for c in chunk if c.isdigit())
            parts.append(int(digits) if digits else 0)
        pair.append(tuple(parts or [0]))
    return pair[0] >= pair[1]


def operator_home() -> pathlib.Path:
    """The home ``discover_daemon`` reads the control token from.

    Named once because it is the exact directory a delegated harness must never
    inherit: it holds ``~/.claudexor/v3/daemon/token``, which grants the whole ``/v2``
    surface. Both the discovery below and the applied-isolation check read it here.
    """
    return pathlib.Path(os.path.expanduser("~"))


def discover_daemon(home: Optional[pathlib.Path] = None) -> DaemonEndpoint:
    """Read the daemon descriptor plus the referenced token.

    With an explicit ``home`` this reads that home's ``~/.claudexor/v3`` layout
    verbatim. With none, the OWNED daemon is preferred WHEN PROVISIONED (D30):
    once Ouroboros has spawned its own daemon under the data-plane config dir,
    every default discovery — delegated subagents, review sessions, the account
    surfaces — talks to that one, and the operator's personal daemon is left
    alone. An unprovisioned owned home falls through to the operator layout,
    which is the entire pre-D30 behavior; the cutover is the owner's own
    provisioning action, never a silent boot-time switch. An attach-only
    selection (``review_run_isolation.attach_home``) answers with that home or a
    typed refusal — never the operator layout.
    """
    if home is None:
        from ouroboros.claudexor_daemon import attached_endpoint, owned_daemon_provisioned, owned_descriptor_path
        from ouroboros.review_run_isolation import attach_home

        selected = attach_home()
        if selected is not None:
            return attached_endpoint(selected)
        if owned_daemon_provisioned():
            return _endpoint_from_descriptor(owned_descriptor_path())
    root = pathlib.Path(home) if home is not None else operator_home()
    return _endpoint_from_descriptor(root / CONTROL_API_REL)


def discover_daemon_at(config_dir: pathlib.Path) -> DaemonEndpoint:
    """Discovery for an explicit ``CLAUDEXOR_CONFIG_DIR`` root.

    Under an override the override IS the complete relocatable root, so the
    descriptor lives at ``<config_dir>/daemon/control-api.json`` — a different
    shape from the default ``~/.claudexor/v3`` layout ``discover_daemon`` reads.
    """
    return _endpoint_from_descriptor(pathlib.Path(config_dir) / "daemon" / "control-api.json")


def _endpoint_from_descriptor(control_path: pathlib.Path) -> DaemonEndpoint:
    stamp = metadata.descriptor_stamp(control_path)
    try:
        raw = json.loads(control_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ClaudexorUnavailable(
            "daemon_not_discovered",
            f"Claudexor control-api descriptor not found at {control_path}",
        ) from exc
    except (OSError, ValueError) as exc:
        raise ClaudexorUnavailable(
            "daemon_descriptor_unreadable",
            f"Claudexor control-api descriptor unreadable: {type(exc).__name__}: {exc}",
        ) from exc
    if not isinstance(raw, dict):
        raise ClaudexorUnavailable("daemon_descriptor_unreadable", "control-api.json is not an object")
    host = str(raw.get("host") or "").strip()
    token_path = str(raw.get("tokenPath") or "").strip()
    try:
        port = int(raw.get("port") or 0)
    except (TypeError, ValueError):
        port = 0
    if not host or port <= 0 or not token_path:
        raise ClaudexorUnavailable(
            "daemon_descriptor_incomplete",
            "control-api.json is missing host/port/tokenPath",
        )
    try:
        # Invalid paths/UTF-8 remain typed; never catch RuntimeError and rewrap our own refusal.
        token = pathlib.Path(token_path).read_text(encoding="utf-8").strip()
    except (OSError, ValueError) as exc:
        raise ClaudexorUnavailable(
            "daemon_token_unreadable",
            f"Claudexor daemon token unreadable: {type(exc).__name__}",
        ) from exc
    if not token:
        raise ClaudexorUnavailable("daemon_token_unreadable", "Claudexor daemon token file is empty")
    if not _is_loopback(host):
        # The token this descriptor points at grants the ENTIRE /v2 control API — start
        # runs, read every artifact, cancel anything. The loopback boundary was
        # documented and never enforced, so anything able to write one file under
        # ~/.claudexor could redirect the bearer to a host it controls: token
        # exfiltration plus authenticated SSRF, from a file write. Refused BEFORE the
        # client exists, so no request can be built against a non-loopback endpoint.
        raise ClaudexorUnavailable(
            "daemon_endpoint_not_loopback",
            f"Claudexor control-api descriptor names the non-loopback host {host!r}. The "
            f"daemon control token grants the whole /v2 surface and is only ever sent to "
            f"the local daemon; refusing rather than shipping it off-host.",
        )
    if stamp != metadata.descriptor_stamp(control_path):
        raise ClaudexorUnavailable("daemon_descriptor_changed", "Daemon descriptor changed during discovery")
    return DaemonEndpoint(host=host, port=port, token=token,
                          descriptor_path=str(control_path), descriptor_identity=stamp or ())


def _is_loopback(host: str) -> bool:
    """True only for a literal loopback ADDRESS, or the exact name ``localhost``.

    An IP literal is decided by the stdlib (``127.0.0.0/8``, ``::1``, and their
    zone/bracket spellings), never by string prefixes: ``127.0.0.1.evil.com`` is a
    NAME, and ``0x7f.1`` is not one this reader will guess at. Resolution is
    deliberately NOT attempted — a name that resolves to loopback today can resolve
    elsewhere on the next lookup, so only ``localhost`` (which every platform pins to
    loopback) is accepted by name. Everything else is refused.
    """
    import ipaddress

    candidate = str(host or "").strip().strip("[]")
    if not candidate:
        return False
    if candidate.lower() == "localhost":
        return True
    candidate = candidate.split("%", 1)[0]      # drop an IPv6 zone id
    try:
        return ipaddress.ip_address(candidate).is_loopback
    except ValueError:
        return False


# The engine's typed live-message outcomes (``LiveMessageOutcome``): the two
# positive boundaries plus the four typed non-deliveries. Mirrored 1:1 by
# ``delegate_message``; the host adds only its own ``not_found`` vocabulary.
LIVE_MESSAGE_OUTCOMES = frozenset({
    "delivered", "accepted", "rejected", "not_active", "unsupported", "delivery_unknown",
})


class ClaudexorGateway(ClaudexorUploadGateway, ClaudexorMaintenanceGateway, ClaudexorObservationGateway,
                       ClaudexorThreadGateway):
    """Thin typed client over the Claudexor ``/v2`` control API."""

    def __init__(self, endpoint: Optional[DaemonEndpoint] = None, *, home: Optional[pathlib.Path] = None):
        self._endpoint = endpoint if endpoint is not None else discover_daemon(home)
        self._engine_version = ""
        self._engine_build_sha = ""
        self._store_identity = ""
        # trust_env=False: a shell HTTP(S)_PROXY must never be able to intercept the
        # loopback control plane (the bearer token rides these requests).
        self._client = httpx.Client(
            base_url=f"http://{self._endpoint.host}:{self._endpoint.port}",
            timeout=httpx.Timeout(_READ_TIMEOUT_SEC, connect=_CONNECT_TIMEOUT_SEC),
            trust_env=False,
            headers={
                "Authorization": f"Bearer {self._endpoint.token}",
                PROTOCOL_HEADER: str(CLAUDEXOR_PROTOCOL_MAJOR),
                "Content-Type": "application/json",
            },
        )

    # -- lifecycle -------------------------------------------------------------

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            log.debug("Claudexor client close failed", exc_info=True)

    def __enter__(self) -> "ClaudexorGateway":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    @property
    def engine_version(self) -> str:
        return self._engine_version

    @property
    def engine_build_sha(self) -> str:
        return self._engine_build_sha

    @property
    def store_identity(self) -> str:
        return metadata.current_store_identity(self)

    # -- transport -------------------------------------------------------------

    @timed_phase("custody_daemon_request", within="release_task_runs")
    def _request(self, method: str, path: str, *, json_body: Any = None,
                 headers: Optional[Dict[str, str]] = None,
                 timeout_sec: Optional[float] = None,
                 content_body: Optional[bytes] = None, raw_bytes: bool = False,
                 expect_status: Any = None) -> Any:
        # ``timeout_sec`` replaces the client's read default for THIS call only, for a
        # caller that is bounding ITSELF — today every `delegate_wait` poll, each asking
        # for what its window has left, floored at ``SHORT_POLL_TIMEOUT_SEC`` and never
        # raised above the default (``delegate_progress.poll_bound``). The caller's
        # bound applies to connect as well as read/write/pool phases. HTTPX treats
        # these as phase-local, so strict total budgeting happens in bounded_poll.
        # Absent, the call is not passed at all rather than passed as None — httpx reads
        # an explicit ``timeout=None`` as "no timeout", which is the opposite of the
        # default it would otherwise inherit.
        response = None
        started = time.monotonic()
        try:
            # Preserve received headers even when decoding or reading the body
            # fails. In particular, a 401/403 must survive a later read timeout.
            payload = {"content": content_body} if content_body is not None else {"json": json_body}
            with self._client.stream(method, path, **payload,
                                     headers=headers or None, **_request_timeout(timeout_sec)) as response:
                response.read()
        except httpx.HTTPError as exc:
            retryable = (isinstance(exc, _OBSERVATION_RETRYABLE_ERRORS)
                         and (response is None or response.status_code < 400))
            # Only the code-owned endpoint family: no query, IDs, paths or exception URL.
            parts = path.split("?", 1)[0].split("/", 3)
            endpoint = "/".join(parts[:3]) + ("/..." if len(parts) > 3 else "")
            raise ClaudexorUnavailable(
                "daemon_unreachable",
                f"Claudexor control {method} {endpoint} failed after "
                f"{time.monotonic() - started:.3f}s: {type(exc).__name__}",
                status_code=response.status_code if response is not None else 0,
                observation_timeout=retryable,
                observation_reason=_observation_reason(exc) if retryable else "",
            ) from exc
        if response.status_code >= 400:
            raise self._problem(response, method)
        if expect_status is not None and response.status_code not in (  # a contract naming its statuses (#5147)
                expect_status if isinstance(expect_status, tuple) else (expect_status,)):
            raise ClaudexorUnavailable("unexpected_status", f"Claudexor answered {method} with HTTP "
                                       f"{response.status_code}, not {expect_status}", status_code=response.status_code)
        if raw_bytes:
            return response.content
        if not response.content:
            return None
        try:
            return response.json()
        except ValueError as exc:
            raise ClaudexorUnavailable(
                "malformed_response",
                f"Claudexor returned a non-JSON body for {method} {path}: {exc}",
                status_code=response.status_code,
            ) from exc

    def _problem(self, response: httpx.Response, method: str = "") -> ClaudexorUnavailable:
        """Keep ControlProblem authority; nested lookup causes are diagnostics only."""
        code = f"http_{response.status_code}"
        message = response.text[:500]
        context: Dict[str, Any] = {}
        required_actions: tuple[str, ...] = ()
        try:
            body = response.json()
        except ValueError:
            body = None
        if isinstance(body, dict):
            code = str(body.get("code") or code)
            message = str(body.get("message") or message)
            raw_context = body.get("context")
            context = raw_context if isinstance(raw_context, dict) else {}
            # The daemon serializes `requiredActions` at the ControlProblem TOP LEVEL
            # (`daemon-server` projects the field beside code/message; `problem-safety`
            # bounds the wire list to at most 16 redacted strings of at most 512 chars).
            # It is deliberately NOT read from `context`: no producer puts it there, and
            # a context sniff would resurrect the exact had-it-both-ways bug the reset
            # classification below documents. The bound is mirrored so a foreign body
            # cannot balloon the retained tuple.
            raw_actions = body.get("requiredActions")
            if isinstance(raw_actions, list):
                required_actions = tuple(
                    str(item)[:512] for item in raw_actions[:16]
                    if isinstance(item, str) and item
                )
        # The CODE decides, exactly as every other classification on this seam does.
        # Sniffing `context` for a reset key on ANY code had it both ways: an unrelated
        # refusal that happened to carry one, an `idempotency_conflict` say, was announced
        # as a spent subscription window and retried on a timer. So a reset key is read
        # only inside a window code, and there only the pool's own `resetsAt` says whether
        # it is a timer at all. Since engine 6.3.0 the catalog GET projects the pool's own
        # problem, so a dated pool refusal there arrives as the window class; every GET
        # caller catches the base class, and an undated one still yields the plain class.
        error = (_window_exhausted_refusal(code, message, context.get("resetsAt"),
                                          status_code=response.status_code)
                or ClaudexorUnavailable(code, message, status_code=response.status_code,
                                        required_actions=required_actions))
        error.problem = body if isinstance(body, dict) else {"code": code, "message": message}
        error.required_actions = required_actions  # a dated quota refusal carries the same ControlProblem actions
        note_problem_provenance(response, body, error)
        error.retry_after = response.headers.get("Retry-After", "")
        if method == "GET" and response.status_code == 503 and code in DAEMON_BUSY_CODES:
            error.observation_timeout, error.observation_reason, error.observation_answered = True, code, True
        if isinstance(context.get("cause"), dict):
            facts = {key: context[key] for key in ("stage", "cause", "preflight") if key in context}
            error.reported_cause = run_failure_cause({"safeMessage": json.dumps(facts, ensure_ascii=False)})
        tag_absent_run_read(response, error)  # a 404 run read names its caller; it proves nothing about the run
        return error

    # -- operations ------------------------------------------------------------

    def handshake(self, *, timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        """Negotiate protocol major and enforce the minimum engine version.

        ``timeout_sec`` bounds this call the way ``get_run`` is bounded: a caller
        holding a clamped window pays for the OPENING round trip out of that window,
        so an unbounded handshake could spend it before the window began.
        """
        body = self._request(  # the store identity is an opt-in extension of the handshake
            "POST", "/v2/handshake", timeout_sec=timeout_sec, headers=metadata.STORE_IDENTITY,
            json_body={"protocolMajor": CLAUDEXOR_PROTOCOL_MAJOR, "client": "ouroboros"},
        )
        if not isinstance(body, dict):
            raise ClaudexorUnavailable("malformed_response", "handshake did not return an object")
        if not body.get("compatible") or int(body.get("protocolMajor") or 0) != CLAUDEXOR_PROTOCOL_MAJOR:
            raise ClaudexorUnavailable(
                "protocol_incompatible",
                f"Claudexor refused protocol major {CLAUDEXOR_PROTOCOL_MAJOR}: {body!r}",
            )
        engine = body.get("engine") if isinstance(body.get("engine"), dict) else {}
        version = str(engine.get("version") or "")
        if not engine_at_least(version, CLAUDEXOR_MIN_VERSION):
            raise ClaudexorUnavailable(
                "engine_too_old",
                f"Claudexor {version or 'unknown'} is older than the required {CLAUDEXOR_MIN_VERSION}",
            )
        self._engine_version = version
        self._engine_build_sha = str(engine.get("sha") or "")
        metadata.remember_handshake(self, body)
        return body

    def agent_capabilities(self, *, timeout_sec: Optional[float] = None,
                           include_attachment_input_limits: bool = False) -> Dict[str, Any]:
        body = self._request("GET", "/v2/agent-capabilities",
                             **({"headers": metadata.ATTACHMENT_INPUT_LIMITS} if include_attachment_input_limits else {}),
                             **({"timeout_sec": timeout_sec} if timeout_sec is not None else {}))
        return body if isinstance(body, dict) else {}

    def daemon_status(self, *, timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        """Engine-owned memory observations; old engines may refuse with 404."""
        body = self._request("GET", "/v2/daemon/status", timeout_sec=timeout_sec)
        return body if isinstance(body, dict) else {}

    def ask_input_limits(self, *, capabilities: Optional[dict] = None) -> Dict[str, Dict[str, Any]]:
        """Declared native text limits with the engine's ordinary ASK framing.

        This catalog projection covers initial attempts, including thread turns.
        Missing/unknown units or framing remain unknown, never a model window.
        """
        catalog = self.agent_capabilities() if capabilities is None else capabilities
        return catalog_ask_limits(self, catalog)

    # Model operations use the same private control transport, not Agent runs
    # or the redacted/size-capped artifact surface. Callers own all admission,
    # waiting, billing and explicit acknowledgement. The engine owns account
    # choice; this client preserves the caller's Auto/pin request verbatim.

    def list_model_sources(self, *, view: Optional[str] = None, timeout_sec: Optional[float] = None,
                           include_input_classes: bool = False) -> Dict[str, Any]:
        """Return the engine's opaque source ids and credential-harness bindings."""
        path = "/v2/model-sources"
        query = {"view": view} if view is not None else {}
        if include_input_classes:
            query["includeInputClasses"] = "true"
        if query:
            path += "?" + urlencode(query)
        return _model_object(self._request("GET", path, **({"timeout_sec": timeout_sec} if timeout_sec is not None else {})))

    def list_source_models(self, source: str,
                           credential_profile_id: Optional[str] = None, *,
                           requested_model: Optional[str] = None,
                           timeout_sec: Optional[float] = None,
                           view: Optional[str] = None, include_admission: bool = False,
                           credit_client: str = "", include_model_limits: bool = False) -> Dict[str, Any]:
        """Preserve the exact-profile catalog envelope; an omitted pin means engine Auto. With ``include_model_limits``
        a row may state the limits a login's last answer gave, marked by its own ``limitsObservation``."""
        path = f"/v2/model-sources/{quote(str(source), safe='')}/models"
        query = {}
        if view is not None:
            query["view"] = view
        if credential_profile_id is not None:
            query["credentialProfileId"] = credential_profile_id
        if requested_model is not None:
            query["requestedModel"] = requested_model
        if include_admission:
            query["includeAdmission"] = "true"
        if credit_client:
            query["creditClient"] = credit_client
        if include_model_limits:
            query["includeModelLimits"] = "true"
        if query:
            path += "?" + urlencode(query)
        return _model_object(self._request("GET", path, **({"timeout_sec": timeout_sec} if timeout_sec is not None else {})))

    def upload_model_request(self, request: Dict[str, Any] | bytes, *, idempotency_key: str,
                             sha256: str = "", size_bytes: int | None = None, remaining=None) -> Dict[str, Any]:
        """Upload exact request JSON without spending a generation or logging content.

        Stage keys derive from the caller's invocation identity, never the prompt.
        An explicit retry can finish an uploaded/finalized handle after a lost
        reply. A cancelled or still-writing upload remains a typed refusal; this
        method never creates another upload or inference to hide that outcome.
        Bytes carry the physical candidate's already-validated digest and size;
        dictionary callers (including image generation) retain JSON preparation here.
        """
        key = _model_idempotency_key(idempotency_key)
        if isinstance(request, bytes):
            data = request
            if not re.fullmatch(r"[0-9a-f]{64}", sha256) or size_bytes != len(data):
                raise ClaudexorUnavailable("invalid_model_payload", "Prepared request needs its exact digest and size")
        elif isinstance(request, dict):
            try:
                data = json.dumps(request, ensure_ascii=False, allow_nan=False,
                                  sort_keys=True, separators=(",", ":")).encode("utf-8")
            except (TypeError, ValueError, UnicodeError) as exc:
                raise ClaudexorUnavailable("invalid_model_payload", "Model request is not valid JSON") from exc
            sha256, size_bytes = hashlib.sha256(data).hexdigest(), len(data)
        else:
            raise ClaudexorUnavailable("invalid_model_payload", "Model request must be a JSON object")
        digest = "sha256:" + sha256
        stage_key = hashlib.sha256(key.encode("utf-8")).hexdigest()

        created = _model_object(self._upload_request(
            "open", "POST", "/v2/uploads",
            json_body={"purpose": "model", "kind": "file", "mime": "application/json",
                       # Bind create's existing metadata identity to the bytes too:
                       # equal length alone would let an open upload change payload.
                       "name": f"model-request-{digest.removeprefix('sha256:')}.json",
                       "sizeBytes": size_bytes},
            headers={"Idempotency-Key": f"model-upload-{stage_key}"}, **upload_timeout(remaining),
        ))
        upload_id = created.get("uploadId")
        if not isinstance(upload_id, str) or not upload_id:
            raise ClaudexorUnavailable("malformed_response", "Model upload returned no upload id")
        path = f"/v2/uploads/{quote(upload_id, safe='')}"
        try:
            status = _model_object(self._upload_request("state", "GET", path, **upload_timeout(remaining)))
        except ClaudexorUnavailable as exc:
            if exc.status_code != 404 or exc.code != "upload_not_found":
                raise
            # Finalize removes the upload handle but retains its idempotent receipt.
        else:
            if status.get("uploadId") != upload_id:
                raise ClaudexorUnavailable("malformed_response", "Model upload status identity mismatch")
            if status.get("state") == "open":
                self.put_upload_bytes(upload_id, data, **upload_timeout(remaining))
            elif status.get("state") != "uploaded":
                raise ClaudexorUnavailable("model_upload_unavailable", "Model upload is not ready for finalization")
        resource = _model_object(self._upload_request(
            "finalize", "POST", f"{path}/finalize", json_body={"expectedSha256": digest},
            headers={"Idempotency-Key": f"model-finalize-{stage_key}"}, **upload_timeout(remaining),
        ))
        if resource.get("purpose") != "model":
            raise ClaudexorUnavailable("resource_purpose_mismatch", "Model upload returned an Agent attachment")
        ref = _model_payload_ref({name: resource.get(name) for name in ("resourceId", "sha256", "sizeBytes")})
        if ref["sha256"] != digest or ref["sizeBytes"] != size_bytes:
            raise ClaudexorUnavailable("model_payload_integrity_error", "Finalized model request differs from uploaded bytes")
        return ref

    def create_model_operation(self, request_ref: Dict[str, Any], *,
                               idempotency_key: str, capture_failure_evidence: bool = False,
                               capture_effort_evidence: bool = False, include_model_limits: bool = False,
                               credit_approval: Optional[dict] = None, timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        """Create or rejoin exactly one caller-identified generation; never mint a retry key. The result's shape
        (``include_model_limits``: its ``modelLimits``) is chosen here; its own read takes no parameter."""
        return self._post_model_operation("/v2/model-operations", request_ref, idempotency_key,
                                          capture_failure_evidence, capture_effort_evidence, include_model_limits, credit_approval, timeout_sec)

    def lookup_model_operation(self, request_ref: Dict[str, Any], *, idempotency_key: str,
                               credit_approval: Optional[dict] = None, capture_failure_evidence: bool = False,
                               capture_effort_evidence: bool = False, include_model_limits: bool = False,
                               timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        """Read an exact previously accepted create on an engine declaring this noncreating POST; every choice of that
        create is repeated, for the engine compares them with the ones its key was first used with."""
        return self._post_model_operation(MODEL_OPERATION_LOOKUP_PATH, request_ref, idempotency_key, capture_failure_evidence,
                                          capture_effort_evidence, include_model_limits, credit_approval, timeout_sec)

    def _post_model_operation(self, path, request_ref, idempotency_key, capture_failure_evidence,
                              capture_effort_evidence, include_model_limits, credit_approval, timeout_sec=None):
        key = _model_idempotency_key(idempotency_key)
        query = "&".join(f"{name}=true" for name, enabled in (
            ("captureFailureEvidence", capture_failure_evidence),
            ("captureEffortEvidence", capture_effort_evidence),
            ("includeModelLimits", include_model_limits)) if enabled)
        return _model_operation(self._request(
            "POST", path + (f"?{query}" if query else ""),
            json_body={"request": _model_payload_ref(request_ref),
                       **({"creditApproval": credit_approval} if credit_approval is not None else {})},
            headers={"Idempotency-Key": key, **metadata.ACCOUNT_CREDITS_DETAIL},
            **({} if timeout_sec is None else {"timeout_sec": timeout_sec}),
        ))

    def get_model_operation(self, operation_id: str, *,
                            timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        return _model_operation(self._request(
            "GET", f"/v2/model-operations/{quote(str(operation_id), safe='')}",
            timeout_sec=timeout_sec, headers=metadata.ACCOUNT_CREDITS_DETAIL,
        ), operation_id)

    def get_model_result(self, operation_id: str, *, expected_ref: Dict[str, Any],
                         timeout_sec: Optional[float] = None,
                         raw_bytes: bool = False) -> Dict[str, Any] | bytes:
        """Verify the complete result against ready custody; no ACK, redaction or caps.
        Failure preserves the handle: re-read this operation, never regenerate.
        The caller ACKs after retaining the result under its own custody contract.
        ``raw_bytes`` keeps exact JSON encoding; size, digest, UTF-8 and object checks apply.
        """
        ref = _model_payload_ref(expected_ref)
        data = self._request(
            "GET", f"/v2/model-operations/{quote(str(operation_id), safe='')}/result",
            timeout_sec=timeout_sec, raw_bytes=True,
        )
        if len(data) != ref["sizeBytes"] or "sha256:" + hashlib.sha256(data).hexdigest() != ref["sha256"]:
            raise ClaudexorUnavailable("model_payload_integrity_error", "Model result does not match its size and SHA-256")
        try:
            body = json.loads(data.decode("utf-8", errors="strict"), parse_constant=_reject_json_constant)
        except (ValueError, UnicodeError) as exc:
            raise ClaudexorUnavailable("malformed_response", "Model result is not valid UTF-8 JSON") from exc
        body = _model_object(body)
        return data if raw_bytes else body

    def acknowledge_model_result(self, operation_id: str, sha256: str, *, timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        """Acknowledge only the exact result the caller has retained; no implicit ACK."""
        return _model_operation(self._request(
            "POST", f"/v2/model-operations/{quote(str(operation_id), safe='')}/ack",
            json_body={"sha256": sha256}, timeout_sec=timeout_sec,
        ), operation_id)

    def cancel_model_operation(self, operation_id: str, *, reason_code: str = "", timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        """Request cancellation; the returned engine lifecycle, not this POST, proves settlement."""
        control = {"action": "cancel"}
        if reason_code:
            control["reasonCode"] = reason_code
        return _model_operation(self._request(
            "POST", f"/v2/model-operations/{quote(str(operation_id), safe='')}/control",
            json_body=control, timeout_sec=timeout_sec,
        ), operation_id)

    def harnesses(self, *, include_attachment_input_limits: bool = False) -> List[Dict[str, Any]]:
        """GET /v2/harnesses — per-harness status rows WITH the full manifest.

        The agent-capability catalog is a derived projection that deliberately
        drops the manifest's transport flags (``json_schema_output``,
        ``interactive``); this is the surface that still carries them, so
        these transport questions are asked here. The catalog's explicit
        ``inputLimits`` projection separately includes engine ASK framing.
        """
        body = self._request("GET", "/v2/harnesses",
                             **({"headers": metadata.ATTACHMENT_INPUT_LIMITS} if include_attachment_input_limits else {}))
        rows = body.get("harnesses") if isinstance(body, dict) else None
        return [row for row in (rows or []) if isinstance(row, dict)]

    def quota_state(self, *, view: Optional[str] = None, model: Optional[str] = None,
                    request_kind: Optional[str] = None, timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        """GET one quota epoch; pass resource or freshness selectors to the engine.

        Old engines may ignore/refuse a selector; claudexor_observations owns fallback.
        """
        query = {key: value for key, value in (
            ("view", view), ("model", model), ("requestKind", request_kind),
        ) if value is not None}
        body = self._request("GET", "/v2/quota" + (f"?{urlencode(query)}" if query else ""), timeout_sec=timeout_sec)
        return body if isinstance(body, dict) else {}

    def refresh_quota(self, *, target: Optional[Dict[str, str]] = None,
                      view: str = "") -> Dict[str, Any]:
        """POST /v2/quota once, returning the foreground evidence envelope."""
        return self._request(
            "POST",
            "/v2/quota" + ("?view=resources" if view == "resources" else ""),
            json_body={"target": target} if target is not None else {},
            timeout_sec=get_claudexor_quota_refresh_timeout_sec(),
        )

    def create_account_reset(self, request: Dict[str, Any], *, idempotency_key: str) -> Dict[str, Any]:
        """One explicit direct operation; replay retains the caller's exact key/body."""
        return self._request("POST", "/v2/account-resets", json_body=request,
                             headers={"Idempotency-Key": idempotency_key},
                             timeout_sec=get_claudexor_quota_refresh_timeout_sec())

    def get_account_reset(self, operation_id: str) -> Dict[str, Any]:
        return self._request("GET", f"/v2/account-resets/{quote(operation_id, safe='')}")

    def quota_snapshots(self) -> List[Dict[str, Any]]:
        snapshots = self.quota_state().get("snapshots")
        return [row for row in (snapshots or []) if isinstance(row, dict)]

    def register_project(self, root: str) -> str:
        """Register a run root and return its project id (idempotent per root).

        Claudexor answers the FIRST run against an unregistered root with
        404 ``project_not_registered``, so registration is a required step, not an
        optimization. Re-registering an existing root returns the existing id.
        """
        return self.project_registration(root)[0]

    def project_registration(self, root: str) -> Tuple[str, Optional[bool]]:
        answer = self.project_registration_receipt(root)
        return answer["id"], answer["created"]

    def remove_project(self, project_id: str) -> Dict[str, Any]:
        """Retire a project registration. Non-destructive: artifacts are retained."""
        body = self._request("DELETE", f"/v2/projects/{project_id}")
        return body if isinstance(body, dict) else {}

    def find_project_id(self, root: str) -> str:
        body = self._request("GET", "/v2/projects")
        target = str(root)
        for row in (body or {}).get("projects") or [] if isinstance(body, dict) else []:
            if isinstance(row, dict) and str(row.get("root") or "") == target:
                return str(row.get("id") or "")
        return ""

    @property
    def trust_source_named(self) -> bool:
        """Does a scoped trust answer here name its ``source`` (``CLAUDEXOR_TRUST_SOURCE_MIN_VERSION``, a validated release)?"""
        return engine_at_least(self.engine_version, CLAUDEXOR_TRUST_SOURCE_MIN_VERSION, release=True)

    def ensure_full_access(self, root: str, *, temporary: bool = False) -> Dict[str, Any]:
        """Create a missing scoped full grant; the caller owns when to request it.

        A daemon that names ``source`` distinguishes absence (``default``, grant)
        from an explicit refusal (``file``). An older daemon omits ``source``;
        the file list still distinguishes them, and its path stays authoritative
        when a legacy record has no repoRoot. ``temporary`` (razzant/claudexor#772) selects the read-only check on a
        source-naming engine: delegated requests may run without a record, but a written choice decides. The caller
        selects this check for its own temporary scope or a later send whose preparation already ran.
        """
        target = str(root)
        body = self._request("GET", f"/v2/trust?repoRoot={quote(target, safe='')}")
        entries = body.get("entries") if isinstance(body, dict) else None
        if not isinstance(entries, list) or len(entries) != 1:
            raise ClaudexorUnavailable("malformed_response", "Scoped trust lookup returned no unique state")
        state = _trust_state(entries[0])
        if state["repoRoot"] != target:
            raise ClaudexorUnavailable("malformed_response", "Scoped trust lookup returned a different root")
        refusal = ClaudexorUnavailable(
            "trust_full_access_required", "Full access is disabled for this scope; its existing choice was preserved. "
            "Lower this call with access=workspace_write or select Workspace write on the actor row.",
            status_code=403,
        )
        source = state.get("source")
        if temporary and self.trust_source_named:
            if source not in ("file", "default") or (source == "default" and state["allowFullAccess"]):
                raise ClaudexorUnavailable("malformed_response", "Scoped trust lookup named no consistent source; "
                                           "nothing was granted")
            if source == "file" and not state["allowFullAccess"]:
                raise refusal
            return state
        if state["allowFullAccess"]:
            return state
        # An unrecognized source keeps the list: only the two named values skip it.
        if source == "file":
            raise refusal
        if source != "default":
            body = self._request("GET", "/v2/trust")
            entries = body.get("entries") if isinstance(body, dict) else None
            if not isinstance(entries, list):
                raise ClaudexorUnavailable("malformed_response", "Trust listing returned no entries")
            for entry in entries:
                entry = _trust_state(entry)
                if entry["path"] == state["path"]:
                    if entry["allowFullAccess"]:
                        return entry
                    raise refusal
        granted = _trust_state(self._request(
            "POST", "/v2/trust", json_body={"repoRoot": target, "allowFullAccess": True},
        ))
        if (granted["repoRoot"] != target or granted["path"] != state["path"]
                or not granted["allowFullAccess"]):
            raise ClaudexorUnavailable("malformed_response", "Trust update did not confirm full access for this scope")
        return granted

    def start_run(self, request: Dict[str, Any], *, idempotency_key: str = "") -> Dict[str, Any]:
        """POST /v2/runs with a caller-built, schema-valid request body.

        The logical invocation key and exact request replay one accepted run.
        Host-owned thread bindings use the same producer and recovery identity.
        Its receipt names the admitting store (``storeId``) when the engine has one.
        """
        if request.get("_thread_id"):
            from ouroboros.review_thread_continuity import start_review_thread_turn

            return start_review_thread_turn(self, request["_thread_id"], request,
                                            idempotency_key=str(idempotency_key))
        wire_key, sent_body = str(idempotency_key or "") or uuid.uuid4().hex, dict(request)
        from ouroboros.gateways.claudexor_start_claims import RUN, routed

        if (claimed := routed(wire_key)) is not None:  # this start creates only through its saved claim (#5147)
            return claimed(self, RUN, None, sent_body)
        before_gen, before_store = pre_admission_continuation_snapshot(self, sent_body)
        try:
            body = self._request(
                "POST", "/v2/runs", json_body=sent_body,
                headers={"Idempotency-Key": wire_key, **metadata.STORE_IDENTITY},
            )
        except ClaudexorUnavailable as error:  # a start refused on a limit asks the subscription census for a read
            tag_unsent_create(self, error, str(idempotency_key or ""))
            if before_gen is not None:
                tag_pre_admission_continuation_rejection(
                    self, error, request=sent_body, idempotency_key=wire_key,
                    before_generation=before_gen, before_store=before_store)
            from ouroboros.subscription_census import note_limit_failure
            note_limit_failure(error.code, getattr(error, "problem", None))
            raise
        if not isinstance(body, dict):
            raise ClaudexorUnavailable("malformed_response", "run start returned no handle")
        return body

    def get_run(self, run_id: str, *, timeout_sec: Optional[float] = None, timeline_facts: bool = False) -> Dict[str, Any]:
        body = self._request("GET", f"/v2/runs/{run_id}{self.TIMELINE_FACTS_QUERY if timeline_facts else ''}",
                             timeout_sec=timeout_sec, headers=metadata.RUN_DETAIL_HEADERS)
        return body if isinstance(body, dict) else {}

    def open_run_events(self, run_id: str, after_seq: int) -> Any:
        """``GET /v2/runs/:id/events`` resumed after ``after_seq``: an open SSE stream with no read bound (``gateways.claudexor_run_events`` reads it)."""
        return self._client.stream("GET", f"/v2/runs/{run_id}/events", headers={"Last-Event-ID": str(int(after_seq))}, timeout=httpx.Timeout(None, connect=_CONNECT_TIMEOUT_SEC))

    @timed_phase("custody_daemon_request", within="release_task_runs")
    def get_run_artifact(self, run_id: str, path: str, *, timeout_sec: Optional[float] = None) -> bytes:
        """GET /v2/runs/:id/artifacts/<path> — the FULL artifact body, raw bytes (``timeout_sec``: ``_request_timeout``).

        The run detail's ``primaryOutput.text`` is a bounded 256 KiB PREVIEW
        (control-api ``PRIMARY_OUTPUT_PREVIEW_BYTES``) with ``bytes``/``truncated``
        beside it; this route is where the full file actually lives. The engine serves
        text artifacts through ``redactSecrets`` (so the served length may differ from
        the on-disk ``bytes`` when a secret was rewritten), refuses credential-shaped
        files with a typed 409, caps text at 4 MiB with a 413, and answers a
        retention-reclaimed run with a 410 tombstone — all of which surface here as
        typed ``ClaudexorUnavailable`` refusals, never as a silent empty body.
        """
        try:
            response = self._client.request(
                "GET", f"/v2/runs/{quote(str(run_id), safe='')}/artifacts/{quote(str(path), safe='/')}", **_request_timeout(timeout_sec))
        except httpx.HTTPError as exc:
            raise ClaudexorUnavailable(
                "daemon_unreachable",
                f"Claudexor daemon unreachable: {type(exc).__name__}: {exc}",
            ) from exc
        if response.status_code >= 400:
            raise self._problem(response)
        return response.content

    @timed_phase("custody_daemon_request", within="release_task_runs")
    def stream_run_artifact(self, run_id: str, path: str, sink: Any, *,
                            expected: Dict[str, Any] | None = None, timeout_sec: float | None = None) -> Dict[str, Any]:
        """Stream exact run bytes into a caller-owned temporary file.

        The caller publishes only after this read verifies the manifest identity.
        HTTP refusals and partial streams never become an empty successful file;
        the existing small diagnostic-artifact reader keeps its bytes contract.
        """
        digest, size = hashlib.sha256(), 0
        response = None
        try:
            with self._client.stream(
                "GET", f"/v2/runs/{quote(str(run_id), safe='')}/artifacts/{quote(str(path), safe='/')}",
                **_request_timeout(timeout_sec),
            ) as response:
                if response.status_code >= 400:
                    response.read()
                    raise self._problem(response)
                for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                    sink.write(chunk)
                    digest.update(chunk)
                    size += len(chunk)
        except httpx.HTTPError as exc:
            retryable = (isinstance(exc, _OBSERVATION_RETRYABLE_ERRORS)
                         and (response is None or response.status_code < 400))
            raise ClaudexorUnavailable(
                "daemon_unreachable", f"Claudexor artifact read failed: {type(exc).__name__}",
                status_code=response.status_code if response is not None else 0,
                observation_timeout=retryable,
                observation_reason=_observation_reason(exc) if retryable else "",
            ) from exc
        measured = {"size": size, "sha256": digest.hexdigest()}
        if expected is not None:
            want_size = expected.get("sizeBytes", expected.get("size"))
            want_hash = str(expected.get("sha256") or "").removeprefix("sha256:")
            if (want_size is not None and want_size != size) or want_hash != measured["sha256"]:
                raise ClaudexorUnavailable("artifact_integrity_error", "Run artifact differs from its captured manifest")
        return measured

    def apply_run(self, run_id: str, request: Dict[str, Any], *, idempotency_key: str) -> Dict[str, Any]:
        """Apply the existing run product; the caller retains intent and custody."""
        return _model_object(self._request(
            "POST", f"/v2/runs/{quote(str(run_id), safe='')}/apply", json_body=request,
            headers={"Idempotency-Key": idempotency_key},
        ))

    def decide_run(self, run_id: str, request: Dict[str, Any], *, idempotency_key: str) -> Dict[str, Any]:
        """Submit an explicit disposition through the existing engine decision route."""
        body = self._request("POST", f"/v2/runs/{quote(str(run_id), safe='')}/decision", json_body=request,
                             headers={"Idempotency-Key": idempotency_key})
        if not isinstance(body, dict):
            raise ClaudexorUnavailable("malformed_response", "Run decision returned a non-object response")
        return body

    def run_result_taken_supported(self) -> bool:
        """Does the serving engine's own decision vocabulary (``GET /v2/agent-capabilities``
        ``runDecisionActions``) name ``taken``? Presence decides, never a version."""
        actions = self.agent_capabilities().get("runDecisionActions")
        return isinstance(actions, list) and "taken" in actions

    def take_run_result(self, run_id: str, *, idempotency_key: str) -> Dict[str, Any]:
        """Tell the engine its caller holds this terminal patch result whole (Claudexor's ``taken``
        decision): its copy then follows ordinary retention. The wire spelling lives here alone."""
        return self.decide_run(run_id, {"action": "taken", "reason": "captured_result"},
                               idempotency_key=idempotency_key)

    def answer_interaction(self, run_id: str, interaction_id: str,
                           answers: List[Dict[str, Any]], *,
                           timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        """POST /v2/runs/:id/interactions/:iid/answer — deliver one answer set.

        Transport, not translation: ``answers`` rows are already the strict
        ``ControlInteractionAnswerRequest`` wire shape (``questionId`` / ``selectedLabels`` /
        ``freeText``). The engine returns ``ControlInteractionAnswerResponse`` directly on
        success; at 404/409 its error serializer moves ``accepted`` and the refusal status
        into the ``context`` of a generic ``http_<status>`` ControlProblem and keeps
        ``message`` on top. That envelope and a legacy top-level reply both return the typed
        answer: ``already_resolved`` is an answer fact, not an outage. Transport failures, an
        untyped 404 (``no such run``), 501 (no answer service) and every other problem raise
        ``ClaudexorUnavailable``.
        """
        path = (f"/v2/runs/{quote(str(run_id), safe='')}"
                f"/interactions/{quote(str(interaction_id), safe='')}/answer")
        try:
            response = self._client.request("POST", path,
                                            json={"answers": list(answers or [])}, **_request_timeout(timeout_sec))
        except httpx.HTTPError as exc:
            raise ClaudexorUnavailable(
                "daemon_unreachable",
                f"Claudexor daemon unreachable: {type(exc).__name__}: {exc}",
            ) from exc
        try:
            body = response.json() if response.content else None
        except ValueError:
            body = None
        if isinstance(body, dict):
            context = body.get("context")
            if (response.headers.get("content-type", "").split(";", 1)[0].strip() == "application/problem+json"
                    and body.get("code") == f"http_{response.status_code}"
                    and isinstance(context, dict) and context.get("accepted") is False
                    and context.get("status") in ("not_found", "already_resolved", "rejected")):
                body = {**context, "message": body.get("message", "")}
            if str(body.get("status") or "") in ("delivered", "not_found", "already_resolved", "rejected"):
                return body
        if response.status_code >= 400:
            raise self._problem(response)
        raise ClaudexorUnavailable(
            "malformed_response",
            f"interaction answer returned no typed status (HTTP {response.status_code})",
        )

    def send_run_message(self, run_id: str, text: str, *, idempotency_key: str,
                         expected_attempt_id: str = "",
                         timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        """POST /v2/runs/:id/messages — one live message into a running run.

        ``idempotency_key`` is REQUIRED and is the caller's message identity: the
        engine serves the route through its idempotent-delivery store, so a replay
        under the same key returns the stored receipt instead of delivering twice
        (``delegate_message`` mints it as ``message_id`` and hands it back).
        ``expected_attempt_id`` pins the live attempt when a caller holds one.

        Like ``answer_interaction`` this is transport, not translation, and it never
        goes through ``_request`` (which raises on every status >= 400): any body
        carrying a typed ``outcome`` (``LIVE_MESSAGE_OUTCOMES``) is returned as the
        ANSWER it is, whatever the HTTP status. What raises ``ClaudexorUnavailable``:
        transport failures (``daemon_unreachable``), and every refusal without a
        typed outcome — the daemon's 404 ``no such run``, the 409 idempotency
        problems (``idempotency_conflict`` / ``delivery_in_progress`` /
        ``delivery_interrupted``), 400 (malformed, secret, too long), 501 (no
        service), 5xx — each typed through ``_problem`` with its status code, so the
        verb classifies by code AND status. A 2xx without a typed outcome is
        ``malformed_response``.
        """
        path = f"/v2/runs/{quote(str(run_id), safe='')}/messages"
        payload: Dict[str, Any] = {"text": str(text)}
        if expected_attempt_id:
            payload["expectedAttemptId"] = str(expected_attempt_id)
        try:
            response = self._client.request(
                "POST", path, json=payload,
                headers={"Idempotency-Key": str(idempotency_key)}, **_request_timeout(timeout_sec))
        except httpx.HTTPError as exc:
            raise ClaudexorUnavailable(
                "daemon_unreachable",
                f"Claudexor daemon unreachable: {type(exc).__name__}: {exc}",
            ) from exc
        body: Any = None
        if response.content:
            try:
                body = response.json()
            except ValueError:
                body = None
        if isinstance(body, dict) and str(body.get("outcome") or "") in LIVE_MESSAGE_OUTCOMES:
            return body
        if response.status_code >= 400:
            raise self._problem(response)
        raise ClaudexorUnavailable(
            "malformed_response",
            f"run message returned no typed outcome (HTTP {response.status_code})",
        )

    def cancel_run(self, run_id: str, *, reason: str = "") -> Dict[str, Any]:
        control: Dict[str, Any] = {"kind": "cancel"}
        if reason:
            control["reason"] = str(reason)
        body = self._request("POST", f"/v2/runs/{run_id}/control", json_body={"control": control})
        return body if isinstance(body, dict) else {}

    # -- account surfaces (D30: read/translate only; the daemon owns ALL auth
    # logic — profiles, login jobs, device-code custody, verification) ---------

    def credential_profiles(self, *, timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        """GET /v2/credential-profiles — profiles and per-harness native rows.

        ``verification_source`` distinguishes ``local_store`` (material present,
        liveness unproven) from ``vendor`` (the vendor answered with this credential).
        All readers request typed ``verification_reason`` (e.g. Google's refusal
        of the Antigravity account where it runs, Claudexor #793). Older engines
        ignore this header and return their earlier shape unchanged."""
        body = self._request("GET", "/v2/credential-profiles", headers={PROFILE_REASONS_HEADER: "1"},
                             timeout_sec=timeout_sec)
        return body if isinstance(body, dict) else {}

    def create_credential_profile(self, harness_id: str, profile_id: str,
                                  display_name: str = "") -> Dict[str, Any]:
        request: Dict[str, Any] = {"harnessId": str(harness_id), "profileId": str(profile_id)}
        if display_name:
            request["displayName"] = str(display_name)
        body = self._request(
            "POST", "/v2/credential-profiles", json_body=request,
            headers={"Idempotency-Key": uuid.uuid4().hex},
        )
        return body if isinstance(body, dict) else {}

    def update_credential_profile(self, harness_id: str, profile_id: str,
                                  *, enabled: bool) -> Dict[str, Any]:
        """PATCH /v2/credential-profiles/:harness/:profileId — the engine's own
        Enabled toggle for a NAMED account (``{enabled}`` is the one
        user-settable routing control the profile row carries).

        Translate-only, like every account surface here: the daemon owns the
        registry row and rotation policy, and its refusal is the answer. The
        route exists on 3.5.0 engines already; unified-model engines serve the
        migrated default logins through it too, because those are ordinary
        registry rows there."""
        body = self._request(
            "PATCH",
            f"/v2/credential-profiles/{quote(str(harness_id), safe='')}"
            f"/{quote(str(profile_id), safe='')}",
            json_body={"enabled": bool(enabled)},
        )
        return body if isinstance(body, dict) else {}

    def delete_credential_profile(self, harness_id: str, profile_id: str) -> Dict[str, Any]:
        """DELETE /v2/credential-profiles/:harness/:profileId — the engine's own
        removal contract for a NAMED account.

        Ouroboros never deletes vendor credential material itself: the daemon
        owns the profile record and whatever it stored for it, so removal is a
        request to that owner and its refusal is the answer. There is no
        counterpart for a native CLI login — that account belongs to the
        vendor's own CLI, and simulating a sign-out here would claim an effect
        this process cannot have."""
        body = self._request(
            "DELETE",
            f"/v2/credential-profiles/{quote(str(harness_id), safe='')}"
            f"/{quote(str(profile_id), safe='')}",
        )
        return body if isinstance(body, dict) else {}

    def harness_models(self, harness_id: str) -> List[Dict[str, Any]]:
        """GET /v2/harnesses/:id/models — the discovered model list (owner
        directive: models are a dropdown fed by discovery, never free input)."""
        body = self._request("GET", f"/v2/harnesses/{quote(str(harness_id), safe='')}/models")
        models = body.get("models") if isinstance(body, dict) else None
        return [row for row in (models or []) if isinstance(row, dict)]

    def harness_model_catalog(self, harness_id: str, *, credential_profile_id: Optional[str] = None,
                              view: Optional[str] = None, route: Optional[str] = None,
                              include_model_families: bool = False,
                              include_model_contexts: bool = False) -> Dict[str, Any]:
        """Keep the catalog envelope; request families and windows and name a credential ``route`` (local_session or
        api_key, models foreign to it hidden) only where the operation declares each of them."""
        path = f"/v2/harnesses/{quote(str(harness_id), safe='')}/models"
        query = {}
        if view is not None:
            query["view"] = view
        if credential_profile_id is not None:
            query["credentialProfileId"] = credential_profile_id
        if route is not None:
            query["route"] = route
        for name, asked in (("includeModelFamilies", include_model_families),
                            ("includeModelContexts", include_model_contexts)):
            if asked:
                query[name] = "true"
        if query:
            path += "?" + urlencode(query)
        return _model_object(self._request("GET", path))

    def setup_job_create(self, request: Dict[str, Any], *, idempotency_key: str = "") -> Dict[str, Any]:
        body = self._request(
            "POST", "/v2/setup/jobs", json_body=dict(request),
            headers={"Idempotency-Key": str(idempotency_key or "") or uuid.uuid4().hex},
        )
        return body if isinstance(body, dict) else {}

    def active_login_jobs(self, harness: str, *, limit: int = 2) -> Dict[str, Any]:
        """GET /v2/setup/jobs — at most ``limit`` of the harness's active login jobs, as ``{"jobs": [...]}``."""
        query = urlencode({"harness": harness, "action": "login", "active": "true", "limit": limit})
        body = self._request("GET", f"/v2/setup/jobs?{query}")
        return body if isinstance(body, dict) else {}

    def setup_job_call(self, job_id: str, op: str, *, value: str = "") -> Dict[str, Any]:
        """One job-scoped call, ``/v2/setup/jobs/{id}/{op}``: ``snapshot`` (GET;
        the transient device-code/oauth_url disclosure rides it and is never
        journaled), ``cancel`` (POST), ``input`` (POST — deliver ONE line of
        user input, the claude OAuth paste-code, to a login job that awaits
        it; engine 3.3.7+), or ``reconcile`` (POST — ask the daemon to prove
        an unconfirmed termination's process group empty; supported floor 3.2.0).

        The input value is live login material, the same custody rule as the
        device code: it rides this loopback request once and is never logged,
        stored, or echoed by this client. An engine that predates the input
        route answers 404, which the caller must treat as a typed capability
        gap, not a bug.
        """
        calls = {"snapshot": ("GET", None), "cancel": ("POST", None),
                 "input": ("POST", {"value": str(value)}), "reconcile": ("POST", None)}
        if op not in calls:
            raise ValueError(f"unknown setup job op: {op!r}")
        method, payload = calls[op]
        body = self._request(method, f"/v2/setup/jobs/{quote(str(job_id), safe='')}/{op}", json_body=payload)
        return body if isinstance(body, dict) else {}

    def operations(self, *, timeout_sec: Optional[float] = None) -> List[Dict[str, Any]]:
        """The engine's implemented-route catalog, immutable per descriptor generation."""
        body = metadata.operations(self, lambda: self._request("GET", "/v2/operations", timeout_sec=timeout_sec), timeout_sec=timeout_sec)
        return metadata.listed_operations(body)

    def get_settings(self) -> Dict[str, Any]:
        """GET /v2/settings — the daemon's effective settings snapshot.

        The read half of the rotation reconcile (B3): the snapshot's
        ``harnesses`` map carries each configured harness's
        ``profileLimitAction``, so provisioning patches only what is actually
        missing instead of blind-writing every discovered harness. The route
        has served since the v2 boundary existed, so every engine past
        ``CLAUDEXOR_MIN_VERSION`` answers it.
        """
        body = self._request("GET", "/v2/settings")
        return body if isinstance(body, dict) else {}

    def patch_settings(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """POST /v2/settings — the daemon's own live settings patch (the
        write half of the rotation reconcile, D28/B3)."""
        body = self._request("POST", "/v2/settings", json_body=dict(request))
        return body if isinstance(body, dict) else {}

    def set_secret(self, name: str, value: str) -> Dict[str, Any]:
        """Store one managed secret through the daemon's non-journaled route.

        The value stays in this loopback request and is never returned or logged.
        This is transport only; callers own the choice of managed slot.
        """
        body = self._request(
            "POST", "/v2/secrets",
            json_body={"name": str(name), "value": str(value)},
        )
        return body if isinstance(body, dict) else {}


def catalog_ask_limits(gateway: Any, catalog: dict, *, strict_for: str = "") -> dict:
    """Layout skips broken declarations. On a selected harness, distinguish them from withdrawal."""
    def text(item, key):
        field = item.get(key) if isinstance(item, dict) else None
        if strict_for and (not isinstance(field, str) or not field.strip()):
            raise ValueError(f"Invalid input limit {key} for {strict_for}")
        return field if isinstance(field, str) else ""

    limits = {}
    for row in catalog.get("harnesses") or []:
        if not isinstance(row, dict) or not row.get("id") or (strict_for and row["id"] != strict_for):
            continue
        route = str(row["id"])
        values = row.get("inputLimits", [])
        if not isinstance(values, list):
            if strict_for:
                raise ValueError(f"Invalid inputLimits for {route}")
            continue
        for value in values:
            if (text(value, "scope") != "turn_text" or "askPromptBudget" not in value
                    or text(value, "unit") != "unicode_scalars"):
                continue
            framing = value["askPromptBudget"]
            if text(framing, "shape") != "ordinary_initial_attempt":
                continue
            bound, overhead = value.get("limit"), framing.get("engineOverheadMax")
            if (type(bound) is not int or bound <= 0 or type(overhead) is not int or overhead < 0
                    or not text(value, "source") or not text(value, "verified_against")):
                if strict_for:
                    raise ValueError(f"Invalid ASK text budget for {route}")
                continue
            budget = max(0, bound - overhead)
            if route not in limits or budget < limits[route]["prompt_budget"]:
                limits[route] = {**value, "askPromptBudget": dict(framing), "prompt_budget": budget,
                                 "engine_version": gateway.engine_version, "engine_build_sha": gateway.engine_build_sha}
    return limits


def _trust_state(body: Any) -> Dict[str, Any]:
    if (not isinstance(body, dict) or "repoRoot" not in body
            or (body["repoRoot"] is not None and not isinstance(body["repoRoot"], str))
            or not isinstance(body.get("path"), str) or not body["path"]
            or type(body.get("allowFullAccess")) is not bool
            or not isinstance(body.get("accessDefault"), str) or not body["accessDefault"]):
        raise ClaudexorUnavailable("malformed_response", "Trust lookup returned an invalid state")
    return body


def _model_object(body: Any) -> Dict[str, Any]:
    if not isinstance(body, dict):
        raise ClaudexorUnavailable("malformed_response", "Model transport returned a non-object response")
    return body


def _model_operation(body: Any, operation_id: Optional[str] = None) -> Dict[str, Any]:
    body = _model_object(body)
    if (not isinstance(body.get("id"), str) or not body["id"]
            or (operation_id is not None and body["id"] != operation_id)):
        raise ClaudexorUnavailable("malformed_response", "Model operation response identity mismatch")
    return body


def _model_idempotency_key(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 256:
        raise ClaudexorUnavailable("invalid_idempotency_key", "A stable caller-supplied model invocation key is required")
    return value.strip()


def _model_payload_ref(value: Dict[str, Any]) -> Dict[str, Any]:
    if (not isinstance(value, dict) or set(value) != {"resourceId", "sha256", "sizeBytes"}
            or not isinstance(value.get("resourceId"), str) or not value["resourceId"]
            or not isinstance(value.get("sha256"), str)
            or re.fullmatch(r"sha256:[a-f0-9]{64}", value["sha256"]) is None
            or type(value.get("sizeBytes")) is not int or value["sizeBytes"] < 0):
        raise ClaudexorUnavailable("model_payload_ref_invalid", "Invalid model payload reference")
    return dict(value)


def _reject_json_constant(_value: str) -> None:
    raise ValueError("Non-finite JSON number")


def pending_interactions(detail: Dict[str, Any], *, strict: bool = False) -> List[Dict[str, Any]]:
    """The run detail's live interactive questions, normalized and complete.

    ``GET /v2/runs/:id`` carries ``pendingInteractions`` — full
    ``ControlPendingInteraction`` rows with the question TEXT, header, options and
    ``multi_select``, not just the ``summary.waitingOnUser`` boolean the old wait
    kept. This is the ONE reader of that wire shape: snake_case keys out, absent
    strings normalized to ``None``/empty, rows without an interaction id dropped
    (an unanswerable row is noise, not a question). Purely shape translation — no
    truncation here; bounding belongs to the delivery layer that knows its budget.
    ``strict`` rejects malformed observations instead of silently dropping rows:
    only an actual empty list can prove there were no questions at read time. ``delivery``: ``blocking`` holds the run until answered, ``async`` (the agent keeps working) is attention; omitted/null is the legacy ``blocking``, a future kind stays verbatim (never async), a non-string is malformed.
    """
    rows = detail.get("pendingInteractions") if isinstance(detail, dict) else None
    if strict and not isinstance(rows, list):
        raise ValueError("run detail has no pendingInteractions list")
    out: List[Dict[str, Any]] = []
    for row in rows or []:
        if strict:
            if (not isinstance(row, dict) or not isinstance(row.get("interactionId"), str)
                    or not row["interactionId"] or not isinstance(row.get("questions"), list)
                    or not row["questions"]):
                raise ValueError("malformed pendingInteractions row")
            if any(row.get(key) is not None and not isinstance(row[key], str) for key in (
                    "runId", "attemptId", "harnessId", "sourceTool", "requestedAt", "timeoutAt", "delivery",
                    "deliveryState")):
                raise ValueError("malformed pendingInteractions identity, timestamp or delivery")
            for question in row["questions"]:
                if (not isinstance(question, dict) or not isinstance(question.get("id"), str)
                        or not question["id"] or not isinstance(question.get("question"), str)
                        or not isinstance(question.get("options", []), list)
                        or not isinstance(question.get("multi_select", False), bool)
                        or (question.get("header") is not None and not isinstance(question["header"], str))):
                    raise ValueError("malformed pendingInteractions question")
                if any(not isinstance(option, dict) or not isinstance(option.get("label"), str)
                       or (option.get("description") is not None and not isinstance(option["description"], str))
                       for option in question.get("options", [])):
                    raise ValueError("malformed pendingInteractions option")
        if not isinstance(row, dict):
            continue
        questions: List[Dict[str, Any]] = []
        for question in row.get("questions") or []:
            if not isinstance(question, dict):
                continue
            questions.append({
                "question_id": str(question.get("id") or ""),
                "question": str(question.get("question") or ""),
                "header": str(question.get("header") or "") or None,
                "options": [
                    {"label": str(option.get("label") or ""),
                     "description": str(option.get("description") or "") or None}
                    for option in (question.get("options") or [])
                    if isinstance(option, dict)
                ],
                "multi_select": bool(question.get("multi_select")),
            })
        interaction_id = str(row.get("interactionId") or "")
        if not interaction_id:
            continue
        out.append({
            "interaction_id": interaction_id,
            **{target: row[source] for source, target in (
                ("runId", "run_id"), ("attemptId", "attempt_id"), ("harnessId", "harness_id"),
            ) if source in row},
            "source_tool": str(row.get("sourceTool") or "") or None,
            "requested_at": str(row.get("requestedAt") or ""),
            "timeout_at": str(row.get("timeoutAt") or "") or None,
            "delivery": "blocking" if row.get("delivery") is None else row["delivery"] if isinstance(row["delivery"], str) and row["delivery"] else "malformed",
            **({"delivery_state": row["deliveryState"]}
               if isinstance(row.get("deliveryState"), str) and row["deliveryState"] else {}),
            "questions": questions,
        })
    return out


# -- applied-fact artifacts ----------------------------------------------------


@dataclass(frozen=True)
class AttemptContainment:
    """What one attempt's harness ACTUALLY ran under, as the engine recorded it.

    TWO axes, one record, because they are two different guarantees and reading only
    the first is how a `~`-redirect gets reported as a sandbox:

    ``home_isolated`` — the scoped ``HOME``. ``None`` when the attempt recorded no such
    fact at all: "unverified", which is not "verified false" and must not be collapsed
    into it by a caller reading a bare boolean. The consequence of a recorded false is a
    CANCELLATION, so absence must stay absence.

    ``boundary_mechanism`` — the OS-enforced filesystem boundary the engine APPLIED
    (``""`` when the attempt named none). Silence collapses to "no boundary" here, and
    deliberately not for the home above: an engine that reports nothing is
    indistinguishable from an engine that applied nothing, and the consequence of
    reading it that way is a DISCLOSURE rather than a refusal. That direction is safe;
    the opposite one would let an unconfined run pass as confined.

    ``confinement_unavailable_reason`` — the engine's own typed explanation for a
    missing boundary (e.g. no mechanism exists for this host), read from the SAME
    attempt artifact. Telemetry that AMPLIFIES the unconfined disclosure — never
    an admission token: an old engine that writes nothing here changes no
    decision, and a reason's presence never excuses a recorded FALSE.
    """

    attempt_id: str
    home_isolated: Optional[bool]
    home_dir: str
    boundary_mechanism: str = ""
    confinement_unavailable_reason: str = ""


def attempt_containment(run_dir: str) -> List[AttemptContainment]:
    """Read every attempt's APPLIED containment facts from the run's own artifacts.

    Claudexor writes ``harness_home_isolated`` / ``harness_home_dir`` and the applied
    boundary (``confinement_mechanism``, with ``confinement_verified_denied_path`` as
    its proof) onto ``<runDir>/attempts/<id>/attempt.yaml``. The HOME pair is projected
    onto no ``/v2`` response, so for that half this file is the only evidence a caller
    has that the confinement it asked for was applied rather than merely requested; the
    BOUNDARY half is also served on the run detail as ``candidates[].confinement`` (since
    3.3.6). The artifact is read for both, because it is where the two meet per attempt.

    The mechanism is read as an OPAQUE string. Which mechanisms exist, and on which
    hosts, is the engine's business — Ouroboros asks what was applied and never which
    OS it is sitting on, so the day a second mechanism ships this reader is unchanged.

    Empty means NO EVIDENCE, never "not isolated": the record is written when an
    attempt finishes, so a young run legitimately has none. Unreadable artifacts are
    skipped for the same reason — a caller distinguishes absence from a recorded false.
    """
    root = pathlib.Path(str(run_dir or "")) / _ATTEMPTS_REL
    try:
        attempt_dirs = sorted(entry for entry in root.iterdir() if entry.is_dir())
    except (OSError, ValueError, RuntimeError):
        return []
    import yaml  # type: ignore

    applied: List[AttemptContainment] = []
    for attempt_dir in attempt_dirs:
        try:
            record = yaml.safe_load((attempt_dir / _ATTEMPT_RECORD).read_text(encoding="utf-8"))
        except (OSError, ValueError, RuntimeError, yaml.YAMLError):
            continue
        if not isinstance(record, dict):
            continue
        raw = record.get("harness_home_isolated")
        # A mechanism is only evidence WITH its proof: 3.3.2 records the mechanism
        # beside the path the policy was executed against and refused, on this host,
        # before the harness spawned. A name on its own is the promise the applied-fact
        # block exists to replace, so it is read as no boundary at all.
        mechanism = str(record.get("confinement_mechanism") or "").strip()
        proven = str(record.get("confinement_verified_denied_path") or "").strip()
        applied.append(AttemptContainment(
            attempt_id=str(record.get("attempt_id") or attempt_dir.name),
            home_isolated=raw if isinstance(raw, bool) else None,
            home_dir=str(record.get("harness_home_dir") or ""),
            boundary_mechanism=mechanism if (mechanism and proven) else "",
            confinement_unavailable_reason=str(
                record.get("confinement_unavailable_reason") or ""
            ).strip(),
        ))
    return applied


__all__ = [
    "AttemptContainment",
    "ClaudexorGateway",
    "ClaudexorSubscriptionWindowExhausted",
    "ClaudexorUnavailable",
    "DaemonEndpoint",
    "WINDOW_EXHAUSTED_CODES",
    "attempt_containment",
    "discover_daemon",
    "discover_daemon_at",
    "engine_at_least",
    "final_attempt_facts",
    "operator_home",
    "pending_interactions",
    "run_failure_cause",
    "run_failure_error",
]
