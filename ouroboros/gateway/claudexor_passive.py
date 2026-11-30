"""Quota and account-roster reads without the full status diagnostics barrier.

Envelope types are owned by ``claudexor_contracts.py`` and re-exported from
``contracts.py``. Contract: ``docs/PASSIVE_QUOTA_READ.md``."""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from ouroboros.claudexor_observations import passive_read_error as _read_error

log = logging.getLogger(__name__)

# The roster answers only the unified account model (Claudexor 3.6.0+): named
# profiles, routing facts in the ``accountPools`` key its producer always emits.
# A well-formed roster without it is the retired pre-unified model (native rows
# in ``harnessAccounts``): a typed refusal, never an empty or malformed roster.
# Full Accounts status classifies its own roster read with the same function.
ACCOUNT_MODEL_UNSUPPORTED = "account_model_unsupported"

# ``engine_facts._control_clause`` reads the newest ``claudexor_passive_quota_read`` record in
# server.log. Visible views poll every 5 s, so only a change of verdict or error, and otherwise one
# read a minute, is that dated INFO sample; the polls between log the same line at DEBUG, which
# server.log (INFO) does not keep.
_SAMPLE_SEC = 60.0
_last_sample: tuple[float, str] | None = None
_PASSIVE_LOCK = threading.Lock()
_PASSIVE_IN_FLIGHT: dict[tuple[str, str | None, str, int], Future] = {}


def _after_fork_in_child() -> None:
    """Only the forking thread survives a fork (``OUROBOROS_WORKER_START_METHOD=fork``): a lock or Future
    from the parent has no producer here, so the child starts with a fresh lock and empty registry."""
    global _PASSIVE_LOCK, _PASSIVE_IN_FLIGHT
    _PASSIVE_LOCK, _PASSIVE_IN_FLIGHT = threading.Lock(), {}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _account_revision() -> int:
    # A worker reader (inspect_subagent) never loads the Starlette accounts module; in the server,
    # claudexor_accounts is loaded before any account write can move _ACCOUNTS_REVISION from 0.
    accounts = sys.modules.get("ouroboros.gateway.claudexor_accounts")
    return accounts.account_read_revision() if accounts is not None else 0


def _fence_accounts(payload: dict[str, Any], revision: int) -> dict[str, Any]:
    accounts = sys.modules.get("ouroboros.gateway.claudexor_accounts")
    return accounts.coherent_accounts(payload, revision) if accounts is not None else payload


def _elapsed_ms(start: float) -> int:
    return min(2_147_483_647, max(0, round((time.monotonic() - start) * 1000)))


def _object_lists(value: Any, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> bool:
    return (isinstance(value, dict)
            and all(isinstance(value.get(key), list) for key in required)
            and all(key not in value or isinstance(value[key], list) for key in optional)
            and all(isinstance(row, dict)
                    for key in required + optional for row in value.get(key, [])))


def roster_error(value: Any) -> str:
    """'' for a usable unified roster, else why the roster facet is not answered."""
    if not _object_lists(value, ("profiles",), ("accountPools",)):
        return "malformed_response"
    # An unidentifiable row is unreadable membership, not an empty roster.
    for wrapper in value["profiles"]:
        profile = wrapper.get("profile")
        if not isinstance(profile, dict) or not all(
            isinstance(profile.get(key), str) and profile[key]
            for key in ("harness_id", "profile_id")
        ):
            return "malformed_response"
        if "enabled" in profile and not isinstance(profile["enabled"], bool):
            return "malformed_response"
    if "accountPools" in value:
        return ""  # an old client's ``harnessAccounts`` carrier beside it is never read
    legacy = value.get("harnessAccounts")
    if isinstance(legacy, list) and all(
        isinstance(row, dict) and isinstance(row.get("harness_id"), str) and row["harness_id"]
        for row in legacy
    ):
        return ACCOUNT_MODEL_UNSUPPORTED
    return "malformed_response"


def _quota_error(value: Any) -> str:
    from ouroboros.claudexor_observations import quota_envelope_valid

    return "" if quota_envelope_valid(value) else "malformed_response"


def _read_facet(reader: Callable, check: Callable) -> tuple:
    start = time.monotonic()
    try:
        value = reader()
        code = check(value)
        return (None if code else value, {"code": code} if code else None, _elapsed_ms(start))
    except Exception as exc:
        return None, _read_error(exc), _elapsed_ms(start)


def _quota_read(gateway: Any, *, model: str | None = None, request_kind: str = "text") -> dict[str, Any]:
    """Legacy view negotiation after definite 400 only, never unknown transport."""
    from ouroboros.claudexor_observations import read_quota

    return read_quota(gateway, model=model, request_kind=request_kind)


def _read_quota_payload(
    *, home: Path, model: str | None = None, request_kind: str = "text",
) -> dict[str, Any]:
    """Execute one uncached passive two-facet read against ``home`` and log once."""
    from ouroboros.gateways.claudexor import ClaudexorGateway, discover_daemon_at

    global _last_sample
    start = time.monotonic()
    payload: dict[str, Any] = {
        "view": "quota",
        "profiles": {},
        "quota": [],
        "quota_absences": [],
        "unified_accounts": False,
        "reads": {"catalog": "not_read", "accounts": "not_read", "quota": "not_read"},
        "read_errors": {},
        "timings_ms": {},
    }
    discovery_start = time.monotonic()
    try:
        gateway = ClaudexorGateway(discover_daemon_at(home))
    except Exception as exc:
        payload["read_errors"]["discovery"] = _read_error(exc)
    else:
        payload["timings_ms"]["discovery"] = _elapsed_ms(discovery_start)
        with gateway:
            with ThreadPoolExecutor(max_workers=2) as pool:
                accounts_call = pool.submit(_read_facet, gateway.credential_profiles, roster_error)
                quota_call = pool.submit(
                    _read_facet, lambda: _quota_read(gateway, model=model, request_kind=request_kind), _quota_error,
                )
            for facet, call in (("accounts", accounts_call), ("quota", quota_call)):
                value, error, elapsed = call.result()
                payload["timings_ms"][facet] = elapsed
                payload["reads"][facet] = "failed" if error else "ok"
                if error:
                    payload["read_errors"][facet] = error
                elif facet == "accounts":
                    # The unchanged envelope: named identities, enablement and pool
                    # facts. No catalog/manifest filter can erase an account here.
                    payload["profiles"] = value
                    payload["unified_accounts"] = True
                else:
                    payload["quota"] = value["snapshots"]
                    payload["quota_absences"] = value.get("absences", [])
                    for key in ("resources", "availability_scope"):
                        if key in value:
                            payload[key] = value[key]
    if "discovery" not in payload["timings_ms"]:
        payload["timings_ms"]["discovery"] = _elapsed_ms(discovery_start)
    payload["timings_ms"]["total"] = _elapsed_ms(start)
    verdict, now = repr((payload["reads"], payload["read_errors"])), time.monotonic()
    sample = _last_sample is None or _last_sample[1] != verdict or now - _last_sample[0] >= _SAMPLE_SEC
    if sample:
        _last_sample = (now, verdict)
    log.log(logging.INFO if sample else logging.DEBUG,
            "claudexor_passive_quota_read reads=%s read_errors=%s timings_ms=%s",
            payload["reads"], payload["read_errors"], payload["timings_ms"])
    return payload


def _acquire_in_flight(
    key: tuple[str, str | None, str, int], *, join: bool = True,
) -> tuple[Future, bool]:
    with _PASSIVE_LOCK:
        current = _PASSIVE_IN_FLIGHT.get(key)
        if join and current is not None and not current.done():
            return current, False
        shared = Future()
        shared.set_running_or_notify_cancel()
        if current is None or current.done():
            _PASSIVE_IN_FLIGHT[key] = shared
        return shared, True


def _run_in_flight(
    key: tuple[str, str | None, str, int],
    shared: Future,
    *,
    home: Path,
    model: str | None,
    request_kind: str,
) -> None:
    try:
        result = _read_quota_payload(home=home, model=model, request_kind=request_kind)
    except BaseException as exc:
        with _PASSIVE_LOCK:
            if _PASSIVE_IN_FLIGHT.get(key) is shared:
                del _PASSIVE_IN_FLIGHT[key]
        if not shared.done():
            shared.set_exception(exc)
    else:
        with _PASSIVE_LOCK:
            if _PASSIVE_IN_FLIGHT.get(key) is shared:
                del _PASSIVE_IN_FLIGHT[key]
        if not shared.done():
            shared.set_result(result)
    finally:
        with _PASSIVE_LOCK:
            if _PASSIVE_IN_FLIGHT.get(key) is shared:
                del _PASSIVE_IN_FLIGHT[key]


def _quota_payload(
    *, model: str | None = None, request_kind: str = "text", join: bool = True,
) -> dict[str, Any]:
    """Owned-only authenticated GETs; no handshake, diagnosis, refresh or wake.

    Concurrent callers in this process for the same ``(owned_config_dir, model,
    request_kind, account_read_revision)`` join one in-flight two-facet read
    (``join=False`` starts a fresh read without reusing a pre-request flight),
    receive independent deep copies fenced against concurrent account writes,
    and never cache a completed answer.
    """
    from ouroboros.claudexor_daemon import owned_config_dir

    home = Path(owned_config_dir())
    revision = _account_revision()
    key = (str(home), model, request_kind, revision)
    shared, owner = _acquire_in_flight(key, join=join)
    if owner:
        _run_in_flight(key, shared, home=home, model=model, request_kind=request_kind)
    return _fence_accounts(copy.deepcopy(shared.result()), revision)


_DEFAULT_QUOTA_PAYLOAD = _quota_payload


async def await_quota_payload(
    *,
    revision: int | None = None,
    model: str | None = None,
    request_kind: str = "text",
    to_thread: Callable[..., Any] = asyncio.to_thread,
) -> dict[str, Any]:
    """Acquire or join the in-flight Future on the loop before dispatching worker I/O."""
    rev = _account_revision() if revision is None else revision
    if _quota_payload is not _DEFAULT_QUOTA_PAYLOAD:
        raw = (await to_thread(_quota_payload) if model is None and request_kind == "text"
               else await to_thread(lambda: _quota_payload(model=model, request_kind=request_kind)))
        return _fence_accounts(copy.deepcopy(raw), rev)
    from ouroboros.claudexor_daemon import owned_config_dir

    home = Path(owned_config_dir())
    key = (str(home), model, request_kind, rev)
    shared, owner = _acquire_in_flight(key, join=True)
    if owner:
        async def _drive() -> None:
            try:
                stub = await to_thread(
                    lambda: _run_in_flight(key, shared, home=home, model=model, request_kind=request_kind)
                )
            except BaseException as exc:
                with _PASSIVE_LOCK:
                    if _PASSIVE_IN_FLIGHT.get(key) is shared:
                        del _PASSIVE_IN_FLIGHT[key]
                if not shared.done():
                    shared.set_exception(exc)
            else:
                if not shared.done():
                    with _PASSIVE_LOCK:
                        if _PASSIVE_IN_FLIGHT.get(key) is shared:
                            del _PASSIVE_IN_FLIGHT[key]
                    shared.set_result(stub)

        driver = asyncio.ensure_future(_drive())
        driver.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
    inner = asyncio.wrap_future(shared)
    inner.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
    return _fence_accounts(copy.deepcopy(await asyncio.shield(inner)), rev)
