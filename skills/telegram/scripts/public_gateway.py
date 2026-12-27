"""Public readiness probes for the Telegram Mini App gateway."""
from __future__ import annotations

import asyncio
import enum
import ipaddress
import json
import socket
from collections.abc import Awaitable, Collection
from typing import Any, TypeVar
from urllib.parse import urlsplit

import httpx
from cloudflare_tunnel import QuickTunnel
from sidecar import GATEWAY_MARKER_HEADER

_TRYCLOUDFLARE_SUFFIX = ".trycloudflare.com"
_DOH_ENDPOINT = "https://1.1.1.1/dns-query"
_DOH_HOST = "cloudflare-dns.com"
_MAX_DOH_RESPONSE_BYTES = 32 * 1024
_MAX_DOH_ANSWERS = 64
_MAX_DOH_ADDRESSES = 4
_MAX_GATEWAY_RESPONSE_BYTES = 64 * 1024
_PUBLIC_OPERATION_TIMEOUT_SEC = 4.0
# One limit for the whole slower pass, Cloudflare's DNS and every address together: a working link needed 12.58 s
# of it on a reporter's computer (#6563).
_PUBLIC_RECOVERY_TIMEOUT_SEC = 20.0
_T = TypeVar("_T")


class _PublicProbeError(RuntimeError):
    pass


class _PublicHostAbsentError(_PublicProbeError):
    """The public resolver returned NXDOMAIN for the queried name itself."""


# Failures to observe: they say nothing about the link itself.
_OBSERVER_ERRORS = (httpx.HTTPError, asyncio.TimeoutError, OSError, _PublicProbeError)


class PublicGatewayError(RuntimeError):
    pass


class ShutdownRequested(PublicGatewayError):
    pass


def require_running(stop_event: asyncio.Event | None) -> None:
    if stop_event is not None and stop_event.is_set():
        raise ShutdownRequested("Companion shutdown was requested.")


class PublicProbeOutcome(enum.Enum):
    READY = "ready"
    UNHEALTHY_RESPONSE = "unhealthy_response"
    HOST_ABSENT = "host_absent"
    OBSERVER_UNAVAILABLE = "observer_unavailable"
    TUNNEL_EXITED = "tunnel_exited"


def _quick_tunnel_host(public_url: str) -> str:
    try:
        parsed = urlsplit(str(public_url or "").strip())
        port = parsed.port
    except ValueError as exc:
        raise PublicGatewayError("Public tunnel URL is invalid.") from exc
    host = str(parsed.hostname or "").lower()
    label = host[: -len(_TRYCLOUDFLARE_SUFFIX)] if host.endswith(_TRYCLOUDFLARE_SUFFIX) else ""
    if (
        parsed.scheme.lower() != "https"
        or parsed.netloc != host
        or port is not None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
        or not label
        or "." in label
        or len(label) > 63
        or label.startswith("-")
        or label.endswith("-")
        or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789-" for character in label)
    ):
        raise PublicGatewayError("Public tunnel URL is not an exact Cloudflare Quick Tunnel origin.")
    return host


def _is_dns_resolution_error(exc: BaseException) -> bool:
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, socket.gaierror):
            return True
        for value in current.args:
            if isinstance(value, socket.gaierror):
                return True
        current = current.__cause__ or current.__context__
    return False


async def cancel_and_drain(tasks: Collection[asyncio.Task[Any]]) -> None:
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def run_startup_operation(
    operation: Awaitable[_T],
    *,
    stop_event: asyncio.Event | None,
    timeout_sec: float,
) -> _T:
    """Bound one operation, make graceful shutdown win every race, and leave no task behind however it ends."""
    operation_task = asyncio.create_task(operation)
    tasks: set[asyncio.Task[Any]] = {operation_task}
    if stop_event is not None:
        tasks.add(asyncio.create_task(stop_event.wait()))
    try:
        await asyncio.wait(tasks, timeout=max(0.01, float(timeout_sec)), return_when=asyncio.FIRST_COMPLETED)
        require_running(stop_event)
        if not operation_task.done():
            raise asyncio.TimeoutError
        return operation_task.result()
    finally:
        await cancel_and_drain(tasks)


async def _gateway_response_ready(response: httpx.Response) -> bool:
    if response.status_code != 200 or response.headers.get(GATEWAY_MARKER_HEADER) != "1":
        return False
    total = 0
    async for chunk in response.aiter_bytes():
        total += len(chunk)
        if total > _MAX_GATEWAY_RESPONSE_BYTES:
            return False
    return True


async def _probe_gateway_normally(
    client: httpx.AsyncClient,
    public_url: str,
    *,
    timeout_sec: float,
) -> bool:
    async with client.stream(
        "GET",
        public_url,
        headers={
            "Accept": "text/html",
            "Accept-Encoding": "identity",
            "Cache-Control": "no-cache",
        },
        timeout=timeout_sec,
    ) as response:
        return await _gateway_response_ready(response)


def _is_public_unicast_ipv4(address: ipaddress.IPv4Address) -> bool:
    return address.is_global and not (
        address.is_multicast
        or address.is_reserved
        or address.is_unspecified
        or address.is_loopback
        or address.is_link_local
        or address.is_private
    )


def _parse_doh_ipv4_response(raw: bytes, host: str) -> tuple[str, ...]:
    if len(raw) > _MAX_DOH_RESPONSE_BYTES:
        raise _PublicProbeError("Cloudflare DNS response was oversized.")
    try:
        payload = json.loads(raw.decode("utf-8", "strict"))
    except (UnicodeError, ValueError, TypeError) as exc:
        raise _PublicProbeError("Cloudflare DNS response was invalid.") from exc
    if not isinstance(payload, dict):
        raise _PublicProbeError("Cloudflare DNS response had an unexpected shape.")
    status = payload.get("Status")
    if type(status) is not int or status not in (0, 3) or payload.get("TC") is not False:
        raise _PublicProbeError("Cloudflare DNS did not return a complete address or name-error response.")
    questions = payload.get("Question")
    if not isinstance(questions, list) or len(questions) != 1 or not isinstance(questions[0], dict):
        raise _PublicProbeError("Cloudflare DNS response did not bind one question.")
    question = questions[0]
    name = question.get("name")
    qtype = question.get("type")
    qclass = question.get("class", 1)  # Cloudflare's DNS JSON omits the implicit Internet class.
    if (
        not isinstance(name, str) or not name.isascii() or name.lower().removesuffix(".") != host
        or type(qtype) is not int or qtype != 1
        or type(qclass) is not int or qclass != 1
    ):
        raise _PublicProbeError("Cloudflare DNS response did not match the tunnel's IN A question.")
    answers = payload.get("Answer", [])
    if not isinstance(answers, list) or len(answers) > _MAX_DOH_ANSWERS:
        raise _PublicProbeError("Cloudflare DNS response had an invalid answer set.")
    if status == 3:
        # A CNAME can exist while its target is absent. Authority records (e.g. SOA)
        # accompany ordinary negative answers and do not assert that the host exists.
        if answers:
            raise _PublicProbeError("NXDOMAIN with answer records did not establish absence of the queried name.")
        raise _PublicHostAbsentError("Cloudflare DNS returned NXDOMAIN for the tunnel hostname.")
    addresses: list[str] = []
    for answer in answers:
        if (
            not isinstance(answer, dict)
            or type(answer.get("type")) is not int
            or answer.get("type") != 1
        ):
            continue
        try:
            address = ipaddress.IPv4Address(str(answer.get("data") or ""))
        except ipaddress.AddressValueError:
            continue
        if not _is_public_unicast_ipv4(address):
            continue
        value = str(address)
        if value not in addresses:
            addresses.append(value)
            if len(addresses) >= _MAX_DOH_ADDRESSES:
                break
    if not addresses:
        raise _PublicProbeError("Cloudflare DNS returned no usable public IPv4 address.")
    return tuple(addresses)


async def _resolve_public_ipv4_via_doh(host: str, *, timeout_sec: float) -> tuple[str, ...]:
    async with httpx.AsyncClient(
        timeout=timeout_sec,
        follow_redirects=False,
        trust_env=False,
        http2=False,
    ) as client:
        async with client.stream(
            "GET",
            _DOH_ENDPOINT,
            params={"name": host, "type": "A"},
            headers={
                "Accept": "application/dns-json",
                "Accept-Encoding": "identity",
                "Host": _DOH_HOST,
            },
            extensions={"sni_hostname": _DOH_HOST},
            timeout=timeout_sec,
        ) as response:
            content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if response.status_code != 200 or content_type != "application/dns-json":
                raise _PublicProbeError("Cloudflare DNS-over-HTTPS request failed.")
            body = bytearray()
            async for chunk in response.aiter_bytes():
                body.extend(chunk)
                if len(body) > _MAX_DOH_RESPONSE_BYTES:
                    raise _PublicProbeError("Cloudflare DNS response was oversized.")
    return _parse_doh_ipv4_response(bytes(body), host)


async def _probe_gateway_via_ipv4(
    host: str,
    address: str,
    *,
    timeout_sec: float,
) -> bool:
    try:
        parsed_address = ipaddress.IPv4Address(address)
    except ipaddress.AddressValueError as exc:
        raise _PublicProbeError("Cloudflare DNS returned an invalid IPv4 address.") from exc
    if not _is_public_unicast_ipv4(parsed_address):
        raise _PublicProbeError("Cloudflare DNS returned a non-public IPv4 address.")
    async with httpx.AsyncClient(
        timeout=timeout_sec,
        follow_redirects=False,
        trust_env=False,
        http2=False,
    ) as client:
        async with client.stream(
            "GET",
            f"https://{parsed_address}/",
            headers={
                "Accept": "text/html",
                "Accept-Encoding": "identity",
                "Cache-Control": "no-cache",
                "Host": host,
            },
            extensions={"sni_hostname": host},
            timeout=timeout_sec,
        ) as response:
            return await _gateway_response_ready(response)


async def _probe_ordinary_path(public_url: str, stop_event: asyncio.Event | None) -> PublicProbeOutcome | None:
    """The quick look every check starts with; None when it timed out or this computer's DNS failed."""
    limit = _PUBLIC_OPERATION_TIMEOUT_SEC
    async with httpx.AsyncClient(timeout=limit, follow_redirects=False, trust_env=False, http2=False) as client:
        try:
            ready = await run_startup_operation(
                _probe_gateway_normally(client, public_url, timeout_sec=limit),
                stop_event=stop_event,
                timeout_sec=limit,
            )
        except (httpx.TimeoutException, asyncio.TimeoutError):  # first: from Python 3.11 it is an OSError too
            return None
        except (httpx.HTTPError, OSError) as exc:
            return None if _is_dns_resolution_error(exc) else PublicProbeOutcome.OBSERVER_UNAVAILABLE
    return PublicProbeOutcome.READY if ready else PublicProbeOutcome.UNHEALTHY_RESPONSE


async def _probe_through_cloudflare(
    host: str, tunnel: QuickTunnel, stop_event: asyncio.Event | None,
) -> PublicProbeOutcome:
    """The one slower pass: Cloudflare's DNS, then its addresses at once. The first marker wins; an answer without it
    is kept as evidence even when the limit ends the wait for the rest."""
    limit = _PUBLIC_RECOVERY_TIMEOUT_SEC
    outcome = PublicProbeOutcome.OBSERVER_UNAVAILABLE

    async def race() -> None:
        nonlocal outcome
        addresses = await _resolve_public_ipv4_via_doh(host, timeout_sec=limit)
        require_running(stop_event)
        if tunnel.returncode is not None:
            return
        attempts = [
            asyncio.create_task(_probe_gateway_via_ipv4(host, address, timeout_sec=limit)) for address in addresses
        ]
        try:
            for attempt in asyncio.as_completed(attempts):
                try:
                    ready = await attempt
                except _OBSERVER_ERRORS:
                    continue
                outcome = PublicProbeOutcome.READY if ready else PublicProbeOutcome.UNHEALTHY_RESPONSE
                if ready:
                    return
        finally:
            await cancel_and_drain(attempts)

    try:
        await run_startup_operation(race(), stop_event=stop_event, timeout_sec=limit)
    except _PublicHostAbsentError:
        return PublicProbeOutcome.HOST_ABSENT
    except _OBSERVER_ERRORS:
        pass
    return outcome


async def probe_public_gateway_once(
    public_url: str,
    tunnel: QuickTunnel,
    *,
    stop_event: asyncio.Event | None = None,
) -> PublicProbeOutcome:
    """One check of the public link, for startup, menu retries and health alike. Only a timeout or a DNS failure of
    this computer earns the slower pass; a tunnel that exited meanwhile outranks whatever was seen."""
    require_running(stop_event)
    if tunnel.returncode is not None:
        return PublicProbeOutcome.TUNNEL_EXITED
    host = _quick_tunnel_host(public_url)
    outcome = await _probe_ordinary_path(public_url, stop_event)
    require_running(stop_event)
    if tunnel.returncode is not None:
        return PublicProbeOutcome.TUNNEL_EXITED
    if outcome is not None:
        return outcome
    outcome = await _probe_through_cloudflare(host, tunnel, stop_event)
    require_running(stop_event)
    return PublicProbeOutcome.TUNNEL_EXITED if tunnel.returncode is not None else outcome
