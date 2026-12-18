"""Host-owned sign-in for remote HTTP MCP servers (MCP authorization, revision 2026-07-28).

An HTTP/SSE server that carries no saved credential and answers ``401`` with a ``Bearer`` challenge
asks for the owner's sign-in. Its transport carries one stored bearer (``StoredBearer``): refreshed
when the recorded expiry passed or after a ``401``, under a cross-process lock with a re-read (the
listing runs in the server process, calls in workers, and public clients' refresh tokens rotate);
with no grant, a rejected refresh or a repeated ``401`` it refuses at once with ``MCPAuthRequired``,
and a ``403 insufficient_scope`` records the wider scope the next sign-in asks for, keeping the grant
for what it already allows. Nothing here opens a browser or starts a sign-in on its own; when to ask
the owner is the mind's judgment. A sign-in is two explicit steps any process may run: ``begin``
(discovery, the client, PKCE; the pending sign-in, with the issuer and endpoints it was made for, is
saved in the server's file and a later begin replaces it) and ``complete`` (the provider's return, from
the builtin return page or an address the owner pasted). One file per server holds everything:
``state/mcp/oauth/server-<id>.json``, mode 0600 in a 0700 directory; sign-out drops its tokens and
configuration cleanup removes it; a draft of another address (Settings Test) never replaces it. The
OAuth client itself (the lock, refresh, the pending sign-in and its return, registration, revocation)
is ``oauth_engine.py``; this module keeps what is MCP's: the server's file and its address binding, the
draft rule, RFC 9728 resource metadata and the issuer it names, the choice of client and its client ID
metadata documents, the transport's Bearer handling and ``MCPAuthRequired``. Only public helpers of the MCP
SDK are used: its ``OAuthClientProvider`` runs the interactive flow inside a call and forgets the expiry it learned.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import ipaddress
import logging
import os
import re
import urllib.parse
from typing import Any, Dict, Optional

import httpx

from ouroboros import config, oauth_engine
from ouroboros.net_transport import ExtraCaBundleError
from ouroboros.oauth_engine import SIGN_IN_REQUIRED, SIGNED_IN
from ouroboros.oauth_engine import parse_return  # noqa: F401 -- MCP's route, tool and tests read a paste here
from ouroboros.utils import read_json_dict, utc_now_iso

log = logging.getLogger(__name__)


class MCPAuthRequired(oauth_engine.SignInRequired):
    """The server needs the owner's sign-in; the server ran nothing for this request."""

    code = "MCP_AUTH_REQUIRED"

    def __init__(self, server_id: str, reason: str, detail: str = "") -> None:
        self.server_id = server_id
        super().__init__(reason, detail, message=(
            f"MCP_AUTH_REQUIRED: server {server_id!r} needs the owner's sign-in ({reason}"
            f"{': ' + detail if detail else ''}). Nothing ran there. The owner can press Sign in on its card in "
            f"Extensions → MCP servers, or remote_mcp_sign_in(server={server_id!r}, action='begin') (enable_tools loads it) issues "
            "a sign-in link to give them."))


NOT_SENT = "not_sent"  # the reason of a sign-in step stopped here before anything changed at the provider
_STOPPED = "Sign-in stopped before anything changed at the provider: "
BUNDLE_PLACE = "Extra certificate bundle in Settings → Host computer → Advanced"
# OpenSSL verify codes of a chain that ends at an authority this computer lacks: what a certificate bundle can fix.
_ISSUER_UNTRUSTED = frozenset({2, 18, 19, 20, 21})


def not_sent(exc: Exception) -> tuple:
    """``(words, detail)`` for a sign-in step stopped on this computer before anything changed at the provider: an
    Extra certificate bundle that cannot serve, or a refused certificate (``oauth_engine.CertificateRefused``). The
    same step, a returned address included, can run again. ``words`` is one of a few fixed sentences, the owner's next
    step included. A configured proxy does not identify which TLS hop failed. ``detail`` holds what only this computer
    should see (the file's path, the requested host, and OpenSSL's words)."""
    if isinstance(exc, ExtraCaBundleError):
        return (f"{_STOPPED}the Extra certificate bundle can't be used. Fix the file under {BUNDLE_PLACE}, then try "
                "again."), str(exc)
    detail = f"connecting to {exc.host or 'the provider'}: {exc.refusal}"
    if getattr(exc.refusal, "verify_code", None) not in _ISSUER_UNTRUSTED:
        return (f"{_STOPPED}a certificate didn’t pass its checks. Check the address and the certificate of the server "
                "or proxy before trying again."), detail
    untrusted = f"{_STOPPED}a certificate comes from an authority this computer doesn’t trust."
    if exc.bundle:
        return (f"{untrusted} If it is the provider’s private authority and you trust it, add its certificate under "
                f"{BUNDLE_PLACE}. The connection to an HTTPS proxy uses separate trust. Then try again."), detail
    return (f"{untrusted} The MCP address is http, so this sign-in doesn’t use the Extra certificate bundle. "
            "Check the provider’s or proxy’s certificate before trying again."), detail


def applies(cfg: Any) -> bool:
    """An HTTP/SSE server without a saved credential: its ``401`` Bearer challenge means sign-in."""
    return cfg.transport in ("streamable_http", "sse") and not cfg.carries_credentials()


# -- the server's file -------------------------------------------------------------------------


def _path(server_id: str):
    return config.DATA_DIR / "state" / "mcp" / "oauth" / f"server-{server_id}.json"


_FORMAT = 2  # v1 writers moved an open requirement's start to each refusal


def _upgrade(doc: Dict[str, Any]) -> Dict[str, Any]:
    record = doc.get("sign_in") or {}
    if record.get("state") == SIGN_IN_REQUIRED:
        return {**doc, "sign_in": {**record, "since": None}}
    return doc


_DRAFT: "contextvars.ContextVar[bool]" = contextvars.ContextVar("mcp_oauth_draft", default=False)


@contextlib.contextmanager
def drafting():
    """A Settings Test of an unsaved draft: it uses (and refreshes) the grant of its own address, and never
    writes over the file of another address, such as the saved server's grant beside an edited URL."""
    token = _DRAFT.set(True)
    try:
        yield
    finally:
        _DRAFT.reset(token)


def _grant(cfg: Any) -> oauth_engine.Grant:
    """The server's file as the engine's grant: bound to the server's address (a file written for another
    address of the same id is not its grant), refused with ``MCPAuthRequired``, and written unless a draft
    would replace another address's grant (a saved address always writes: Save prunes). Its authorization
    server is reached with the trust of the server itself (``mcp_headers.reads_trust``)."""
    from ouroboros.mcp_headers import reads_trust

    path = _path(cfg.id)

    def may_write(_doc: Dict[str, Any]) -> bool:
        recorded = (read_json_dict(path) or {}).get("url") if _DRAFT.get() else None
        return not recorded or recorded == cfg.url

    return oauth_engine.Grant(path=path, lock=f"mcp/oauth/server-{cfg.id}.lock", binding={"url": cfg.url},
                              refusal=functools.partial(MCPAuthRequired, cfg.id), may_write=may_write,
                              format_version=_FORMAT, upgrade=_upgrade, extra_ca=reads_trust(cfg))


def _load(cfg: Any) -> Dict[str, Any]:
    doc = oauth_engine.load(_grant(cfg))
    if demand := oauth_engine.resource_scope_requirement(doc):
        doc["resource_required_scope"] = demand  # keep a legacy 403's explicit demand even if a later 401 replaces the challenge
    return doc


def _save(cfg: Any, doc: Dict[str, Any]) -> None:
    oauth_engine.save(_grant(cfg), doc)


def _locked(cfg: Any):
    """One refresh or sign-in step at a time per server (``oauth_engine.locked``)."""
    return oauth_engine.locked(_grant(cfg))


def _required(cfg: Any, doc: Dict[str, Any], reason: str, detail: str = "", **facts: Any) -> MCPAuthRequired:
    """Record that sign-in is needed (with what the server said) and return the refusal to raise."""
    return oauth_engine.required(_grant(cfg), doc, reason, detail, **facts)


def status(cfg: Any) -> Optional[Dict[str, Any]]:
    """``{state, reason?, required_scope?, required_scope_since?, since, issuer, pending?}`` once the server asked
    for sign-in; else ``None``. A grant that needs a wider scope stays signed in with reason ``insufficient_scope``
    and the start of that gap (``None`` when a file written before kept none)."""
    if not applies(cfg):
        return None
    doc = _load(cfg)
    if not doc:
        return None
    signed_in = bool((doc.get("tokens") or {}).get("access_token"))
    record = doc.get("sign_in") or {}
    out: Dict[str, Any] = {"state": SIGNED_IN if signed_in else SIGN_IN_REQUIRED, "since": record.get("since"),
                           "issuer": doc.get("issuer") or ""}
    if not signed_in:
        out["reason"] = record.get("reason") or "not_signed_in"
    elif doc.get("required_scope"):
        out.update(reason="insufficient_scope", required_scope=doc["required_scope"],
                   required_scope_since=doc.get("required_scope_since"))
    if doc.get("pending"):
        out["pending"] = True
    return out


def secret_values(server_id: str) -> tuple:
    """This server's live sign-in secrets, for the masking of every text from or about it."""
    return oauth_engine.secret_values(_path(server_id))


def prune(configs: list) -> None:
    """Configuration-event remover (beside ``mcp_catalog.prune_catalogs``): a removed server, or one whose
    address changed, loses its sign-in file. Its lock file is never touched here: the holder removes it on
    release, and a refresh still holding it must keep later steps waiting until its own write is done."""
    directory = config.DATA_DIR / "state" / "mcp" / "oauth"
    wanted = {cfg.id: cfg.url for cfg in configs}
    with contextlib.suppress(OSError):
        for path in directory.glob("server-*.json"):
            server_id = path.name[len("server-"):-len(".json")]
            if wanted.get(server_id) != (read_json_dict(path) or {}).get("url"):
                path.unlink(missing_ok=True)


async def current_token(cfg: Any, rejected: Optional[str] = None) -> str:
    """A usable access token for the server (``oauth_engine.current_token``: the stored one, or one refresh
    under the lock). Raises ``MCPAuthRequired`` when sign-in is needed."""
    return await oauth_engine.current_token(_grant(cfg), rejected)


# -- the transport ------------------------------------------------------------------------------


def _challenge(response: httpx.Response) -> Dict[str, Any]:
    """The ``WWW-Authenticate: Bearer`` parameters of a 401/403; empty for another scheme or none."""
    from mcp.client.auth.utils import (extract_field_from_www_auth, extract_resource_metadata_from_www_auth,
                                       extract_scope_from_www_auth)

    if response.status_code not in (401, 403) or not response.headers.get("WWW-Authenticate", "").strip().lower(
            ).startswith("bearer"):
        return {}
    facts = {"resource_metadata": extract_resource_metadata_from_www_auth(response),
             "scope": extract_scope_from_www_auth(response), "error": extract_field_from_www_auth(response, "error")}
    return {key: value for key, value in facts.items() if value} or {"bearer": True}


def _challenge_with_discovery(challenge: Dict[str, Any], doc: Dict[str, Any]) -> Dict[str, Any]:
    """Use the current challenge's fields; of the previous challenge keep only an omitted discovery hint."""
    address = (doc.get("challenge") or {}).get("resource_metadata")
    return {"resource_metadata": address, **challenge} if address and "resource_metadata" not in challenge else challenge


def _consent_key(doc: Dict[str, Any]) -> tuple:
    """An active consent survives rotation. Before nonces, its stable fields were the issuer and client ID."""
    token = (doc.get("tokens") or {}).get("access_token")
    nonce = doc.get("consent_nonce")
    if token:
        if nonce:
            return ("consent", nonce)
        return ("legacy", doc.get("issuer"), (doc.get("client") or {}).get("client_id"))
    return ("unsigned", nonce, (doc.get("sign_in") or {}).get("reason") == "signed_out")


class StoredBearer(httpx.Auth):
    """The transport's only OAuth part: the stored bearer on requests to the server's own origin; after a
    Bearer ``401`` one refresh and one retry; a ``403 insufficient_scope`` (first answer or retried one)
    records the scope it needs. Challenges only update the consent used by their request. A bare ``401`` passes
    through as today's error. A refusal also ends the connection (``clients``), so a session waiting on
    another request (an SSE stream) fails at once instead of at its tool timeout; so does a refresh that never left
    (``_fresh``), which proves the call unsent only while ``reached`` is 0: no request of this connection is on its
    way or got past the server's sign-in."""

    def __init__(self, cfg: Any) -> None:
        self.cfg, self.refusal, self.clients, self.reached = cfg, None, [], 0

    def _own_challenge(self, response: httpx.Response) -> Dict[str, Any]:
        from ouroboros.mcp_headers import origin_of

        # The answering origin (a redirect may have left the server's): only the server's own challenge counts.
        return _challenge(response) if origin_of(response.request.url) == origin_of(self.cfg.url) else {}

    def _answered(self, response: httpx.Response) -> Dict[str, Any]:
        challenge = self._own_challenge(response)
        if challenge:  # the server's own sign-in challenge: that request ran nothing there
            self.reached -= 1
        return challenge

    async def _refused(self, exc: Exception) -> Exception:
        if isinstance(exc, MCPAuthRequired) or not self.reached:
            exc.mcp_unsent_joined = True  # the server answered before running anything, or nothing reached it
        self.refusal = exc
        for client in list(self.clients):
            with contextlib.suppress(Exception):
                await client.aclose()
        return exc

    async def _fresh(self, rejected: Optional[str] = None, consent: Optional[str] = None) -> Dict[str, Any]:
        """Return the grant snapshot that supplied the token; with ``consent``, only a grant of that consent.
        Refuse when sign-in is needed or the refresh never left: a bundle that cannot serve, or the issuer's
        certificate refused while connecting. Other failures pass as is."""
        try:
            return await oauth_engine.current_grant(_grant(self.cfg), rejected, consent=consent)
        except (MCPAuthRequired, ExtraCaBundleError, httpx.ConnectError) as exc:
            if isinstance(exc, httpx.ConnectError) and not oauth_engine.certificate_refused(exc):
                raise
            raise await self._refused(exc) from None

    async def _unauthorized(self, sent: Dict[str, Any], challenge: Dict[str, Any], *, retried: bool = False) -> None:
        rejected = (sent.get("tokens") or {}).get("access_token")
        async with _locked(self.cfg):
            doc = _load(self.cfg)
            reason = "token_rejected" if rejected else (doc.get("sign_in") or {}).get("reason") or "not_signed_in"
            exc = MCPAuthRequired(self.cfg.id, reason)
            if _consent_key(doc) == _consent_key(sent):
                challenge = _challenge_with_discovery(challenge, doc)
                if not rejected or (retried and (doc.get("tokens") or {}).get("access_token") == rejected):
                    exc = _required(self.cfg, doc, reason, challenge=challenge)
                else:
                    _save(self.cfg, {**doc, "challenge": challenge})
                    if not retried:
                        return
        raise await self._refused(exc) from None

    async def async_auth_flow(self, request: httpx.Request):
        from ouroboros.mcp_headers import origin_of

        own = origin_of(request.url) == origin_of(self.cfg.url)
        sent = _load(self.cfg) if own else {}
        tokens = sent.get("tokens") or {}
        token = tokens.get("access_token")
        if token and not oauth_engine.fresh(tokens, None):
            sent = await self._fresh()
            token = sent["tokens"]["access_token"]
        if token:
            request.headers["Authorization"] = f"Bearer {token}"
        self.reached += 1
        response = yield request
        challenge = self._answered(response)
        if response.status_code == 401 and challenge:
            await self._unauthorized(sent, challenge)
            sent = await self._fresh(rejected=token, consent=oauth_engine.consent_ref(sent))
            token = sent["tokens"]["access_token"]
            request.headers["Authorization"] = f"Bearer {token}"
            self.reached += 1
            response = yield request
            challenge = self._answered(response)
            if response.status_code == 401 and challenge:
                await self._unauthorized(sent, challenge, retried=True)
        if response.status_code == 403 and challenge.get("error") == "insufficient_scope":
            async with _locked(self.cfg):
                doc = _load(self.cfg)
                if _consent_key(doc) == _consent_key(sent):
                    if demand := oauth_engine.union(doc.get("resource_required_scope"), challenge.get("scope")):
                        doc["resource_required_scope"] = demand
                    wanted = oauth_engine.union((doc.get("tokens") or {}).get("scope"), doc.get("required_scope"),
                                                challenge.get("scope"))
                    since = doc.get("required_scope_since") if doc.get("required_scope") else utc_now_iso()
                    _save(self.cfg, {**doc, "challenge": _challenge_with_discovery(challenge, doc),
                                     "required_scope": wanted, "required_scope_since": since})
            raise await self._refused(MCPAuthRequired(self.cfg.id, "insufficient_scope", challenge.get("scope") or ""))


# -- the two sign-in steps ----------------------------------------------------------------------


def redirect_uri(return_base: str = "") -> str:
    """The builtin return page under ``return_base`` when that is loopback or HTTPS (an MCP rule), else
    under this server's loopback address; a browser elsewhere then hands its address back by paste."""
    return oauth_engine.redirect_uri(return_base, "loopback_or_https")


def server_of(state: str) -> str:
    """The server a returned ``state`` names (route syntax only: ``complete`` checks the nonce)."""
    try:
        return str(oauth_engine.envelope(state, "mcp")["mcp"])
    except ValueError as exc:
        raise ValueError("not an MCP sign-in return") from exc


def _resource_covers(resource: str, server_url: str) -> bool:
    """Compare transport-normalized origins and path segments, keeping escaped separators inside a segment."""
    from mcp.shared.auth_utils import resource_url_from_server_url

    try:
        resource_url, server = httpx.URL(resource), httpx.URL(resource_url_from_server_url(server_url))
    except (httpx.InvalidURL, ValueError):
        return False
    if (resource_url.userinfo or "#" in resource or not resource_url.host
            or (resource_url.scheme, resource_url.host, resource_url.port) != (server.scheme, server.host, server.port)
            or (resource_url.query and resource_url.query != server.query)):
        return False
    # HTTPX removes default ports and normalizes paths as on the wire. The SDK's hierarchical comparison uses
    # a trailing slash as the segment boundary; do that on the encoded path, not HTTPX's decoded `path`.
    path, server_path = (url.raw_path.partition(b"?")[0] for url in (resource_url, server))
    parent = path if path.endswith(b"/") else path + b"/"
    return (server_path if server_path.endswith(b"/") else server_path + b"/").startswith(parent)


async def _discover(cfg: Any, doc: Dict[str, Any], http: httpx.AsyncClient):
    """RFC 9728 resource metadata (the challenge's address first), then the authorization server's metadata,
    whose issuer must be the one the resource named (without resource metadata, the server's origin);
    PKCE S256 must be offered (``oauth_engine.discover_issuer``). Returns ``(prm, metadata, endpoints, issuer)``."""
    from mcp.client.auth.utils import (build_protected_resource_metadata_discovery_urls, create_oauth_metadata_request,
                                       handle_protected_resource_response)

    prm = None
    for url in build_protected_resource_metadata_discovery_urls(
            (doc.get("challenge") or {}).get("resource_metadata"), cfg.url):
        response = await http.send(create_oauth_metadata_request(oauth_engine.checked(url)))
        if response.status_code == 429 or response.status_code >= 500:
            response.raise_for_status()  # a busy or failing server is not "no metadata": never another issuer
        prm = await handle_protected_resource_response(response)
        if prm:
            if not _resource_covers(str(prm.resource), cfg.url):
                raise MCPAuthRequired(cfg.id, "resource_mismatch",
                                      "the protected resource metadata does not cover the configured MCP URL")
            break
    named = str(prm.authorization_servers[0]) if prm and prm.authorization_servers else None
    parsed = urllib.parse.urlsplit(cfg.url)
    metadata, endpoints, issuer = await oauth_engine.discover_issuer(
        named, cfg.url, named or f"{parsed.scheme}://{parsed.netloc}", http,
        refusal=functools.partial(MCPAuthRequired, cfg.id))
    return prm, metadata, endpoints, issuer


PUBLIC_BASE_ENV = "OUROBOROS_MCP_PUBLIC_BASE"  # env only: this server's public HTTPS origin
DOCUMENT_PATH = "/auth/mcp-client.json"  # this server's client ID metadata document, served under that origin
DESKTOP_CLIENT_ID = "https://ouroboros-agent.ai/mcp-client.json"  # every installation's loopback-return document
_ORIGIN = re.compile(r"https://(\[[0-9a-f:.]+\]|[a-z0-9.-]+)(?::([0-9]{1,5}))?/?", re.IGNORECASE)
_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?")


def public_base() -> str:
    """``OUROBOROS_MCP_PUBLIC_BASE`` as a canonical origin, ``https://host[:port]`` (port 443 dropped), else ``""``:
    a path, query, fragment, user, wildcard, another scheme or an invalid host or port makes it unusable."""
    match = _ORIGIN.fullmatch((os.environ.get(PUBLIC_BASE_ENV) or "").strip())
    if not match or not 0 < int(match.group(2) or 443) < 65536:
        return ""
    host, port = match.group(1).lower(), int(match.group(2) or 443)
    if host.startswith("["):
        try:
            host = f"[{ipaddress.IPv6Address(host[1:-1]).compressed}]"
        except ValueError:
            return ""
    elif len(host) > 253 or not all(_LABEL.fullmatch(label) for label in host.split(".")):
        return ""
    return f"https://{host}" + ("" if port == 443 else f":{port}")


def client_document(base: str) -> Dict[str, Any]:
    """This server's client ID metadata document at ``base`` (``public_base``): a public web client, no secret,
    returning to the builtin page there."""
    return {"client_id": base + DOCUMENT_PATH, "client_name": "Ouroboros",
            "redirect_uris": [base + oauth_engine.RETURN_PATH], "grant_types": ["authorization_code", "refresh_token"],
            "response_types": ["code"], "token_endpoint_auth_method": "none",
            "token_endpoint_auth_methods_supported": ["none"], "application_type": "web"}


def _document_client(metadata: Any, issuer: str, redirect: str, return_base: str) -> Optional[Dict[str, Any]]:
    """The client named by a metadata document, where the issuer accepts them (JSON ``true``) and a methods list it
    publishes names ``none`` (an omitted list is no refusal: RFC 8414's secret default cannot apply to a document,
    CIMD §4.1, and a provider taking none of the document's methods aborts with ``invalid_client``, §5): this
    server's document for its configured origin or a tool's begin; the desktop document for a loopback IP (any port,
    RFC 8252) or the published default ``localhost`` address; else None. Keep the browser's return origin."""
    methods = metadata.token_endpoint_auth_methods_supported
    if metadata.client_id_metadata_document_supported is not True or (methods is not None and "none" not in methods):
        return None
    base, parsed = public_base(), urllib.parse.urlsplit(redirect)
    if base and (redirect == base + oauth_engine.RETURN_PATH or not return_base):
        client_id, redirect = base + DOCUMENT_PATH, base + oauth_engine.RETURN_PATH
    elif (parsed.scheme == "http" and parsed.path == oauth_engine.RETURN_PATH
          and parsed.username is None and not parsed.query and not parsed.fragment
          and (parsed.hostname in ("127.0.0.1", "::1") or parsed.netloc == f"localhost:{config.AGENT_SERVER_PORT}")):
        client_id = DESKTOP_CLIENT_ID
    else:
        return None
    return {"client_id": client_id, "client_secret": None, "token_endpoint_auth_method": "none",
            "redirect_uri": redirect, "issuer": issuer, "source": "metadata_document"}


async def _client_for(cfg: Any, doc: Dict[str, Any], metadata: Any, issuer: str, redirect: str,
                      http: httpx.AsyncClient, client_id: str, client_secret: str, return_base: str) -> Dict[str, Any]:
    """Prefer an explicit owner app, then a compatible filed client or pending registration. A pending
    metadata document is not a registration and must not pin the next begin. Try advertised dynamic
    registration once (it works without fetching a public document). Use a freshly derived document
    client as fallback if registration is absent or answers HTTP 401/403 (``gated``)."""
    if client_id:
        methods = metadata.token_endpoint_auth_methods_supported or []
        method = "none" if not client_secret else (
            "client_secret_basic" if "client_secret_post" not in methods and "client_secret_basic" in methods
            else "client_secret_post")
        return {"client_id": client_id, "client_secret": client_secret or None, "token_endpoint_auth_method": method,
                "redirect_uri": redirect, "issuer": issuer, "source": "owner"}
    document = _document_client(metadata, issuer, redirect, return_base)
    for stored, filed in ((doc.get("client"), True), ((doc.get("pending") or {}).get("client"), False)):
        if not stored or stored.get("issuer") != issuer:
            continue
        if stored.get("source") == "metadata_document":
            if filed and document and all(stored.get(key) == document[key] for key in ("client_id", "redirect_uri")):
                return document
        elif stored.get("source") == "owner" or stored.get("redirect_uri") == redirect:
            return stored
    if metadata.registration_endpoint:
        try:
            return await oauth_engine.register_client(metadata, redirect, http, issuer=issuer,
                                                      refusal=functools.partial(MCPAuthRequired, cfg.id))
        except MCPAuthRequired as exc:
            if not (exc.gated and document):
                raise
            log.info("MCP server %s: registration refused (HTTP 401/403); using a client ID metadata document", cfg.id)
    if document:
        return document
    raise MCPAuthRequired(cfg.id, "no_self_registration",
                          f"the provider registers no apps itself: register one there for the return address "
                          f"{redirect}, then enter its client ID (and secret) under Sign in on this server's card "
                          "in Extensions → MCP servers")


async def begin(cfg: Any, *, return_base: str = "", client_id: str = "", client_secret: str = "") -> Dict[str, Any]:
    """Start one sign-in; returns ``{server, url, redirect_uri}`` — the provider page the owner opens. Until the
    pending sign-in is saved nothing here is written; a certificate refused while connecting (discovery reads only
    metadata, and a registration that meets it never left) is ``oauth_engine.CertificateRefused``."""
    from mcp.client.auth.utils import get_client_metadata_scopes
    from mcp.shared.auth_utils import resource_url_from_server_url

    doc = _load(cfg)
    try:
        async with oauth_engine.http_client(extra_ca=_grant(cfg).extra_ca) as http:
            prm, metadata, endpoints, issuer = await _discover(cfg, doc, http)
            stored = doc.get("client") or {}  # an owner's app returns where it was registered, at its own issuer only
            redirect = (stored["redirect_uri"] if stored.get("source") == "owner" and stored.get("issuer") == issuer
                        and not client_id else redirect_uri(return_base))
            client = await _client_for(cfg, doc, metadata, issuer, redirect, http, client_id, client_secret,
                                       return_base)
    except httpx.ConnectError as exc:
        if refusal := oauth_engine.certificate_refused(exc):
            raise oauth_engine.CertificateRefused(exc, refusal, bundle=_grant(cfg).extra_ca) from exc
        raise  # any other failure keeps its own path: a registration may have reached the provider
    # A step-up keeps what the grant already allows and adds what the server asked for (MCP step-up flow); the saved
    # grant counts only at its own issuer; the resource's explicit demand remains. A document client asks for
    # the challenge's or the resource's scopes only, never every scope its issuer lists.
    documented, granted = client.get("source") == "metadata_document", doc if doc.get("issuer") == issuer else {}
    scope = oauth_engine.union(get_client_metadata_scopes((doc.get("challenge") or {}).get("scope"), prm,
                                                          None if documented else metadata),
                               (granted.get("tokens") or {}).get("scope"), granted.get("required_scope"),
                               doc.get("resource_required_scope"))
    # RFC 8707: the resource the server published (PRM), else, for a document client, the server's canonical URI.
    resource = str(prm.resource) if prm and prm.resource else (
        resource_url_from_server_url(cfg.url) if documented else None)
    url = await oauth_engine.authorize(_grant(cfg), endpoints, client, scope, {},
                                       functools.partial(oauth_engine.state, "mcp", cfg.id), issuer=issuer,
                                       resource=resource)
    return {"server": cfg.id, "url": url, "redirect_uri": client["redirect_uri"]}


async def complete(cfg: Any, *, state: str, code: str = "", iss: Optional[str] = None, error: str = "",
                   error_description: str = "") -> Dict[str, Any]:
    """Finish the pending sign-in from the provider's return; returns ``{ok, server, scope}``."""
    if server_of(state) != cfg.id:
        raise ValueError("not a sign-in return for this MCP server")
    doc = await oauth_engine.complete(_grant(cfg), {"state": state, "code": code, "iss": iss, "error": error,
                                                    "error_description": error_description})
    from ouroboros import mcp_catalog  # after the sign-in lock: the two locks never nest

    mcp_catalog.clear_sign_in_refusal(cfg)
    return {"ok": True, "server": cfg.id, "scope": doc["tokens"]["scope"] or ""}


async def sign_out(cfg: Any) -> Dict[str, Any]:
    """Forget this installation's tokens (the client stays for the next sign-in) and ask the provider to
    revoke them where it publishes a revocation endpoint (RFC 7009); ``revoked`` says what it confirmed."""
    async with _locked(cfg):
        doc = _load(cfg)
        tokens = doc.pop("tokens", None) or {}
        doc.pop("pending", None)
        if doc:
            challenge = doc.get("challenge") or {}
            if doc.get("required_scope") or doc.get("resource_required_scope") or challenge.get("error") == "insufficient_scope":
                oauth_engine.clear_scope_requirement(doc)
            doc["sign_in"] = oauth_engine.required_state(doc, "signed_out")
            _save(cfg, doc)
    try:
        revoked = await oauth_engine.revoke((doc.get("metadata") or {}).get("revocation_endpoint"),
                                            doc.get("client") or {}, tokens, extra_ca=_grant(cfg).extra_ca)
    except ExtraCaBundleError:  # the bundle cannot serve: no revocation was sent, the local sign-out stands
        revoked = False
    return {"ok": True, "server": cfg.id, "revoked": revoked}
