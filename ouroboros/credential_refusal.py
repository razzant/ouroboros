"""The one refusal for a route with no key this request could read (``CredentialMissing``).

A keyed route whose connection holds no key sends nothing ($0): none is saved, or an unreadable settings document served
it empty (``route_choice.live_setting``), so the words say the request could not get one rather than that none exists.
To a reader asking whether the connection can serve, it is unavailable (an ``llm_attempt.ConnectionUnavailable``); the
call itself ends at once, typed permanent, and opens no model wait (``code``), its words the turn's reason
(``route_withheld``: ``loop_transport.note_withheld_route``). A key turned off or removed keeps its wait card
(``model_wait.model_wait_reason``): the owner turns it back on or switches in the card.

It is raised where the key is read: a named connection's row (``provider_connections.connection_values``) and every
send that needs one (``require_key``: the openai SDK client, native Anthropic, native Ollama). A keyless endpoint the
route declares (``target["keyless"]``) and another credential (GigaChat's user and password) are not keys it asks for:
GigaChat's own readiness is ``gigachat_auth_ready`` (``require_gigachat_auth``, before its client is built), and a
compatible route with no address refuses as ``connection_unavailable: missing`` (``require_endpoint``), never sent to the
SDK's default host.
As a transport's receipt that nothing was dispatched (``transport_custody.ProviderNotDispatched``) a configured route
without its key is an unsent alternative of a fallback walk (``loop_transport.fallback_trial_evidence``), and the acting
route's own refusal takes no salvage send (``llm_substitution.same_route_refusal``).
The account a target's client sends as, which recipients and observations digest, is read here too (``target_account``).
"""

from __future__ import annotations

from typing import Any, Mapping

from ouroboros.llm_attempt import PROVIDER_POLICY_REFUSAL, ConnectionUnavailable, ProviderPolicyRefusal
from ouroboros.transport_custody import ProviderNotDispatched


class CredentialMissing(ConnectionUnavailable, ProviderNotDispatched):
    """``missing_credential`` on ``provider``'s built-in connection or the named ``connection``, asked for ``model``."""

    route_withheld = True

    def __init__(self, provider: str, connection: str = "", model: str = "") -> None:
        from ouroboros.provider_models import PROVIDER_KINDS, connection_id

        self.code, self.reason = PROVIDER_POLICY_REFUSAL, "missing_credential"
        self.provider, self.connection, self.model = provider, connection_id(provider, connection), model
        where = (f"the {self.connection} connection" if connection
                 else getattr(PROVIDER_KINDS.get(provider), "label", "") or "this route")
        self.route_caution = self.display_message = (
            f"This request could not get an API key for {where}, so {model or 'the model'} was not asked. "
            "Check the connection in Settings › Accounts and keys, or choose another model.")
        ProviderPolicyRefusal.__init__(self, f"missing_credential: {self.connection or 'this route'} gave this request "
                                             "no API key; nothing was sent")


def require_key(target: Mapping[str, Any]) -> None:
    """Refuse ``target`` before any send when its route needs a key and has none (blank or whitespace)."""
    if not target.get("keyless") and not str(target.get("api_key") or "").strip():
        raise CredentialMissing(str(target.get("provider") or ""), str(target.get("connection") or ""),
                                str(target.get("resolved_model") or target.get("requested_model") or ""))


def require_endpoint(target: Mapping[str, Any]) -> None:
    """Refuse an OpenAI-compatible ``target`` that names no address before its SDK client exists.

    The SDK treats a missing base URL as OpenAI's own host, so a compatible route left without one (a legacy key kept
    after its address was cleared, a built-in connection never given one) would carry its text and key to a provider the
    route never named. The refusal is the route's ``missing`` endpoint, typed like a named connection's
    (``provider_connections.connection_values``), and nothing is dispatched ($0)."""
    if target.get("provider") == "openai-compatible" and not str(target.get("base_url") or "").strip():
        from ouroboros.provider_models import connection_id

        raise ConnectionUnavailable(connection_id("openai-compatible", str(target.get("connection") or "")), "missing")


def gigachat_effective_access_token(target: Mapping[str, Any]) -> str:
    """The access token a GigaChat ``target``'s client will actually use: the one rule readiness, the client cache
    identity and Provider Test share. An explicit ``access_token`` field is authoritative even when empty (it
    suppresses the environment); a NAMED connection without one isolates itself from the built-in environment; the
    BUILT-IN connection without one keeps the operator's headless ``GIGACHAT_ACCESS_TOKEN``, taken where the settings
    loader takes its environment (``settings_integrity.read_environ``): a read bound to another one asks that one."""
    if "access_token" in target:
        return str(target.get("access_token") or "")
    if str(target.get("connection") or "").strip():
        return ""
    from ouroboros.settings_integrity import read_environ

    return read_environ().get("GIGACHAT_ACCESS_TOKEN", "")


def target_credentials(target: Mapping[str, Any]) -> dict:
    """The credentials ``target``'s client is built with (GigaChat's effective access token, as its client takes it)."""
    token = gigachat_effective_access_token(target) if target.get("provider") == "gigachat" else ""
    return ({key: target.get(key, "") for key in ("api_key", "user", "password", "scope")}
            | ({"access_token": token} if token else {}))


def target_account(target: Mapping[str, Any]) -> dict:
    """The account ``target``'s client sends as: its credentials with the organization and project the direct OpenAI
    SDK sends (``sdk_account``), in clear, so only a digest of it leaves this process's memory
    (``context_window.bound_target_scope``, ``vision_media_recipient.media_route_key``). What the SDK's environment would add
    beyond it holds an attached original back (``net_transport.sdk_environment_identity``)."""
    return target_credentials(target) | (target.get("sdk_account") or {})


def capacity_account(target: Mapping[str, Any]) -> dict:
    """Credentials that can affect the send, for the queue's private digest. Keep recipient evidence unchanged.

    GigaChat uses the supplied bearer first, and on refresh the SDK chooses the authorization key and scope
    ahead of password auth. Keep both the bearer and its possible refresh credentials, excluding inactive fields.
    """
    account = target_account(target)
    if target.get("provider") == "gigachat":
        if not account["api_key"]:
            account["scope"] = ""  # password auth does not send it
        if account["api_key"] or not (account["user"] and account["password"]):
            account["user"] = account["password"] = ""
    return account


def gigachat_auth_ready(target: Mapping[str, Any]) -> bool:
    """Whether a GigaChat ``target`` carries an auth the library can use: an authorization key, a complete user and
    password pair, or a non-blank effective access token (``gigachat_effective_access_token``). Readiness asks the
    same effective token construction and the cache identity use, so an explicit empty token on the built-in
    connection is never admitted on the environment's while the client would be built with none."""
    def text(field: str) -> str:
        return str(target.get(field) or "").strip()

    if text("api_key") or (text("user") and text("password")):
        return True
    return bool(gigachat_effective_access_token(target).strip())


def require_gigachat_auth(target: Mapping[str, Any]) -> None:
    """Refuse a GigaChat ``target`` with no usable auth before any client is built: the library would otherwise load
    whatever ``GIGACHAT_*`` the process holds, or send unauthenticated."""
    if not gigachat_auth_ready(target):
        raise CredentialMissing(str(target.get("provider") or "gigachat"), str(target.get("connection") or ""),
                                str(target.get("resolved_model") or target.get("requested_model") or ""))


__all__ = ["CredentialMissing", "capacity_account", "gigachat_auth_ready", "gigachat_effective_access_token", "require_endpoint",
           "require_gigachat_auth", "require_key", "target_account", "target_credentials"]
