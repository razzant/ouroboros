"""The one refusal for a route with no key this request could read (``CredentialMissing``).

A keyed route whose connection holds no key sends nothing ($0): none is saved, or an unreadable settings document served
it empty (``route_choice.live_setting``), so the words say the request could not get one rather than that none exists.
To a reader asking whether the connection can serve, it is unavailable (an ``llm_attempt.ConnectionUnavailable``); the
call itself ends at once, typed permanent, and opens no model wait (``code``), its words the turn's reason
(``route_withheld``: ``loop_transport.note_withheld_route``). A key turned off or removed keeps its wait card
(``model_wait.model_wait_reason``): the owner turns it back on or switches in the card.

It is raised where the key is read: a named connection's row (``provider_connections.connection_values``) and every
send that needs one (``require_key``: the openai SDK client, native Anthropic, native Ollama). A keyless endpoint the
route declares (``target["keyless"]``) and another credential (GigaChat's user and password) are not keys it asks for.
As a transport's receipt that nothing was dispatched (``transport_custody.ProviderNotDispatched``) a configured route
without its key is an unsent alternative of a fallback walk (``loop_transport.fallback_trial_evidence``), and the acting
route's own refusal takes no salvage send (``llm_substitution.same_route_refusal``).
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


__all__ = ["CredentialMissing", "require_key"]
