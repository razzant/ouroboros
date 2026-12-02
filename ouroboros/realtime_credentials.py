"""One private credential capture for fitting and opening a physical connection.

Only the account fingerprint enters plans or evidence. Values live in this
process-local object and are exposed through the same granted PluginAPI read.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

from ouroboros.contracts.realtime import RealtimeSetupError, canonical_json, sha256

_active = ContextVar('realtime_credentials', default=None)


class SessionCredentials:
    def __init__(self, api, values, scope):
        self._api, self._values, self.scope = api, dict(values), scope

    @contextmanager
    def activate(self):
        token = _active.set(self)
        try:
            yield
        finally:
            _active.reset(token)


def session_settings(api, current):
    """Pin only the captured credential keys; PluginAPI still checks its grant."""
    captured = _active.get()
    return {**current, **captured._values} if captured is not None and captured._api is api else current


def _matches_realtime_endpoint(base_url, endpoint):
    """Compare the registered socket with the compatible service's realtime resource, including its mount path."""
    import httpx

    try:
        base = httpx.URL(str(base_url or '').strip())
        socket = httpx.URL(str(endpoint or '').strip())
        scheme = {'ws': 'http', 'wss': 'https'}.get(socket.scheme, socket.scheme)
        if not base.host or base.scheme not in ('http', 'https') or scheme != base.scheme:
            return False
        mount = base.raw_path.partition(b'?')[0].removesuffix(b'/')
        socket_path = socket.raw_path.partition(b'?')[0]
        if socket_path != mount and not socket_path.startswith(mount + b'/'):
            return False
        # The registration owns the resource name under this service's mount and its own query (a model,
        # an API version): the service is the scheme, the authority and the mount.
        return base.copy_with(raw_path=socket.raw_path) == socket.copy_with(scheme=scheme)
    except (ValueError, httpx.InvalidURL):
        return False


def provider_endpoint(provider):
    """Where a registered provider's socket connects; '' when it declares no route, which matches no server."""
    return getattr((provider or {}).get('route'), 'endpoint', '')


def credential_source_issue(required, settings=None, endpoint=''):
    """A legacy compatible connection owns the flat key, even if a catalog requires it: the key may go only to that
    server's realtime endpoint, the socket the provider registered (``endpoint``)."""
    from ouroboros import provider_models
    from ouroboros.provider_models import PROVIDER_KINDS, legacy_openai_base

    key = PROVIDER_KINDS['openai'].flat_key('api_key')
    if not any(name.strip().upper() == key for name in required) or not legacy_openai_base(settings):
        return None
    read = provider_models.runtime_setting if settings is None else settings.get
    if _matches_realtime_endpoint(read('OPENAI_BASE_URL', ''), endpoint):
        return None  # the registered socket connects to the very server that owns the key
    return {'code': 'credential_source', 'detail': (
        'The OpenAI key is assigned to a compatible server. Choose another call engine, or move the '
        'server to its own connection and set a direct OpenAI key in Accounts and keys.')}


def registered_credential_issue(key, required, settings=None):
    """The source issue of the registered realtime provider ``key``, whose catalog requires ``required``."""
    from ouroboros.extension_registry_state import _lock, _realtime_providers

    with _lock:
        provider = _realtime_providers.get(key)
    return credential_source_issue(required, settings, provider_endpoint(provider))


def require_credential_source(required, settings=None, endpoint=''):
    issue = credential_source_issue(required, settings, endpoint)
    if issue:
        raise RealtimeSetupError(**issue)


def credential_apis(provider):
    from ouroboros.extension_registry_state import _extensions, _lock

    api = provider.get('_credential_api')
    if api is not None:
        return (api,)
    with _lock:
        return tuple(getattr(_extensions.get(provider['skill']), 'api_instances', ()))


def granted_credential_values(api, required, endpoint=''):
    # Loaded providers use PluginAPIImpl. Check the very document the grant reads,
    # not just the earlier source check: the owner may save new settings in between.
    if read := getattr(api, '_get_settings', None):
        return read(required, validate=partial(require_credential_source, required, endpoint=endpoint))
    return api.get_settings(required)


def capture_session_credentials(turn, provider=None):
    from ouroboros.realtime_setup import loaded_provider

    provider = provider or loaded_provider(turn.provider)
    required, endpoint = provider['catalog'].credential_settings, provider_endpoint(provider)
    require_credential_source(required, endpoint=endpoint)
    for api in credential_apis(provider):
        values = granted_credential_values(api, required, endpoint)
        values = {key: values.get(key) for key in required}
        scope = sha256(canonical_json({'provider': turn.route.accounting_provider, 'model': turn.model,
            'endpoint': turn.route.endpoint, 'credentials': values}))[:24] if all(values.values()) else ''
        if scope or api is provider.get('_credential_api'):
            return SessionCredentials(api, values, scope)
    return SessionCredentials(None, {}, '')
