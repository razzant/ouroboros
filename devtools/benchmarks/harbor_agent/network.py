"""Which hosts the agent in a task container needs: to install itself, and to reach its models.

Importable without Harbor, so a launcher opens exactly the addresses that the container's server will use.
"""

from __future__ import annotations

from typing import Mapping, NamedTuple
from urllib.parse import urlsplit

from devtools.benchmarks.harbor_agent.container_profile import call_targets, run_routes, server_view
from ouroboros.provider_models import PROVIDER_KINDS, RouteParts, parse_model_route

#: What ``install()`` may contact, for a task whose setup phase has an allowlist: the mirrors of the image's own
#: package manager only when the image lacks Git, curl or CA certificates, uv's hosts only when its Python is too old.
INSTALL_HOSTS = (
    "pypi.org", "files.pythonhosted.org",
    "deb.debian.org", "security.debian.org", "archive.debian.org", "archive.ubuntu.com", "security.ubuntu.com", "ports.ubuntu.com",
    "dl-cdn.alpinelinux.org",
    "astral.sh", "releases.astral.sh", "github.com", "release-assets.githubusercontent.com",
)


class ModelEndpoint(NamedTuple):
    """One API address: the runtime's name of the provider and the base URL its requests go to."""

    provider: str
    base_url: str

    @property
    def host(self) -> str:
        return urlsplit(self.base_url).hostname or ""


def model_endpoints(env: Mapping[str, str], *, web: bool = False) -> tuple[ModelEndpoint, ...]:
    """Every API address that a container configured by ``env`` sends model requests to, Main's first.

    The runtime's resolver answers for each role the run names and each API reviewer, so this list cannot drift
    from what the server does. ``web`` adds the models of the agent's own web search. An environment that names no
    model yet has the addresses of the connections it configures; one whose model has no key gets no other address."""
    targets = call_targets(env, run_routes(env, web=web))
    if not targets and not env.get("OUROBOROS_MODEL"):
        targets = call_targets(env, [RouteParts(kind, "", "any") for kind in PROVIDER_KINDS])
    return tuple(dict.fromkeys(ModelEndpoint(str(target["provider"]), str(target["base_url"])) for target in targets))


def main_credential(env: Mapping[str, str]) -> tuple[ModelEndpoint, str]:
    """The address of Main alone and the key it is called with. Raises ``LookupError`` when ``env`` cannot serve it."""
    target = call_targets(env, [parse_model_route(str(server_view(env).get("OUROBOROS_MODEL") or "").strip())])[0]
    return ModelEndpoint(str(target["provider"]), str(target["base_url"])), str(target.get("api_key") or "")
