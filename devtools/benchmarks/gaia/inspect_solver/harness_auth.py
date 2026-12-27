"""Credential handoff to the external GAIA clients. Only lend a key to its own endpoint."""

import json
import pathlib

from devtools.benchmarks.common.secrets import flat_credential_keys
from ouroboros.openrouter_attribution import PUBLIC_OPENROUTER_BASE_URL

SAVED_SETTINGS = pathlib.Path(__file__).resolve().parents[5] / "data" / "settings.json"
OPENAI_HTTP_BASE = "https://api.openai.com/v1"
_DIRECT = {"openai": OPENAI_HTTP_BASE, "openrouter": PUBLIC_OPENROUTER_BASE_URL,
           "anthropic": "https://api.anthropic.com"}


def _legacy_inputs(provider: str) -> dict[str, str]:
    try:
        lines = (pathlib.Path.home() / "file1.txt").read_text(encoding="utf-8").splitlines()
    except (OSError, ValueError):
        return {}
    inputs = {}
    for line in lines:
        name, sep, value = line.partition(":")
        name = name.strip().lower()
        if sep and name in {provider, provider + "_base_url", provider + "_api_base"} and value.strip():
            inputs.setdefault(name if name != provider else provider + "_api_key", value.strip())
    return inputs


def _refusal(key: str, reason: str) -> dict:
    return {"harness_result_status": "not_started", "returncode": -1, "final_answer": "", "raw": "",
            "stderr_tail": f"Cannot use {key}. {reason} Configure the whole connection in the client."}


def prepare_api_key(env: dict[str, str], provider: str, *, fixed_endpoint: bool = False) -> dict | None:
    """Prepare the child environment or return a refusal before spawn.

    An external client can use its own key and address unchanged. Codex's HTTP override
    pins the destination even for an inherited key. Saved and legacy keys can only be
    injected on the direct route, never into a separately configured gateway.
    """
    key = provider.upper() + "_API_KEY"
    base = provider.upper() + "_BASE_URL"
    addresses = (base, provider.upper() + "_API_BASE")
    endpoint = _DIRECT[provider]
    token = env.get(key, "").strip()
    sources = [("environment", env)]
    if token and env.get(base, "").strip():
        if not fixed_endpoint:
            endpoint = env[base].strip().removesuffix("/")  # leave an intact client connection alone
    else:
        try:
            saved = json.loads(SAVED_SETTINGS.read_text(encoding="utf-8"))
        except FileNotFoundError:
            saved = {}
        except (OSError, ValueError):
            saved = None
        if isinstance(saved, dict):
            sources.append(("saved settings", saved))
            if not token and key in flat_credential_keys((), True, saved):
                token = str(saved.get(key) or "").strip() or str(saved.get(key.lower()) or "").strip()
        if not token:
            legacy = _legacy_inputs(provider)
            sources.append(("file1.txt", legacy))
            token = legacy.get(key.lower(), "")
        if token and not isinstance(saved, dict):
            return _refusal(key, f"Could not check {base} in saved settings.")
    if not token:
        return None  # leave the client's own login in charge
    for source, inputs in sources:
        for name in addresses:
            for spelling in (name, name.lower()):
                address = str(inputs.get(spelling) or "").strip()
                if address and address not in (endpoint, endpoint + "/"):
                    return _refusal(key, f"{name} in {source} conflicts with the selected endpoint.")
    if not env.get(key, "").strip():
        env[key] = token
        env[base] = endpoint
    return None
