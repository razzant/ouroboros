"""Shared offline fixtures for server-engine recipients (``ouroboros/remote_recipients.py``): two invented engines
(``orchard``, ``meadow``) at ``.invalid`` addresses, two invented model sources there (``nimbus``, ``cirrus``), the
settings document their consents live in and an invented receiver that only records what was uploaded to it. No
engine, SSH, network, provider or account is reached. Trust and a consent are separate facts: no fixture grants the
second by granting the first."""

from __future__ import annotations

import json
import os

from ouroboros import config
from ouroboros import remote_recipients as recipients
from ouroboros.remote_engines import DEFAULT_ENGINE_HOME

ENGINE, OTHER, STORE, STORE_AGAIN = "orchard", "meadow", "store-orchard-1", "store-orchard-2"
PRINCIPAL = "SHA256:test-host-key/1000"  # the SSH principal both engines are reached as (host key and login uid)
HERE = "claudexor::nimbus=nimbus-small"  # This Mac's engine
THERE = "claudexor@orchard::nimbus=nimbus-large"  # the server engine, one provider there
THERE_TOO = "claudexor@orchard::nimbus=nimbus-medium"  # the same provider, another model
CIRRUS = "claudexor@orchard::cirrus=cirrus-large"  # the same engine and store, another provider
MEADOW = "claudexor@meadow::nimbus=nimbus-large"  # another engine
FIRST = {"kind": "model", "model": HERE, "use_local": False}  # what a room made while Main is HERE starts with
ROWS = [{"name": ENGINE, "label": "Orchard box", "ssh_host": "gardener@orchard.invalid", "trusted": True},
        {"name": OTHER, "label": "Meadow box", "ssh_host": "keeper@meadow.invalid", "trusted": True}]
FOLLOWERS = {"light", "safety", "consciousness"}  # the slots _settings leaves empty (Vision has its own model)


def _who(source="nimbus", *, engine=ENGINE, store=STORE, ssh_host=None):
    row = next(item for item in ROWS if item["name"] == engine)
    return {"engine": engine, "ssh_host": ssh_host or row["ssh_host"], "engine_home": DEFAULT_ENGINE_HOME,
            "store": store, "principal": PRINCIPAL, "source": source}


def _grant(scope, source="nimbus", **where):
    return {**_who(source, **where), "scope": scope}


def _settings(main=HERE, *, trust=STORE, enabled=True, grants=None, **slots):
    """A settings document: Main, Light, Safety and Consciousness following it, Vision on its own model, both engines
    trusted (``trust``: orchard's store, None: untrusted; meadow: its own) and ``grants``, the consents recorded."""
    rows = [{**ROWS[0], "trusted": trust is not None, **({} if enabled else {"enabled": False})}, ROWS[1]]
    doc = {"OUROBOROS_MODEL": main, "USE_LOCAL_MAIN": False, "OUROBOROS_MODEL_LIGHT": "", "USE_LOCAL_LIGHT": False,
           "OUROBOROS_MODEL_SAFETY": "", "OUROBOROS_MODEL_VISION": "openai::eye-small",
           "OUROBOROS_MODEL_CONSCIOUSNESS": "", "OUROBOROS_ENGINE_CONNECTIONS": rows,
           "OUROBOROS_ENGINE_TRUST": json.dumps({**({ENGINE: {"store": trust, "principal": PRINCIPAL}} if trust else {}),
                                                 OTHER: {"store": "store-meadow-1", "principal": PRINCIPAL}})}
    if grants is not None:
        doc[recipients.SCOPES_KEY] = json.dumps(grants)
    return {**doc, **slots}


def _scopes(view):
    return {send["scope"] if send["scope"] != "room" else send["room_name"]
            for found in view["recipients"] for send in found["sends"]}


def _write(document):
    """The saved document as another writer leaves it (a fresh file each time, so every reader sees this one)."""
    temp = config.SETTINGS_PATH.with_suffix(".next")
    temp.write_text(json.dumps(document), encoding="utf-8")
    os.replace(temp, config.SETTINGS_PATH)


def _disk() -> dict:
    return json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8"))


def _record() -> list:
    return json.loads(_disk().get(recipients.SCOPES_KEY) or "[]")


class _Receiver:
    """An invented engine as this Mac would reach it (its tunnel's address and home, the store its handshake proved):
    what was uploaded to it, nothing more."""

    def __init__(self, engine=ENGINE, *, store=STORE, ssh_host=None):
        self.tunnel = {"connection": engine, "ssh_host": ssh_host or _who(engine=engine)["ssh_host"],
                       "engine_home": DEFAULT_ENGINE_HOME, "store": store, "principal": PRINCIPAL}
        self.store_identity, self.engine_ref, self.uploads = store, None, []

    def operations(self, **_kwargs):
        return []

    def upload_model_request(self, data, **_kwargs):
        self.uploads.append(data)
        return {"id": f"upload-{len(self.uploads)}"}

    def close(self):
        pass


def _target(model):
    from ouroboros.provider_models import claudexor_engine, parse_claudexor_model

    source, native = parse_claudexor_model(model)
    return {"connection": claudexor_engine(model), "source": source, "resolved_model": native}
