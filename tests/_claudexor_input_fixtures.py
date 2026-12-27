"""An in-memory Claudexor engine's input-class declarations for model-input proofs: the operations that offer
``includeInputClasses`` and ``includeAdmission``, one source's classes, its exact-model catalog and the two metadata
reads a send's preparation makes (``llm_claudexor_inputs``). Synthetic and offline: nothing is started or asked."""

from ouroboros.gateways.claudexor import ClaudexorGateway

CLASSES = [{"kind": "file", "mime_types": ["audio/wav"], "max_bytes": 52428800, "max_count": 128,
            "transport": "base64_inline", "roles": ["user", "tool"]}]
OPS = [{"method": "GET", "path": "/v2/model-sources", "parameters": [
           {"name": "view", "location": "query", "enum": ["accounts"]},
           {"name": "includeInputClasses", "location": "query", "enum": ["true", "false"]}]},
       {"method": "GET", "path": "/v2/model-sources/:id/models", "parameters": [
           {"name": "includeAdmission", "location": "query", "enum": ["true", "false"]}]}]
CATALOG = {"source": "codex", "credentialProfileId": "account-a", "accountFingerprint": "fingerprint-a",
           "observedAt": "2026-12-20T12:00:00Z", "provenance": "provider_http",
           "admission": {"requestedModel": "exact-model", "inventoryAbsence": "advisory"},
           "models": [{"id": "exact-model", "inputModalities": ["text", "image", "audio"]}]}


def answer(engine, method, path, timeout_sec):
    """The engine's two metadata reads, as ``ClaudexorGateway._request`` receives them."""
    assert method == "GET" and timeout_sec > 0
    engine.queries.append(path)
    return {"sources": engine.sources} if path.startswith("/v2/model-sources?") else engine.catalog


def serve(gateway, **catalog):
    """A fake gateway answering input classes and the exact-model catalog through the real request builders."""
    gateway.operation_catalog = OPS
    gateway.sources, gateway.catalog, gateway.queries = [{"id": "codex", "inputClasses": CLASSES}], {
        **CATALOG, **catalog}, []
    gateway._request = lambda method, path, *, timeout_sec: answer(gateway, method, path, timeout_sec)
    gateway.list_model_sources = lambda **kw: ClaudexorGateway.list_model_sources(gateway, **kw)
    gateway.list_source_models = lambda *a, **kw: ClaudexorGateway.list_source_models(gateway, *a, **kw)
    return gateway


FIVE = ["audio/wav", "audio/mpeg", "audio/mp4", "audio/webm", "audio/ogg"]  # what a source may declare, never a model name
WIDE = [dict(CLASSES[0], mime_types=[*FIVE, "application/pdf"])]
S = "/v2/model-sources?view=accounts&includeInputClasses=true"
M = "/v2/model-sources/codex/models?requestedModel=exact-model&includeAdmission=true"
