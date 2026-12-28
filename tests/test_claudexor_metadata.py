"""Immutable metadata follows descriptor generation, never PID as store identity."""
import json
from types import SimpleNamespace

import httpx
import pytest

from ouroboros.gateways import claudexor as wire, claudexor_metadata as metadata


def _route(generation):
    """A served route row: every engine lists its routes with a method and a path (``catalog_readable``)."""
    return {"id": str(generation), "method": "GET", "path": "/v2/runs"}


def test_catalog_and_model_handshake_cache_follow_descriptor(tmp_path, monkeypatch):
    from ouroboros import claudexor_daemon as daemon

    home = tmp_path / "engine"
    (home / "daemon").mkdir(parents=True)
    token = home / "daemon/token"
    token.write_text("test-token")
    descriptor = home / "daemon/control-api.json"
    state, calls = {"generation": 1, "store": "store-a"}, []

    def publish():
        descriptor.write_text(json.dumps({"host": "127.0.0.1", "port": 9999, "tokenPath": str(token),
                                          "pid": state["generation"]}))

    def answer(request):
        calls.append(request.url.path)
        if request.url.path == "/v2/handshake":
            # The engine names its store only to a client that opts in (older strict clients keep the old shape).
            opted_in = request.headers.get("X-Claudexor-Store-Identity") == "1"
            return httpx.Response(200, json={"compatible": True, "protocolMajor": wire.CLAUDEXOR_PROTOCOL_MAJOR,
                "engine": {"version": wire.CLAUDEXOR_MIN_VERSION, "sha": str(state["generation"])},
                **({"storeId": state["store"]} if opted_in else {}), "servingMode": "normal"})
        return httpx.Response(200, json={"operations": [_route(state["generation"])]})

    client = httpx.Client
    monkeypatch.setattr(wire.httpx, "Client", lambda **kwargs: client(**kwargs, transport=httpx.MockTransport(answer)))
    monkeypatch.setattr(daemon, "attach_home", lambda: None)
    monkeypatch.setattr(daemon, "owned_config_dir", lambda: home)
    reconciled = []
    monkeypatch.setattr(daemon, "get_owned_daemon", lambda: SimpleNamespace(
        reconcile_rotation=lambda gateway: reconciled.append(gateway)))

    def ensure():
        gateway = wire.ClaudexorGateway(wire.discover_daemon_at(home))
        gateway.handshake()
        return gateway

    publish()
    for generation, store in ((1, "store-a"), (2, "store-a"), (3, "store-b")):
        state.update(generation=generation, store=store)
        if generation > 1:
            publish()
        assert metadata.current_engine() is None, "no handshake of the descriptor's generation is remembered yet"
        for _round in range(3):
            with metadata.model_gateway(ensure) as gateway:
                assert gateway.operations() == [_route(generation)]
                assert gateway.store_identity == store
                # One reader cannot mutate the cached catalog for another.
                gateway.operations()[0]["id"] = "changed"
        assert calls.count("/v2/handshake") == generation
        assert calls.count("/v2/operations") == generation
        assert metadata.current_engine() == (wire.CLAUDEXOR_MIN_VERSION, str(generation)), "read without a request"
        assert calls.count("/v2/handshake") == generation
    descriptor.unlink()
    assert gateway.store_identity == "", "a stale endpoint cannot certify a replacement's store"
    assert metadata.current_engine() is None
    assert len(reconciled) == 6, "cached calls retain the owner's settings reconcile"


def _generation(tmp_path, name="control-api.json"):
    descriptor = tmp_path / name
    descriptor.write_text("{}")
    return SimpleNamespace(_endpoint=SimpleNamespace(descriptor_path=str(descriptor), token="t",
                                                     descriptor_identity=metadata.descriptor_stamp(descriptor)))


def test_an_unreadable_catalog_answer_is_read_again_on_the_same_descriptor(tmp_path):
    runs = {"id": "get:runs", "method": "GET", "path": "/v2/runs"}
    models = {"id": "get:harnesses.id.models", "method": "GET", "path": "/v2/harnesses/:id/models", "parameters": []}
    unreadable = [{}, {"operations": []}, {"operations": [None]}, {"operations": [{}]},
                  # Routes are listed but the models row says nothing readable: kept neither as catalog nor silence.
                  {"operations": [runs, {**models, "parameters": [None]}]},
                  {"operations": [runs, {**models, "parameters": "view"}]},
                  {"operations": [runs, {**models, "method": None}]},
                  {"operations": [runs, {"method": "GET", "path": models["path"]}, models]},
                  # Families are readable while the context-offer flag is malformed: kept neither as catalog nor
                  # as silence, so a corrected answer is read again on the same descriptor.
                  {"operations": [runs, {**models, "parameters": [
                      {"name": "view", "location": "query", "enum": ["accounts"]},
                      {"name": "includeModelFamilies", "location": "query", "enum": ["true"]},
                      {"name": "includeModelContexts", "location": "query", "enum": "true"}]}]},
                  # Rows whose method or path is an empty string route nothing.
                  {"operations": [{"method": "", "path": ""}]}, {"operations": [{"id": "get:runs", "method": "GET", "path": ""}]},
                  {"operations": [{"method": " ", "path": "/v2/runs"}]}]
    gateway, answers, asked = _generation(tmp_path), list(unreadable), []
    readable = {"operations": [runs, models]}

    def fetch():
        asked.append(1)
        return answers.pop(0) if answers else readable

    for expected in (*unreadable, readable, readable, readable):
        assert metadata.operations(gateway, fetch) == expected
    assert len(asked) == len(unreadable) + 1, "every unreadable answer was asked again; the readable one is kept"
    assert metadata.known_operations(gateway) == readable["operations"]


def test_an_engine_replaced_behind_one_descriptor_leaves_its_catalog_to_no_other(tmp_path):
    """A tunnel's address and token outlive the engine behind it. The newer handshake ends what the earlier engine listed,
    a read still under way included; a gateway of the earlier one reads for itself and leaves nothing in its place. A
    local read, which shakes no hands, takes what the generation holds."""
    endpoint = _generation(tmp_path)._endpoint

    def shaken(sha):
        gateway = SimpleNamespace(_endpoint=endpoint, engine_version="7.2.0", engine_build_sha=sha)
        metadata.remember_handshake(gateway, {"engine": {"version": "7.2.0", "sha": sha}, "servingMode": "normal"})
        return gateway

    def read(gateway, said, meanwhile=lambda: None):
        return metadata.operations(gateway, lambda: (meanwhile(), {"operations": [_route(said)]})[1])["operations"]

    earlier = shaken("one")
    assert read(earlier, "one") == [_route("one")] == metadata.known_operations(shaken("one"))  # one engine, met again
    newer = shaken("two")
    assert metadata.known_operations(newer) is metadata.known_operations(earlier) is None
    assert read(earlier, "one") == [_route("one")] and metadata.known_operations(newer) is None
    assert read(newer, "two", meanwhile=lambda: shaken("three")) == [_route("two")]
    assert metadata.known_operations(shaken("three")) is None
    assert read(shaken("three"), "three") == [_route("three")] == metadata.known_operations(shaken("three"))
    assert read(SimpleNamespace(_endpoint=endpoint), "asked again") == [_route("three")]


def test_waiters_share_one_unreadable_answer_and_the_next_read_asks_again(tmp_path):
    import threading

    gateway, asked, release = _generation(tmp_path, "shared.json"), [], threading.Event()
    # Routes listed, the models row duplicated and incomplete: one answer, shared, then asked again.
    malformed = {"operations": [{"method": "GET", "path": "/v2/runs"}, {"method": "GET", "path": MODELS},
                                {"method": "GET", "path": MODELS, "parameters": [None]}]}

    def fetch():
        asked.append(1)
        release.wait(5)
        return malformed

    results = []
    readers = [threading.Thread(target=lambda: results.append(metadata.operations(gateway, fetch, timeout_sec=5)))
               for _ in range(3)]
    for reader in readers:
        reader.start()
    while not asked:
        threading.Event().wait(0.01)
    threading.Event().wait(0.05)  # the other readers join the one read in flight
    release.set()
    for reader in readers:
        reader.join(5)
    assert results == [malformed] * 3 and len(asked) == 1, "concurrent readers coalesce"
    assert metadata.known_operations(gateway) is None, "an unreadable answer is not kept as the catalog"
    metadata.operations(gateway, fetch)
    assert len(asked) == 2


MODELS = "/v2/harnesses/:id/models"


def _models(*parameters, method="GET"):
    return {"id": "get:harnesses.id.models", "method": method, "path": MODELS,
            "parameters": [{"name": name, "location": "query", "enum": enum} for name, enum in parameters]}


def test_the_family_declaration_is_read_from_one_coherent_models_operation():
    view, families = ("view", ["accounts"]), ("includeModelFamilies", ["true", "false"])
    runs = {"id": "get:runs", "method": "GET", "path": "/v2/runs", "parameters": []}
    declare = metadata.model_families_declaration
    assert declare([runs, _models(view, families)]) == "declared"
    assert declare([runs, _models(view)]) == "undeclared", "an older engine: never sent the flag"
    assert declare([runs, _models(families)]) == "undeclared", "families ride the account view"
    assert declare([runs]) == "undeclared", "a readable catalog without the route at all"
    assert declare([runs, _models(view), _models(families)]) == "unread", "two rows never combine"
    assert declare([runs, _models(view, families), _models(view, families)]) == "unread"
    assert declare([runs, {**_models(view, families), "parameters": [None]}]) == "unread"
    assert declare([runs, {**_models(view, families), "parameters": "view"}]) == "unread"
    assert declare([runs, {**_models(view, families), "method": None}]) == "unread"
    assert declare([runs, {**_models(view, families), "parameters": None}]) == "unread"
    assert declare([runs, _models(view, ("includeModelFamilies", "true"))]) == "unread", "a present enum must be a list"
    assert declare([runs, _models(("view", "accounts"), families)]) == "unread"
    assert declare([runs, _models(view, ("includeModelFamilies", [True]))]) == "unread", "enum values are strings"
    assert declare([runs, {**_models(view), "parameters": [*_models(view)["parameters"],
                                                            {"name": "includeModelFamilies", "location": "query"}]}]
                   ) == "undeclared", "a parameter without an enum declares no value"
    assert declare([runs, _models(view, families, ("other", "x"))]) == "declared", "only the two read parameters count"
    assert declare([runs, {"method": "GET", "path": MODELS}]) == "undeclared", "no parameters listed: none declared"
    assert declare([runs, {"method": "GET", "path": MODELS}, _models(view, families)]) == "unread"
    for answer in ([runs, {**_models(view, families), "parameters": [None]}],
                   [runs, {"method": "GET", "path": MODELS}, _models(view, families)],
                   # A malformed includeModelContexts enum is unread the same way: the catalog is not kept.
                   [runs, _models(view, families, ("includeModelContexts", "true"))],
                   [runs, _models(view, families, ("includeModelContexts", [True]))]):
        assert not metadata.catalog_readable({"operations": answer}), "an unread declaration is not a kept catalog"
    assert metadata.catalog_readable({"operations": [runs, _models(view)]}), "an older engine's catalog is kept"
    assert metadata.catalog_readable(
        {"operations": [runs, _models(view, families, ("includeModelContexts", ["true"]))]}), "a readable context flag is kept"
    assert declare([]) == "unread" and declare([None]) == "unread" and declare([{}]) == "unread"
    assert declare([runs, _models(view, families, method="POST")]) == "undeclared"
    contexts = ("includeModelContexts", ["true", "false"])
    declare_contexts = metadata.model_contexts_declaration
    assert declare_contexts([runs, _models(view, families, contexts)]) == "declared"
    assert declare_contexts([runs, _models(view, contexts)]) == "declared", "families are not a prerequisite"
    assert declare_contexts([runs, _models(contexts)]) == "undeclared", "contexts ride the account view"
    assert declare_contexts([runs, _models(view, families)]) == "undeclared", "an older engine: no context flag"
    assert declare_contexts([runs, _models(view, families, ("includeModelContexts", "true"))]) == "unread"
    assert declare_contexts([runs, _models(view, families, ("includeModelContexts", [True]))]) == "unread"
    for parameters in (5, "view", None, {"name": "view"}):  # the shared reader declares nothing and never raises
        row = {**_models(view, families), "parameters": parameters}
        assert not metadata.account_catalog_supported([runs, row], MODELS)
        assert declare([runs, row]) == "unread"


def test_the_operation_predicates_keep_their_old_import_path():
    for name in ("operation_query_supported", "account_catalog_supported", "account_resource_capabilities",
                 "model_failure_evidence_supported"):
        assert getattr(wire, name) is getattr(metadata, name)


def test_an_answer_of_empty_routes_is_never_remembered_as_an_absent_route(monkeypatch):
    """``route_listed`` remembers one catalog per exact engine build: an answer whose rows have empty method and path
    raises typed and is not kept, so the next read of the same build, an older engine's readable catalog, answers."""
    from ouroboros.gateways import claudexor_run_events as run_events

    monkeypatch.setattr(run_events, "_SUPPORT", {})
    answers = [[{"method": "", "path": ""}], [{"id": "get:runs", "method": "GET", "path": "/v2/runs"},
                                              {"method": "GET", "path": MODELS, "parameters": []}]]

    class Gateway:
        engine_version, engine_build_sha = "6.6.3", "synthetic"

        def operations(self, *, timeout_sec=None):
            return answers.pop(0)

    with pytest.raises(wire.ClaudexorUnavailable) as raised:
        run_events.route_listed(Gateway(), ("GET", "/v2/runs"), timeout_sec=1)
    assert raised.value.code == "malformed_response"
    assert run_events.route_known(Gateway(), ("GET", "/v2/runs")) is None, "the empty answer was not kept"
    assert run_events.route_listed(Gateway(), ("GET", "/v2/runs"), timeout_sec=1) is True
    assert run_events.route_listed(Gateway(), ("GET", "/v2/run-events"), timeout_sec=1) is False, "a real absence"
    assert not answers, "the readable catalog was read once and kept"
