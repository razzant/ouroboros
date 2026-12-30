"""The published client contract: ``GET /api/contract`` is DERIVED from the router-verified
endpoint index, the WS envelope index and the contract TypedDicts, and every fact it
states is checked against its owner here — router, handler ingress, real producers and
consumers, the setup producer, the auth gate. A route without shapes is published as an
explicit gap (``typed: false``), never as an empty schema."""

from __future__ import annotations

import ast
import inspect
import json
import pathlib
import re
import textwrap
import typing

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros.gateway import client_contracts, endpoint_index
from ouroboros.gateway.contracts import HTTP_ENDPOINTS, WS_MESSAGE_TYPES
from ouroboros.gateway.owner_settings import ACTOR_HEADER, SURFACE_HEADER, TASK_HEADER
from ouroboros.gateway.router import collect_routes
from ouroboros.gateway.schema import (
    _BODY_MEDIA,
    _strip_qualifier,
    CONTRACT_MODULES,
    contract_document,
    contract_typed_dict,
    json_schema_for,
    validate_ingress,
)
from tests._source_scan import parse

REPO = pathlib.Path(__file__).resolve().parents[1]


def _all_shapes() -> dict:
    return {**endpoint_index.HTTP_SHAPES, **endpoint_index.AUTH_ENDPOINTS}


def _body_names(spec: str) -> list[str]:
    names = []
    for alternative in spec.split("|"):
        kind, _, item = alternative.partition("/")
        names.extend([item] if kind in _BODY_MEDIA and item else [] if kind in _BODY_MEDIA else [kind])
    return names


def test_host_notice_is_nested_and_optional_in_live_history_and_search(tmp_path):
    from ouroboros import host_notice
    from ouroboros.gateway.contracts import ChatOutbound
    from ouroboros.gateway.history_contracts import ChatHistoryMessage, ChatSearchCandidate
    from ouroboros.gateway.reference_contracts import HostNotice, HostNoticeField, HostNoticePart, HostNoticeTerm

    with TestClient(_contract_app(tmp_path)) as client:
        response = client.get("/api/contract")
    assert response.status_code == 200
    document = response.json()
    live = next(frame["outbound"] for frame in document["ws"]["messages"] if frame["type"] == "chat")
    assert live == "ChatOutbound"
    schemas = document["schemas"]
    carriers = (
        (ChatOutbound, schemas[live]),
        (ChatHistoryMessage, schemas["ChatHistoryResponse"]["properties"]["messages"]["items"]),
        (ChatSearchCandidate, schemas["ChatSearchResponse"]["properties"]["candidates"]["items"]),
    )
    assert typing.get_type_hints(HostNoticeField, include_extras=True)["notice"] is HostNotice
    notice_schema = json_schema_for(HostNotice)
    for cls, schema in carriers:
        hints = typing.get_type_hints(cls, include_extras=True)
        assert hints["notice"] is HostNotice, f"{cls.__name__}.notice must stay the nested HostNotice object"
        assert schema["properties"]["notice"] == notice_schema, cls.__name__
        assert "notice" not in schema.get("required", ()), cls.__name__
        assert not {"template", "values"} & schema["properties"].keys(), cls.__name__
    notice_hints = typing.get_type_hints(HostNotice, include_extras=True)
    assert notice_hints["template"] is str and notice_hints["values"] == dict[str, str]
    assert not notice_schema.get("required"), "every HostNotice field stays optional"
    assert notice_schema["properties"]["template"] == {"type": "string"}
    assert notice_schema["properties"]["values"] == {"type": "object"}
    assert _strip_qualifier(notice_hints["terms"]) == _strip_qualifier(
        typing.get_type_hints(HostNoticePart, include_extras=True)["terms"]) == dict[str, HostNoticeTerm]
    term_types = typing.get_type_hints(HostNoticeTerm, include_extras=True)
    assert {key: _strip_qualifier(hint) for key, hint in term_types.items()} == {"text": str, "scope": str, "code": str}
    labels = {"type": "object"}
    assert notice_schema["properties"]["terms"] == labels
    assert notice_schema["properties"]["step_text"] == {"type": "string"}
    part = notice_schema["properties"]["parts"]["items"]
    assert set(part["required"]) == {"template", "values"}
    assert part["properties"] == {"template": {"type": "string"}, "values": {"type": "object"}, "terms": labels}
    from ouroboros.gateway.owner_settings import settings_change_notice

    text, fields = settings_change_notice({"OUROBOROS_MODEL": {"new": "Low"}}, {"actor": "owner"})
    grouped = host_notice.view({"role": "system", "text": text, **fields}, lang="en")["notice"]
    assert grouped["parts"][0]["terms"] == {"old": {"text": "not set"}}  # the model name is data
    assert grouped["line"] == text and not validate_ingress(grouped, HostNotice)
    assert validate_ingress({**grouped, "parts": [{"template": 3, "values": {}}]}, HostNotice)
    # The real shapes the wire carries: the variable phrase's own producer — the same call history.py makes for
    # an omitted Project origin — fills the row's text with its values and carries the template (what gets
    # translated) beside them (never translated); an older row's plain string carries neither, and the schema
    # refuses a notice whose nested template is not a string.
    said, carried = host_notice.phrase(
        "origin_omission",
        "{n} more archived Project start message(s) are not shown here; their full copies are kept: ask in this "
        "Project for its retained openings.",
        details="room 7; query_data db='current': SELECT b.task_id, t.text FROM task_bindings b JOIN binding_texts t "
                "ON t.digest=b.text_digest WHERE b.project_chat_id=7", n=2)
    assert said == ("2 more archived Project start message(s) are not shown here; their full copies are kept: ask in "
                    "this Project for its retained openings.")
    assert carried["notice"]["values"] == {"n": "2"}
    assert carried["notice"]["template"] == ("{n} more archived Project start message(s) are not shown here; "
                                              "their full copies are kept: ask in this Project for its retained openings.")
    emitted_keys = set(carried["notice"])
    projected = host_notice.view({"text": said, **carried})
    projected_keys = set(projected["notice"])
    # Ingress accepts additional properties; check the actual producer and projection against the declared fields.
    assert emitted_keys <= set(notice_hints) and not {"line", "phrase"} & emitted_keys, emitted_keys
    assert projected_keys == emitted_keys | {"line", "phrase"} and projected_keys <= set(notice_hints), projected_keys
    assert projected["notice"]["line"].startswith(projected["notice"]["phrase"]) and projected["notice"]["phrase"] == said
    row = {"text": said, "role": "system", "ts": "2026-11-23T04:00:00Z", "is_progress": False,
           "system_type": "origin_omission", "task_id": "", **projected}
    assert not validate_ingress(row, ChatHistoryMessage), validate_ingress(row, ChatHistoryMessage)
    assert validate_ingress({**row, "notice": {**projected["notice"], "template": 3}}, ChatHistoryMessage), (
        "typed nested: a non-string template is refused on the nested object"
    )
    assert validate_ingress({**row, "notice": {**projected["notice"], "values": []}}, ChatHistoryMessage), (
        "typed nested: values must be an object"
    )
    old = host_notice.notice("task_reaper_wedged", step="restart", details="worker slot 3, deadline")
    assert not validate_ingress(old, HostNotice) and not {"template", "values"} & set(old), (
        "an older row's notice, a plain string's, carries neither template nor values and still admits"
    )


def test_a_completion_copys_answer_row_is_published_optional_live_and_in_history(tmp_path):
    """A Main completion copy's door names its answer's row (DESIGN "Project completion mirror") on both carriers the
    contract publishes: the live frame and the history row, where an older copy's is derived on read."""
    from ouroboros.gateway.contracts import ChatOutbound, NotRequired
    from ouroboros.gateway.history_contracts import ChatHistoryMessage

    with TestClient(_contract_app(tmp_path)) as client:
        schemas = client.get("/api/contract").json()["schemas"]
    for cls, schema in ((ChatOutbound, schemas["ChatOutbound"]),
                        (ChatHistoryMessage, schemas["ChatHistoryResponse"]["properties"]["messages"]["items"])):
        # Python 3.10's typing keeps typing_extensions' NotRequired wrapper, which later versions strip.
        assert typing.get_type_hints(cls, include_extras=True)["project_row_address"] in (str, NotRequired[str]), cls.__name__
        assert schema["properties"]["project_row_address"] == {"type": "string"}, cls.__name__
        assert "project_row_address" not in schema.get("required", ()), cls.__name__


def test_the_published_attachment_receipt_is_optional_on_both_answer_carriers(tmp_path):
    from ouroboros.attachment_access_rows import ACCESS, KINDS

    with TestClient(_contract_app(tmp_path)) as client:
        schemas = client.get("/api/contract").json()["schemas"]
    for schema in (schemas["ChatOutbound"], schemas["ChatHistoryResponse"]["properties"]["messages"]["items"]):
        assert "attachment_access" not in schema.get("required", ())
        receipt = schema["properties"]["attachment_access"]
        assert receipt["type"] == "array"
        assert set(receipt["items"]["required"]) == {"n", "name", "kind", "access"}
        fields = receipt["items"]["properties"]
        assert fields["access"]["enum"] == list(ACCESS) and fields["kind"]["enum"] == list(KINDS)
        assert not {"path", "sha256", "route", "account"} & fields.keys()


def test_contract_exposes_calls_without_diagnostic_probe_frames():
    from ouroboros.gateway.contracts import ChatInbound

    retired = {"realtime_execute", "realtime_prepared", "realtime_authorized",
               "realtime_refused", "realtime_finished"}
    assert not retired.intersection(endpoint_index.WS_SHAPES)
    assert "execution_transport" not in typing.get_type_hints(ChatInbound)
    document = (REPO / "docs" / "CLIENT_CONTRACT.md").read_text(encoding="utf-8")
    assert not any(frame in document for frame in retired)
    assert "POST /api/call/open" in endpoint_index.HTTP_SHAPES
    assert "conversation_finished" in endpoint_index.WS_SHAPES
    assert not validate_ingress({"type": "chat", "content": "Hello"}, ChatInbound)


def test_shapes_bind_only_indexed_routes_with_valid_bodies_that_resolve():
    assert set(endpoint_index.HTTP_SHAPES) <= set(HTTP_ENDPOINTS)
    for token, shape in _all_shapes().items():
        assert shape.responses, token
        for group in shape.responses.split():
            statuses, _, body = group.partition(":")
            assert body and all(re.fullmatch(r"(?:[1-5]\d\d|[45]xx)", s) for s in statuses.split(",")), (token, group)
            for name in _body_names(body):
                assert contract_typed_dict(name), (token, name)
        for name in _body_names(shape.request) if shape.request else []:
            assert contract_typed_dict(name), (token, name)


def test_auth_endpoints_are_the_gate_owned_public_paths(gated_client):
    from ouroboros import server_auth

    paths = {token.split(" ", 1)[1] for token in endpoint_index.AUTH_ENDPOINTS}
    assets = {'/api/widget-assets/{token}/{path:path}', '/api/widget-resources/{token}/{path:path}'}
    assert paths == {"/auth/login", "/auth/logout", *assets}
    assert paths - assets <= server_auth._PUBLIC_HTTP_PATHS
    assert gated_client.get('/api/widget-assets/' + 'x' * 43 + '/main.js').status_code == 404
    assert gated_client.get('/api/widget-resources/' + 'x' * 43 + '/page').status_code == 404
    # The inner fixture has no auth routes: these responses prove gate ownership.
    assert gated_client.get("/auth/login").status_code == 200
    logout = gated_client.get("/auth/logout", follow_redirects=False)
    assert logout.status_code == 303 and "Max-Age=0" in logout.headers["set-cookie"]


def test_ws_shapes_cover_the_frozen_ws_index_and_name_the_right_frames():
    assert isinstance(WS_MESSAGE_TYPES, tuple) and isinstance(HTTP_ENDPOINTS, tuple)
    assert set(endpoint_index.WS_SHAPES) == set(WS_MESSAGE_TYPES)
    for ws_type, (inbound, outbound) in endpoint_index.WS_SHAPES.items():
        assert inbound or outbound, ws_type
        for name in (inbound, outbound):
            if name:
                hint = typing.get_type_hints(contract_typed_dict(name))["type"]
                assert typing.get_args(hint) == (ws_type,), (ws_type, name)


_CLIENT_LOCAL_EVENTS = {"open", "close", "message", "outbound_dropped", "outbound_sent"}
_DOM_EVENTS = {"change", "click", "dragstart", "input", "submit"}
_WS_CONSUMER = re.compile(r"""\b(?:onWs|on|listen|ws\??\.on\??\.?)\(\s*['"]([a-z0-9_.]+)['"]""")
# A module's own DOM helper (``const listen = (type, handler) => mount.addEventListener(...)``, widgets.js and
# card_components.js): its DOM event names are not socket frames. Only those calls are skipped; ``onWs``/``ws.on`` stay.
_DOM_LISTEN_HELPER = re.compile(r"""const listen = \([^)]*\) => \w+\.addEventListener\(""")


def _ws_types_consumed(text):
    dom_helper = bool(_DOM_LISTEN_HELPER.search(text))
    return {match.group(1) for match in _WS_CONSUMER.finditer(text)
            if not (dom_helper and match.group(0).startswith("listen(") and match.group(1) in _DOM_EVENTS)}


def test_every_ws_type_the_builtin_client_consumes_is_published():
    """Real consumers: the SPA's subscriptions. Client-local socket events are not frames."""
    from ouroboros.review import is_gated_js_module

    helper = "const listen = (type, handler) => mount.addEventListener(type, handler);\n"
    assert _ws_types_consumed(helper + "listen('input', mark);") == set()
    assert _ws_types_consumed(helper + "onWs('input', mark); ws.on('change', mark);") == {"input", "change"}
    assert _ws_types_consumed("listen('input', mark);") == {"input"}  # no DOM helper: a socket listener
    consumed = set()
    for path in [*(REPO / "web").glob("*.js"), *(REPO / "web" / "modules").glob("*.js")]:
        if is_gated_js_module(path.relative_to(REPO).as_posix()):  # first-party, not vendored/minified
            consumed |= _ws_types_consumed(path.read_text(encoding="utf-8"))
    consumed |= {"photo", "video"}  # chat_media.js subscribes these two in a loop
    unpublished = consumed - set(WS_MESSAGE_TYPES) - _CLIENT_LOCAL_EVENTS
    assert not unpublished, f"the builtin client consumes unpublished WS types: {sorted(unpublished)}"
    assert {"ui_language_changed", "ui_i18n_updated"} <= consumed


def test_every_literal_ws_broadcast_type_is_published():
    """Real producers: every literal frame handed to a broadcast seam names an indexed type."""
    sites = [REPO / "server.py", *sorted((REPO / "ouroboros").rglob("*.py")), *sorted((REPO / "supervisor").rglob("*.py"))]
    produced: dict[str, str] = {}
    for path in sites:
        tree = parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
            if name not in {"broadcast_ws", "broadcast_ws_sync", "_broadcast", "_broadcast_fn"} or not node.args:
                continue
            frame = node.args[0]
            if not isinstance(frame, ast.Dict):
                continue
            for key, value in zip(frame.keys, frame.values):
                if isinstance(key, ast.Constant) and key.value == "type" and isinstance(value, ast.Constant):
                    produced[value.value] = f"{path.relative_to(REPO)}:{node.lineno}"
    assert {"ui_language_changed", "ui_i18n_updated", "update_status_ready"} <= set(produced)
    unpublished = {t: where for t, where in produced.items() if t not in WS_MESSAGE_TYPES}
    assert not unpublished, f"literal WS broadcasts of unpublished types: {unpublished}"


def _handler_ingress(endpoint) -> set[str]:
    """TypedDict names an endpoint (and its same-module helpers, one level) validates ingress against."""
    fn = getattr(endpoint, "__wrapped__", endpoint)
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        module_tree = ast.parse(pathlib.Path(inspect.getsourcefile(fn)).read_text(encoding="utf-8"))
    except (OSError, TypeError):
        return set()
    helpers = {n.name: n for n in module_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    found: set[str] = set()
    visited: set[str] = set()

    def scan(node, depth):
        for call in (c for c in ast.walk(node) if isinstance(c, ast.Call)):
            called = call.func.id if isinstance(call.func, ast.Name) else ""
            if called == "validate_ingress" and len(call.args) > 1 and isinstance(call.args[1], ast.Name):
                found.add(call.args[1].id)
            if depth < 1 and called in helpers and called not in visited:
                visited.add(called)
                scan(helpers[called], depth + 1)

    scan(tree, 0)
    return found


def test_request_bindings_agree_with_the_handlers_ingress_validation(tmp_path):
    checked = 0
    for route in collect_routes(data_dir=tmp_path):
        methods = sorted(m for m in (getattr(route, "methods", None) or ()) if m not in {"HEAD", "OPTIONS"})
        validated = _handler_ingress(route.endpoint) if methods else set()
        if not validated:
            continue
        checked += 1
        shapes = [endpoint_index.HTTP_SHAPES.get(f"{method} {route.path}") for method in methods]
        assert any(shapes), f"{route.path} validates {validated} but publishes no shapes"
        declared = {name for shape in shapes if shape for name in _body_names(shape.request)}
        assert declared & validated, (route.path, declared, validated)
    assert checked >= 6, "the ingress cross-check lost its subjects"


def test_core_paths_cover_every_routed_path_and_the_interface_is_only_root_and_static(tmp_path):
    def under(path, prefix):
        return path == prefix or path.startswith(prefix + "/")

    for route in collect_routes(data_dir=tmp_path):
        assert any(under(route.path, p) for p in endpoint_index.CORE_PATHS), route.path
    assert endpoint_index.INTERFACE_PATHS == ("/", "/static")
    assert under("/onboarding/static", "/onboarding")


def _contract_app(tmp_path) -> Starlette:
    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    return app


def test_the_contract_is_served_derived_and_self_consistent(tmp_path):
    with TestClient(_contract_app(tmp_path)) as client:
        response = client.get("/api/contract")
        health = client.get("/api/health").json()
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    document = response.json()
    assert document == json.loads(json.dumps(contract_document()))
    assert not validate_ingress(document, client_contracts.GatewayContractResponse)
    assert document["abi_version"] == health["abi_version"] == "7.0"
    tokens = [f"{e['method']} {e['path']}" for e in document["http"]]
    expected = [t for t in HTTP_ENDPOINTS if not t.startswith("WS ")] + list(endpoint_index.AUTH_ENDPOINTS)
    assert tokens == expected
    for entry in document["http"]:
        assert not validate_ingress(entry, client_contracts.ContractHttpEntry), entry
        token = f"{entry['method']} {entry['path']}"
        assert entry["typed"] == (token in _all_shapes()), token
        assert entry["auth"] == ("asset_lease" if entry["path"] in {'/api/widget-assets/{token}/{path:path}',
                                                                  '/api/widget-resources/{token}/{path:path}'} else
                                 "public" if entry["path"] in {"/api/health", "/auth/login", "/auth/logout",
                                                               "/api/widget-bridge.js", "/auth/mcp-client.json"}
                                 else "gate")
        for body in [entry.get("request"), *entry.get("responses", {}).values()]:
            for name in (body or {}).get("schemas", []):
                assert name in document["schemas"], (token, name)
    assert {m["type"] for m in document["ws"]["messages"]} == set(WS_MESSAGE_TYPES)
    for name, schema in document["schemas"].items():
        assert schema["type"] == "object" and "properties" in schema, name
    # Published facts the journeys rely on.
    by_token = {f"{e['method']} {e['path']}": e for e in document["http"]}
    assert by_token["GET /onboarding"]["query"] == ["builtin"]
    assert by_token["GET /auth/login"]["query"] == ["next", "builtin"]
    assert by_token["GET /api/storage/free/items"]["query"] == ["plan", "view", "cursor", "limit", "version"]
    assert by_token["GET /api/model-catalog"]["query"] == [
        "view", "provider_id", "source_id", "harness_id", "credential_profile_id", "processing_model", "contexts"]
    provider_test = by_token["POST /api/providers/test"]
    assert provider_test["request"]["schemas"] == ["ProviderTestRequest"]
    assert provider_test["responses"]["409"]["schemas"] == ["ErrorResponse"]
    provider_test_request = document["schemas"]["ProviderTestRequest"]
    assert provider_test_request["required"] == ["provider_id"]
    assert provider_test_request["properties"]["connections_if_unchanged"] == {"type": "string"}
    assert by_token["GET /auth/login"]["responses"] == {"200": {"content_type": "text/html", "schemas": []}}
    auth_login = by_token["POST /auth/login"]
    assert auth_login["request"] == {
        "content_type": "application/json | application/x-www-form-urlencoded", "schemas": ["AuthLoginRequest"],
    }
    assert auth_login["responses"] == {
        "200": {"content_type": "application/json", "schemas": ["AuthLoginResponse"]},
        "303": {"content_type": "", "schemas": []},
        "401": {"content_type": "application/json | text/html", "schemas": ["ErrorResponse"]},
    }
    assert document["schemas"]["AuthLoginRequest"]["required"] == ["password"]
    assert document["schemas"]["AuthLoginResponse"]["required"] == ["next", "ok"]
    assert document["schemas"]["AuthLoginResponse"]["properties"] == {
        "next": {"type": "string"}, "ok": {"type": "boolean"},
    }
    assert by_token["GET /api/onboarding/bootstrap"]["responses"]["200"]["schemas"] == ["OnboardingBootstrapResponse"]
    assert by_token["GET /api/tasks/{task_id}/events"]["responses"]["200"] == {
        "content_type": "text/event-stream", "schemas": ["TaskEvent"]}
    assert by_token["POST /api/chat/upload"]["request"]["content_type"] == "multipart/form-data"
    settings_read = by_token["GET /api/settings"]
    assert {"role", "window", "window_from", "window_account", "websearch_preview"} <= set(settings_read["query"])
    assert {"ResponseLimitPreview", "WebSearchRoute"} <= set(settings_read["responses"]["200"]["schemas"])
    assert settings_read["responses"]["400"]["schemas"] == ["ErrorResponse"]
    preview = document["schemas"]["ResponseLimitPreview"]
    inherited, absent = preview["properties"]["window_inheritance"]["anyOf"]
    assert "window_inheritance" in preview["required"] and absent == {"type": "null"}
    assert inherited["type"] == "object" and inherited["properties"] == {
        "role": {"type": "string"}, "tokens": {"type": "integer"}, "limited_by_account": {"type": "boolean"}}
    assert set(inherited["required"]) == set(inherited["properties"])
    assert by_token["POST /api/settings"]["responses"]["503"]["schemas"] == ["SettingsWriteRefusal"]
    assert by_token["POST /api/engine-connections/{name}/silent-period"]["headers"] == [
        SURFACE_HEADER, ACTOR_HEADER, TASK_HEADER,
    ]
    assert set(by_token["POST /api/decisions"]["responses"]["503"]["schemas"]) == {"DecisionResponse", "ErrorResponse"}
    assert {"decision_id", "state", "error", "reason"} <= document["schemas"]["DecisionResponse"]["properties"].keys()
    assert by_token["GET /api/tasks/{task_id}"]["path_params"] == ["task_id"]
    [schedule_request] = by_token["POST /api/schedules"]["request"]["schemas"]
    schedule = document["schemas"][schedule_request]
    template = schedule["properties"]["task"]
    assert schedule["required"] == ["trigger"] and not template.get("required")
    fields = template["properties"]
    for field, kind in {"project_id": "string", "chat_id": "integer", "context": "string"}.items():
        assert fields[field] == {"anyOf": [{"type": kind}, {"type": "null"}]}, field
    for field in ("text", "description"):
        assert fields[field] == {"type": "string"}, field
    [schedule_conflict] = by_token["POST /api/schedules"]["responses"]["409"]["schemas"]
    refusal = document["schemas"][schedule_conflict]
    assert refusal["required"] == ["error"] and refusal["properties"] == {
        "error": {"type": "string"}, "audit": {"enum": ["unconfirmed", "not_written"]},
        "operation_id": {"type": "string"}, "adopted": {"type": "boolean"},
        "adoption_audit": {"type": "string"}, "adoption_operation_id": {"type": "string"},
    }
    assert by_token["GET /api/extensions/{skill}/module/{entry:path}"]["path_params"] == ["skill", "entry"]
    assert all(entry["typed"] for entry in document["http"]), "every indexed route publishes its shapes"
    assert by_token["GET /api/reset"]["responses"]["200"]["schemas"] == ["ResetResponse"]
    reset = by_token["POST /api/reset/v1"]
    assert reset["request"]["schemas"] == ["ResetRequest"]
    assert reset["responses"]["200"]["schemas"] == ["ResetResponse"]
    legacy = by_token["POST /api/reset"]["responses"]
    assert {status: body["schemas"] for status, body in legacy.items()} == {
        "400": ["ErrorResponse"], "409": ["ErrorResponse"],
    }
    assert by_token["POST /api/claudexor/account-resets"]["headers"] == ["Idempotency-Key!"]
    login = by_token["POST /api/claudexor/login"]["responses"]
    assert login["200"]["schemas"] == ["ClaudexorLoginJobResponse"]
    for status in ("400", "409", "503", "4xx", "5xx"):
        assert set(login[status]["schemas"]) == {"ClaudexorLoginJobProblem", "ErrorResponse"}
    assert "2xx" not in login, "only refused maintenance statuses pass through"
    assert "served_ui" in document["schemas"]["StateResponse"]["properties"]
    history = document["schemas"]["ChatHistoryResponse"]["properties"]["messages"]["items"]
    assert {"text", "role", "ts", "is_progress", "system_type", "task_id"} <= set(history["required"])
    reply = history["properties"]["reply_to"]
    assert reply["properties"]["project_notice"] == {"enum": [True]}
    assert "project_notice" not in reply.get("required", ())


def test_published_update_status_letter_matches_the_real_projection(tmp_path):
    from ouroboros.gateway.management_contracts import UpdateLetter
    from ouroboros.update_letter import project_letter

    with TestClient(_contract_app(tmp_path)) as client:
        reply = client.get("/api/contract")
    assert reply.status_code == 200
    document = reply.json()
    entry = next(row for row in document["http"] if row["method"] == "GET" and row["path"] == "/api/update/status")
    assert entry["responses"]["200"]["schemas"] == ["UpdateStatusResponse"]
    shape = json_schema_for(UpdateLetter)
    assert document["schemas"]["UpdateStatusResponse"]["properties"]["letter"]["anyOf"] == [shape, {"type": "null"}]

    view = project_letter({"state": "ready", "text": "A new settings page", "revision": 1},
                          head_sha="", latest_sha="")
    assert view is not None and view["text"] == "A new settings page"
    assert set(view) == set(shape["properties"])
    assert not validate_ingress(view, UpdateLetter)
    assert project_letter(None, head_sha="", latest_sha="") is None


def test_published_remote_return_receipt_names_an_unlisted_ending_beside_the_earlier_form(tmp_path):
    """The card's delivery receipt as ``GET /api/contract`` publishes it: ``outcome`` is optional and only ``released``,
    ``unavailable`` or ``ended``, how an ``unlisted`` return settled (``delegate_folder_results._unlisted``). A receipt kept
    before it has none; the card's reader (``remote_returns.card_return_receipt``) reads each from its capture's
    ``returned.json`` as kept, and each matches the published shape."""
    from ouroboros.gateway.engine_connection_contracts import RemoteReturned
    from ouroboros.remote_returns import RETURNED_MANIFEST, card_return_receipt

    with TestClient(_contract_app(tmp_path)) as client:
        reply = client.get("/api/contract")
    assert reply.status_code == 200
    listing = reply.json()["schemas"]["EngineConnectionsResponse"]["properties"]
    shape = json_schema_for(RemoteReturned)
    for carrier in (listing["sessions"]["items"], listing["places"]["items"]):
        assert carrier["properties"]["returned"]["anyOf"] == [shape, {"type": "null"}]
    assert shape["properties"].get("outcome") == {"enum": ["released", "unavailable", "ended"]}
    assert shape["properties"]["state"] == {"type": "string"}
    assert shape["required"] == ["at", "changed_files", "evidence_files", "ignored", "state"]

    kept = {"earlier": {"state": "applied", "changed_files": 2, "evidence_files": 1, "at": 1795000000.0},
            "unlisted": {"state": "unlisted", "outcome": "unavailable", "changed_files": None, "evidence_files": None,
                         "at": None}}
    for name, receipt in kept.items():
        (tmp_path / name).mkdir()
        (tmp_path / name / RETURNED_MANIFEST).write_text(json.dumps(
            {"folder": "", "files": [], "receipt": receipt, "receipted_outputs": 0}), encoding="utf-8")
        read = card_return_receipt(tmp_path / name)
        assert read == {**receipt, "ignored": 0} and not validate_ingress(read, RemoteReturned), (name, read)
    assert [validate_ingress({**read, "outcome": value}, RemoteReturned)
            for value in ("released", "unavailable", "ended", "delivered")] == [
        [], [], [], ["outcome must be one of: released, unavailable, ended"]]


def test_published_remote_permission_view_is_shared_without_listing_only_fields(tmp_path):
    from ouroboros.gateway.engine_connection_contracts import RemotePermissionResponse, RemotePolicyChange
    from ouroboros.remote_deadline import view

    with TestClient(_contract_app(tmp_path)) as client:
        reply = client.get("/api/contract")
    assert reply.status_code == 200
    schemas = reply.json()["schemas"]
    listing = schemas["EngineConnectionsResponse"]["properties"]["sessions"]["items"]
    post = schemas["RemotePermissionResponse"]
    permission = post["properties"]["view"]
    listing_only = {"invocation_id", "run_id", "started_here", "files_waiting"}
    assert set(listing["properties"]) - set(permission["properties"]) == listing_only
    assert set(listing["required"]) - set(permission["required"]) == listing_only
    assert all(listing["properties"][name] == prop for name, prop in permission["properties"].items())
    assert "view" not in post["required"]
    assert "pending_change" not in permission["required"]
    assert permission["properties"]["pending_change"]["anyOf"] == [json_schema_for(RemotePolicyChange), {"type": "null"}]

    actual = view({"connection": "vps", "installation_id": "inst-test"})
    assert not (listing_only & actual.keys())
    actual.pop("pending_change", None)  # an older host omitted it
    assert not validate_ingress({"outcome": "record_busy"}, RemotePermissionResponse)
    assert not validate_ingress({"outcome": "unconfirmed", "view": actual}, RemotePermissionResponse)
    earlier = {"policy": "finish_until", "finish_until": 1_900_000_000.0, "at": 1_899_999_000.0,
               "code": "", "state": "unconfirmed"}
    for pending in (None, earlier):
        assert not validate_ingress({"outcome": "pending", "view": {**actual, "pending_change": pending}},
                                    RemotePermissionResponse)
    assert validate_ingress({"outcome": "pending", "view": {**actual, "pending_change": {"policy": "stop"}}},
                            RemotePermissionResponse)


def test_contract_modules_name_typed_dicts_only():
    for module_name in CONTRACT_MODULES:
        module = __import__(module_name, fromlist=["__all__"])
        for name in getattr(module, "__all__", ()):
            obj = getattr(module, name)
            if isinstance(obj, type) and hasattr(obj, "__required_keys__"):
                assert json_schema_for(obj)["type"] == "object", name


def test_role_bind_id_is_optional_on_both_writers_and_addressed_on_read():
    for request in (client_contracts.SettingsSaveRequest, client_contracts.OwnerSafetyModelRequest):
        schema = json_schema_for(request)
        for field in ("fast_bind_id", "role_fast", "agent_fast", "agent_processing"):
            assert schema["properties"][field] == {"type": "string"}
            assert field not in schema.get("required", ())
    meta = json_schema_for(client_contracts.SettingsReadResponse)["properties"]["_meta"]
    available = meta["properties"]["available_subagents"]
    assert available["properties"]["processing_revisions"] == {"type": "object"}
    assert "processing_revisions" not in available.get("required", ())
    assert "fast_bind_ids" not in meta.get("required", ())
    confirmations = meta["properties"]["fast_bind_ids"]
    for family in ("roles", "agents"):
        assert confirmations["properties"][family] == {"type": "object"}
        assert family in confirmations["required"]


def test_the_setup_bootstrap_types_mirror_the_producer_rows():
    from ouroboros import setup_bootstrap as producer
    from ouroboros.gateway.contracts import OnboardingCompleteRequest
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers
    from ouroboros.settings_launch_inputs import role_map_layer_key

    draft = typing.get_type_hints(OnboardingCompleteRequest)
    assert not {"role_fast", "role_fast_if_unchanged", "agent_fast", "agent_fast_if_unchanged",
                "agent_processing", "fast_bind_id"}.intersection(draft)
    assert "agent_fast_status" not in typing.get_type_hints(client_contracts.OnboardingSubagentsPreviewResponse)
    bootstrap = producer.build_setup_bootstrap({}, "web", fresh_install=True)
    assert set(bootstrap) == set(typing.get_type_hints(client_contracts.SetupBootstrap))
    contract = bootstrap["contract"]
    assert set(contract) == set(typing.get_type_hints(client_contracts.SetupContract))
    rows = {
        "steps": client_contracts.SetupStep, "providerFields": client_contracts.SetupProviderField,
        "modelSlots": client_contracts.SetupModelSlot,
        "runtimeModes": client_contracts.SetupModeChoice, "localRoutingModes": client_contracts.SetupLocalRoutingMode,
        "budgetFields": client_contracts.SetupBudgetField, "subscriptionFields": client_contracts.SetupSubscriptionField,
    }
    for key, cls in rows.items():
        for row in contract[key]:
            assert set(row) == set(typing.get_type_hints(cls)), key
    profile_fields = set(typing.get_type_hints(client_contracts.SetupProviderProfile))
    for kind, profile in contract["providerProfiles"].items():
        assert set(profile) == (profile_fields if kind == "openai-compatible" else profile_fields - {"kimiEffort"}), kind
    effort = contract["providerProfiles"]["openai-compatible"]["kimiEffort"]
    assert set(effort) == set(typing.get_type_hints(client_contracts.SetupKimiEffort))
    for rules in effort["profiles"].values():
        assert set(rules) == set(typing.get_type_hints(client_contracts.SetupKimiEffortProfile))
    for preset in bootstrap["localPresets"].values():
        assert set(preset) == set(typing.get_type_hints(client_contracts.SetupLocalPreset))
    assert set(bootstrap["spendingLimit"]) == set(typing.get_type_hints(client_contracts.SetupSpendingLimit))
    assert bootstrap["localPresets"]["qwen36-35b-a3b"]["memoryGb"] is None  # not measured is said, never guessed
    fixed = set(typing.get_type_hints(client_contracts.SetupInitialState))
    keyed = {row["stateKey"] for name in ("providerFields", "budgetFields", "modelSlots") for row in contract[name]}
    initial = set(bootstrap["initialState"])
    tokens = {"role_tiers_if_unchanged", "connections_if_unchanged"}
    assert initial == (fixed - {"retainedTier"} - tokens) | keyed
    saved = producer.build_setup_bootstrap({}, "web", document={})
    assert set(saved["initialState"]) == initial | tokens
    kept = producer.build_setup_bootstrap({}, "web", document={"OUROBOROS_PROCESSING_PREFERENCE": "fast"})
    assert set(kept["initialState"]) == fixed | keyed
    assert set(kept["initialState"]["retainedTier"]) == {"tier", "launch"}
    # Saving Default for one role keeps the global tier for the others.
    edited = producer.build_setup_bootstrap({}, "web", document={
        "OUROBOROS_PROCESSING_PREFERENCE": "fast", tiers: '{"vision":""}', role_map_layer_key(tiers): True,
    })
    fact = edited["initialState"]["retainedTier"]
    assert set(fact) == set(typing.get_type_hints(client_contracts.RetainedTier))
    assert fact["tier"] == "fast" and fact["chosen"] == ["vision"]
    for sample in (bootstrap, saved, kept, edited):
        assert not validate_ingress(json.loads(json.dumps(sample)), client_contracts.SetupBootstrap)


def test_the_bootstrap_read_writes_nothing_and_equals_the_page_bootstrap(tmp_path, monkeypatch):
    from ouroboros import config as cfg

    settings_path = tmp_path / "data" / "settings.json"
    settings_path.parent.mkdir()
    monkeypatch.setattr(cfg, "SETTINGS_PATH", settings_path)
    monkeypatch.setattr(cfg, "DATA_DIR", settings_path.parent)
    with TestClient(_contract_app(tmp_path)) as client:
        response = client.get("/api/onboarding/bootstrap")
        page = client.get("/onboarding")
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    body = response.json()
    assert not validate_ingress(body, client_contracts.OnboardingBootstrapResponse)
    assert body["ready"] is False and body["bootstrap"]["freshInstall"] is True
    embedded = re.search(r"window\.__OURO_ONBOARDING_BOOTSTRAP__ = (\{.*?\});\n", page.text, re.S)
    assert embedded and json.loads(embedded.group(1)) == body["bootstrap"]
    assert not settings_path.exists(), "a bootstrap read authored settings.json"


# --- the auth gate: anonymous refusal and a same-origin return ----------------------------

def _remote_client_behind_the_gate(inner, tmp_path, monkeypatch):
    """A client for ``inner`` as a remote peer behind the network password gate (password ``gate-test-password``)."""
    from ouroboros import config as cfg
    from ouroboros import server_auth

    monkeypatch.setenv("OUROBOROS_NETWORK_PASSWORD", "gate-test-password")
    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server_auth, "_auth_secret_cache", None)
    gate = server_auth.NetworkAuthGate(inner)

    async def remote_peer(scope, receive, send):
        if scope["type"] in {"http", "websocket"}:
            scope = {**scope, "client": ("198.51.100.7", 40000)}
        await gate(scope, receive, send)

    return TestClient(remote_peer, base_url="http://testserver")


@pytest.fixture
def gated_client(tmp_path, monkeypatch):
    inner = Starlette(routes=[Route("/api/ping", lambda request: __import__(
        "starlette.responses", fromlist=["JSONResponse"]).JSONResponse({"ok": True}))])
    return _remote_client_behind_the_gate(inner, tmp_path, monkeypatch)


@pytest.mark.parametrize(("next_url", "expected"), [
    ("/", "/"),
    ("/?_ouro_reason=x#chat", "/?_ouro_reason=x#chat"),
    ("/projects/a?b=1", "/projects/a?b=1"),
    ("//evil.example", "/"),
    ("/\\evil.example", "/"),
    ("/\t/evil.example", "/"),
    ("/\n/evil.example", "/"),
    ("https://evil.example/", "/"),
    ("javascript:alert(1)", "/"),
    ("", "/"),
])
def test_the_login_return_stays_on_the_same_origin(next_url, expected):
    from ouroboros.server_auth import _sanitize_next_url

    assert _sanitize_next_url(next_url) == expected


def test_anonymous_requests_are_refused_and_login_returns_to_the_sanitized_page(gated_client):
    refused = gated_client.get("/api/ping")
    assert refused.status_code == 401 and refused.json() == {"error": "Authentication required."}
    wrong = gated_client.post("/auth/login", json={"password": "nope", "next": "/"})
    assert wrong.status_code == 401 and "set-cookie" not in wrong.headers
    ok = gated_client.post("/auth/login", json={"password": "gate-test-password", "next": "/\\evil.example"})
    assert ok.status_code == 200 and ok.json() == {"ok": True, "next": "/"}
    assert not validate_ingress(ok.json(), client_contracts.AuthLoginResponse)
    assert gated_client.get("/api/ping").status_code == 200  # the cookie jar now carries the session
    form = gated_client.post("/auth/login", data={"password": "gate-test-password", "next": "/ui?x=1"},
                             follow_redirects=False)
    assert form.status_code == 303 and form.headers["location"] == "/ui?x=1"


def test_an_anonymous_websocket_is_refused_before_accept(gated_client):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with gated_client.websocket_connect("/ws"):
            pass


# --- the public interface configuration: a named contract behind the ordinary gate ----------

def test_the_public_configuration_is_a_live_named_contract_of_string_values(tmp_path, monkeypatch):
    from ouroboros import server_process
    from ouroboros.server_web import ServedUI, api_ui_config
    from tests._client_contract import assert_bound

    monkeypatch.setattr(server_process, "_applied_restart_settings", {})
    routes = collect_routes(data_dir=tmp_path)
    assert [(route.path, sorted(route.methods)) for route in routes
            if getattr(route, "endpoint", None) is api_ui_config] == [("/api/ui/config", ["GET", "HEAD"])]
    app = Starlette(routes=routes)
    app.state.drive_root = tmp_path
    ServedUI(REPO).apply(app, {}, environ={"OUROBOROS_UI_PUBLIC_Theme": "ocean", "OUROBOROS_UI_PUBLIC_EMPTY": "",
                                           "OUROBOROS_NETWORK_PASSWORD": "never-public"})
    with TestClient(app) as client:
        document = client.get("/api/contract").json()
        answer = client.get("/api/ui/config", params={"name": "OUROBOROS_NETWORK_PASSWORD"})
    entry = next(e for e in document["http"] if (e["method"], e["path"]) == ("GET", "/api/ui/config"))
    assert entry["typed"] and entry["auth"] == "gate" and not {"query", "headers", "request"} & entry.keys()
    assert entry["responses"] == {"200": {"content_type": "application/json", "schemas": ["UiPublicConfigResponse"]}}
    schema = document["schemas"]["UiPublicConfigResponse"]
    assert schema["properties"] == {} and "required" not in schema and "dict[str, str]" in schema["description"]
    assert answer.status_code == 200 and answer.headers["cache-control"] == "no-store"
    assert answer.json() == {"Theme": "ocean", "EMPTY": ""} and "never-public" not in answer.text
    assert all(isinstance(value, str) for value in answer.json().values())
    # An open map without declared keys: its keys are the operator's names, so no closed-key check applies.
    assert assert_bound("GET /api/ui/config", answer, closed=False) == "UiPublicConfigResponse"


def test_the_public_configuration_keeps_the_ordinary_ui_access_and_origin_rules(tmp_path, monkeypatch):
    from ouroboros import server_process
    from ouroboros.browser_boundary import CROSS_ORIGIN_CODE
    from ouroboros.server_web import ServedUI

    monkeypatch.setattr(server_process, "_applied_restart_settings", {})
    paths = ("/api/ui/config", "/api/ui/preferences")  # the new read beside an existing UI read
    inner = Starlette(routes=[route for route in collect_routes(data_dir=tmp_path)
                              if getattr(route, "path", "") in paths])
    inner.state.drive_root = tmp_path
    ServedUI(REPO).apply(inner, {}, environ={"OUROBOROS_UI_PUBLIC_THEME": "ocean"})
    client = _remote_client_behind_the_gate(inner, tmp_path, monkeypatch)
    cross_site = {"Origin": "https://elsewhere.example", "Sec-Fetch-Site": "cross-site"}

    def answers(headers=None):
        return [(r.status_code, r.json()) for r in (client.get(path, headers=headers) for path in paths)]

    def assert_refused(status, headers=None):
        config, preferences = answers(headers)
        assert config == preferences and config[0] == status
        body = config[1]
        assert isinstance(body["error"], str) and body["error"].strip()
        if status == 403:
            assert body["code"] == CROSS_ORIGIN_CODE

    assert_refused(401)
    assert_refused(403, cross_site)
    assert client.post("/auth/login", json={"password": "gate-test-password", "next": "/"}).status_code == 200
    same_site = answers({"Sec-Fetch-Site": "same-origin"})
    assert [status for status, _ in same_site] == [200, 200] and same_site[0][1] == {"THEME": "ocean"}
    assert_refused(403, cross_site)  # a session never lets another site's page read either
