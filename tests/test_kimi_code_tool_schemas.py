"""Kimi Code's copy of the tool schemas (``kimi_code.tool_schemas``): the four offline-observed refusal shapes folded,
every other shape sent as written, each local pointer still reaching what it named. The shipped tool registry is checked
here instead of a send-time refusal."""
from __future__ import annotations

import copy

import pytest

from ouroboros import kimi_code
from tests._kimi_code_fixtures import chat, stub as stub_fixture

stub = stub_fixture  # the shared fixture, under the name these tests request


def _tool(parameters, name="fixture_tool"):
    return [{"type": "function", "function": {"name": name, "parameters": parameters}}]


def _projected(parameters):
    tools = _tool(parameters)
    before = copy.deepcopy(tools)
    [tool] = kimi_code.tool_schemas(tools)
    assert tools == before  # runtime validation keeps the original
    return tool["function"]["parameters"]


def _observed(node, path="$"):
    """Where one of the four offline-observed refusals (walle 1c465b93, 2026-12-10) remains: a type list with a
    default or with array items, ``exclusiveMinimum``, ``uniqueItems``."""
    if not isinstance(node, dict):
        return ""
    types = node.get("type")
    if isinstance(types, list) and ("default" in node or ("array" in types and "items" in node)):
        return f"{path}/type"
    for key in ("exclusiveMinimum", "uniqueItems"):
        if key in node:
            return f"{path}/{key}"
    return next((hit for segments, child in kimi_code._schema_children(node)
                 if (hit := _observed(child, "/".join((path, *segments))))), "")


def _unresolved_refs(schema):
    """Each local ``$ref`` or ``$dynamicRef`` of ``schema`` that no longer reaches a schema in it, read by an offline
    resolver."""
    from referencing import Registry
    from referencing.exceptions import Unresolvable
    from referencing.jsonschema import DRAFT202012, specification_with

    def walk(node, path, resolver, dialect):
        for keyword in ("$ref", "$dynamicRef"):
            ref = node.get(keyword)
            if isinstance(ref, str) and ref.startswith("#"):
                try:
                    if not isinstance(resolver.lookup(ref).contents, (dict, bool)):
                        yield f"{path}/{keyword}"
                except (Unresolvable, ValueError, TypeError):  # e.g. a nonnumeric segment through an array
                    yield f"{path}/{keyword}"
        for segments, child in kimi_code._schema_children(node):
            if isinstance(child, dict):
                inner = specification_with(child.get("$schema") or "", default=dialect)
                yield from walk(child, "/".join((path, *segments)),
                                resolver.in_subresource(inner.create_resource(child)), inner)

    dialect = specification_with(schema.get("$schema") or "", default=DRAFT202012)
    return list(walk(schema, "$", Registry().resolver_with_root(dialect.create_resource(schema)), dialect))


def test_the_shipped_tool_registry_keeps_no_observed_shape_and_every_pointer():
    from jsonschema import Draft202012Validator

    from ouroboros.tool_policy import select_tool_schemas
    from tests.provider_contract_catalog import shipped_builtin_tool_schemas

    catalog = shipped_builtin_tool_schemas()
    main = select_tool_schemas(catalog, context_mode="max").schemas
    assert 0 < len(main) < len(catalog)
    for schemas in (main, catalog):
        before = copy.deepcopy(schemas)
        projected = kimi_code.tool_schemas(schemas)
        assert schemas == before
        assert [tool["function"]["name"] for tool in projected] == [tool["function"]["name"] for tool in schemas]
        for tool in projected:
            name, parameters = tool["function"]["name"], tool["function"]["parameters"]
            assert not _observed(parameters), (name, _observed(parameters))
            assert not _unresolved_refs(parameters), name
            Draft202012Validator.check_schema(parameters)
    props = {tool["function"]["name"]: tool["function"]["parameters"]["properties"] for tool in projected}
    for field in (props["memory_mark"]["release_ids"], props["chronicle_write"]["covers"]["properties"]["note_ids"]):
        assert "Items must be unique." in field["description"]


@pytest.mark.parametrize("keyword, shape", [
    *[(key, "named") for key in ("properties", "patternProperties", "dependentSchemas", "$defs", "definitions", "dependencies")],
    *[(key, "list") for key in ("anyOf", "allOf", "oneOf", "prefixItems")],
    *[(key, "single") for key in ("items", "not", "if", "then", "else", "additionalProperties",
                                 "additionalItems", "contains", "propertyNames", "unevaluatedItems", "unevaluatedProperties",
                                 "contentSchema")],
    ("items", "list"),
])
def test_tool_schema_projects_nested_schema_keywords(keyword, shape):
    child = {"type": "number", "minimum": 7, "exclusiveMinimum": True}
    nested = {"named": {"nested": child}, "list": [child], "single": child}[shape]
    kimi_code._schema({keyword: nested})
    assert child == {"type": "number", "minimum": 7, "description": "Value must be greater than 7."}


def test_tool_schema_folded_values_keep_json_and_draft4_meaning():
    node = {"type": ["boolean", "null"], "default": False, "exclusiveMinimum": False, "minimum": 7}
    kimi_code._schema(node)
    assert node == {"type": ["boolean", "null"], "minimum": 7, "description": "Default: false."}


def test_a_shape_outside_the_four_is_sent_as_written(stub):
    """Draft 4's ``exclusiveMinimum: true`` with no ``minimum`` has no floor to state: it goes as written and the
    provider decides; nothing is refused before the send."""
    server, _ = stub
    measurement = {"oneOf": [{"type": "number", "exclusiveMinimum": True}, {"type": "string"}]}
    tools = _tool({"type": "object", "properties": {"measurement": measurement}}, "custom_fixture")
    before = copy.deepcopy(tools)
    assert chat(tools=tools)[0]["content"] == "OK"
    assert tools == before
    assert server.requests[0][1]["tools"][0]["function"]["parameters"]["properties"]["measurement"] == measurement


@pytest.mark.parametrize("nullable", [False, True])
def test_a_pointer_to_the_items_keeps_its_array_as_written_on_the_wire(stub, nullable):
    server, _ = stub
    schema = {"type": "object", "properties": {
        "a/b~c": {"type": ["array", "null"] if nullable else "array", "items": {"type": "string"}},
        "entry": {"$ref": "#/properties/a~1b~0c/items"},
    }}
    tools = _tool(schema, "list_fixture")
    before = copy.deepcopy(tools)
    assert chat(tools=tools)[0]["content"] == "OK"
    sent = server.requests[0][1]["tools"][0]["function"]["parameters"]
    assert tools == before and sent == schema and not _unresolved_refs(sent)


LIST = {"type": ["array", "null"], "items": {"type": "object", "properties": {"x": {"type": "string"}}}}


@pytest.mark.parametrize("pointer, folds", [
    ("#/$defs/other", True),
    ("#/properties/list", True),  # the array node itself stays where it was
    ("#/properties/list/items", False),
    ("#/properties/list/items/properties/x", False),
    ("#/properties/li%73t/items", False),  # a percent-encoded fragment names the same items
])
def test_a_nullable_array_folds_only_where_no_local_pointer_reaches_its_items(pointer, folds):
    parameters = {"type": "object", "$defs": {"other": {"type": "string"}},
                  "properties": {"list": copy.deepcopy(LIST), "entry": {"$ref": pointer}}}
    projected = _projected(parameters)
    expected = {"anyOf": [{"type": "array", "items": LIST["items"]}, {"type": "null"}]} if folds else LIST
    assert projected["properties"]["list"] == expected
    assert projected["properties"]["entry"] == {"$ref": pointer} and not _unresolved_refs(projected)


@pytest.mark.parametrize("place", ["another-document", "embedded-resource", "dynamic-another-document"])
def test_pointers_the_copy_cannot_place_keep_every_nullable_array_as_written(place):
    """A pointer into another document or from inside an embedded resource is not placed by this projection: no array
    moves, while the shapes that move nothing are still folded."""
    elsewhere = {
        "another-document": {"$ref": "https://example.invalid/schema.json#/properties/list/items"},
        "embedded-resource": {"$id": "https://example.invalid/inner.json", "properties": {"p": {"$ref": "#/properties/q"}}},
        "dynamic-another-document": {"$dynamicRef": "https://example.invalid/schema.json#/properties/list/items"},
    }[place]
    tags = {"type": "array", "items": {"type": "string"}, "uniqueItems": True}
    projected = _projected({"type": "object", "properties": {
        "list": copy.deepcopy(LIST), "tags": tags, "elsewhere": elsewhere}})
    assert projected["properties"]["list"] == LIST and projected["properties"]["elsewhere"] == elsewhere
    assert projected["properties"]["tags"] == {"type": "array", "items": {"type": "string"},
                                               "description": "Items must be unique."}


def test_an_anchor_follows_its_schema_when_the_array_moves():
    item = {"$anchor": "item", "type": "string"}
    projected = _projected({"type": "object", "properties": {"list": {"type": ["array", "null"], "items": item},
                                                            "entry": {"$ref": "#item"}}})
    assert projected["properties"]["list"] == {"anyOf": [{"type": "array", "items": item}, {"type": "null"}]}
    assert not _unresolved_refs(projected)


PAIR = [{"type": "string"}, {"type": "integer"}]


@pytest.mark.parametrize("dialect,tuple_schema", [
    ("2020-12", {"type": ["array", "null"], "prefixItems": PAIR, "items": False}),
    ("draft-07", {"type": ["array", "null"], "items": PAIR, "additionalItems": False}),
])
@pytest.mark.parametrize("union", [False, True], ids=["alone", "beside-anyOf"])
def test_a_nullable_tuple_keeps_its_meaning_through_the_kimi_projection(dialect, tuple_schema, union):
    """A tuple's keywords read each other in one schema object, so the projection moves them together."""
    from jsonschema import Draft7Validator, Draft202012Validator

    validator = Draft202012Validator if dialect == "2020-12" else Draft7Validator
    # The union narrows what the tuple allows (no empty array), so it is no mask over the tuple's own tail.
    pair = {**tuple_schema, **({"anyOf": [{"minItems": 1}, {"type": "null"}]} if union else {})}
    parameters = {"type": "object", "properties": {"pair": pair}}
    projected = _projected(parameters)
    assert "type" not in projected["properties"]["pair"]
    for value in (None, [], ["a"], ["a", 1], ["a", 1, "extra"], [1], [1, "a"], "text"):
        instance = {"pair": value}
        assert validator(parameters).is_valid(instance) == validator(projected).is_valid(instance), value


MOVED = {"anyOf": [{"type": "array", "items": LIST["items"]}, {"type": "null"}]}


@pytest.mark.parametrize("keyword", ["$ref", "$dynamicRef"])
@pytest.mark.parametrize("pointer, kept", [
    ("#/$defs/other", set()),
    ("#/properties%2Flist%2Fitems", {"list"}),  # RFC 6901: the fragment is decoded first, then split
    ("#/properties/a~1b/items", {"a/b"}),
    ("#/properties/a~01b/items", {"a~1b"}),  # unescaped once: ~01 is the name a~1b, never a/b
    ("#/properties/a%7E01b/items", {"a~1b"}),
])
def test_a_pointer_by_either_keyword_keeps_only_the_array_it_reaches(keyword, pointer, kept):
    """A ``$dynamicRef`` with a JSON-pointer fragment resolves as ``$ref`` does; every array no pointer reaches folds."""
    from jsonschema import Draft202012Validator

    arrays = {name: copy.deepcopy(LIST) for name in ("list", "a/b", "a~1b")}
    projected = _projected({"type": "object", "$defs": {"other": {"type": "string"}},
                            "properties": {**arrays, "entry": {keyword: pointer}}})
    assert {name: projected["properties"][name] for name in arrays} == {
        name: LIST if name in kept else MOVED for name in arrays}
    assert projected["properties"]["entry"] == {keyword: pointer} and not _unresolved_refs(projected)
    Draft202012Validator.check_schema(projected)


@pytest.mark.parametrize("keyword", ["$ref", "$dynamicRef"])
def test_a_pointer_into_a_tuple_keeps_the_tuple_where_it_was(keyword):
    pair = {"type": ["array", "null"], "prefixItems": PAIR, "items": False}
    projected = _projected({"type": "object", "properties": {
        "pair": copy.deepcopy(pair), "first": {keyword: "#/properties/pair/prefixItems/0"}, "list": copy.deepcopy(LIST)}})
    assert projected["properties"]["pair"] == pair and projected["properties"]["list"] == MOVED
    assert not _unresolved_refs(projected)


def test_a_dynamic_anchor_is_no_path_and_follows_its_schema():
    item = {"$dynamicAnchor": "item", "type": "string"}
    projected = _projected({"type": "object", "properties": {"list": {"type": ["array", "null"], "items": item},
                                                            "entry": {"$dynamicRef": "#item"}}})
    assert projected["properties"]["list"] == {"anyOf": [{"type": "array", "items": item}, {"type": "null"}]}
    assert not _unresolved_refs(projected)
