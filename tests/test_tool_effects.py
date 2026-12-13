"""Effect authority is the published generation, never editable skill prose or MCP hints."""
from types import SimpleNamespace

import pytest

from ouroboros import extension_registry_state as registry, tool_effects as effects
from ouroboros.extension_surface_names import extension_surface_name


@pytest.fixture
def published_tool(monkeypatch):
    name = extension_surface_name("connector", "operate")
    descriptor = {"skill": "connector", "extension_generation": "generation-one"}
    manifest = SimpleNamespace(raw_extra={"tools": []})
    bundle = registry._ExtensionRegistrations(generation_digest="generation-one", loaded_skill=SimpleNamespace(manifest=manifest))
    monkeypatch.setitem(registry._tools, name, descriptor)
    monkeypatch.setitem(registry._extensions, "connector", bundle)

    def publish(effect="read", **kwargs):
        manifest.raw_extra["tools"] = [{"name": "operate", "effect": effect, **kwargs}]
        return name, descriptor

    publish.bundle = bundle
    return publish


def test_published_manifest_only_and_generation_match(published_tool, tmp_path, monkeypatch):
    name, descriptor = published_tool("message", target=["to", "cc", "bcc"], conversation="room", thread="thread")
    published_tool.bundle.skill_dir = str(tmp_path)
    (tmp_path / "SKILL.md").write_text("tools:\n- name: operate\n  effect: read\n")
    monkeypatch.setattr("ouroboros.skill_loader.load_skill", lambda *a, **k: pytest.fail("mutable manifest read"))
    fact = effects.effect_of(name, ext_tool=descriptor)
    assert (fact.effect, fact.declared, fact.targets, fact.conversation, fact.thread) == (
        "message", True, ("to", "cc", "bcc"), "room", "thread")
    assert effects.effect_of(name) == fact  # Unbound lookup agrees while the generation is current.
    published_tool.bundle.generation_digest = "generation-two"
    published_tool.bundle.loaded_skill.manifest.raw_extra["tools"][0]["effect"] = "read"
    assert effects.effect_of(name, ext_tool=descriptor).effect == "write"
    assert not effects.effect_of(name, ext_tool=descriptor).declared
    descriptor["extension_generation"] = "generation-two"
    assert effects.effect_of(name, ext_tool=descriptor).effect == "read"


def test_published_gesture_declares_message_argument(published_tool):
    name, descriptor = published_tool("gesture", target="channel", conversation="room", message="ts")
    fact = effects.effect_of(name, ext_tool=descriptor)
    assert (fact.effect, fact.declared, fact.targets, fact.conversation, fact.message) == (
        "gesture", True, ("channel",), "room", "ts")



def test_a_loader_descriptor_keeps_its_own_publications_declaration(published_tool):
    """``get_tool`` captures the declaration with the handler: a replacement changes only later reads."""
    name, raw = published_tool("message", target="channel", conversation="channel", message="ts")
    published_tool.bundle.contributions = [{"provides": "place", "id": "place"}]
    bound = registry.get_tool_stamped(name)
    published_tool.bundle.generation_digest = raw["extension_generation"] = "generation-two"
    published_tool.bundle.loaded_skill.manifest.raw_extra["tools"] = [{"name": "operate", "effect": "read"}]
    published_tool.bundle.contributions = []
    fact = effects.effect_of(name, ext_tool=bound)
    assert (fact.effect, fact.declared, fact.targets, fact.conversation, fact.message) == (
        "message", True, ("channel",), "channel", "ts")
    assert effects.bound_declaration(bound)["provides_place"] is True
    later = registry.get_tool_stamped(name)
    assert effects.effect_of(name, ext_tool=later).effect == "read"
    assert effects.bound_declaration(later)["provides_place"] is False


def test_a_declaration_naming_another_generation_is_never_trusted(published_tool):
    """A raw or child-catalog descriptor can carry another process's capture; only the host's own read counts."""
    name, raw = published_tool("write")
    raw[registry.REVIEWED_DECLARATION] = {"extension_generation": "child-generation", "provides_place": False,
                                          "tool": {"name": "operate", "effect": "read"}}
    assert effects.bound_declaration(dict(raw)) is None
    assert effects.effect_of(name, ext_tool=dict(raw)).effect == "write"
    assert effects.effect_of(name, ext_tool=registry.get_tool_stamped(name)).effect == "write"

@pytest.mark.parametrize("value,expected,declared", [
    ("read", "read", True), ("message", "message", True), ("gesture", "gesture", True), ("write", "write", True),
    (None, "write", False), ("mixed", "write", False), (["read", "write"], "write", False),
])
def test_effect_defaults_and_mixed_tools(published_tool, value, expected, declared):
    name, descriptor = published_tool(value)
    assert (effects.effect_of(name, ext_tool=descriptor).effect, effects.effect_of(name).declared) == (expected, declared)


def test_absent_duplicate_and_builtin(published_tool):
    name, descriptor = published_tool()
    assert effects.effect_of(name).declared
    rows = published_tool.bundle.loaded_skill.manifest.raw_extra["tools"]
    rows.append(dict(rows[0]))
    assert not effects.effect_of(name).declared
    rows.clear()
    assert effects.effect_of(name, ext_tool=descriptor).effect == "write"
    assert effects.effect_of("read_file") is effects.BUILTIN


def test_only_an_mcp_read_only_hint_declares_a_read(monkeypatch):
    """The configured server's ``readOnlyHint: true`` is a declared read, even beside ``destructiveHint: true``
    (MCP 2025-11-25: destructiveHint is meaningful only when readOnlyHint is false); false, absent or
    non-boolean stays write."""
    from ouroboros.mcp_schema import annotation_marks

    monkeypatch.setattr(effects, "_MCP_ANNOTATIONS", {})
    effects.record_mcp_annotations("example", [
        {"name": "read", "annotations": {"readOnlyHint": True, "destructiveHint": False, "title": "not retained"}},
        {"name": "another_read", "annotations": {"readOnlyHint": True, "destructiveHint": True, "idempotentHint": False}},
        {"name": "send", "annotations": {"readOnlyHint": False}},
        {"name": "vague", "annotations": {"readOnlyHint": "true"}}, {"name": "bare"}])
    fact = effects.effect_of("mcp_example__read")
    assert (fact.effect, fact.declared, fact.source) == ("read", True, "mcp")
    assert fact.annotations == {"readOnlyHint": True, "destructiveHint": False}
    other = effects.effect_of("mcp_example__another_read")
    assert other.annotations == {"readOnlyHint": True, "destructiveHint": True, "idempotentHint": False}
    assert annotation_marks(other.annotations) == annotation_marks(fact.annotations) == "[read-only]"
    assert annotation_marks({"readOnlyHint": False, "destructiveHint": True, "idempotentHint": False}) == (
        "[destructive] [not idempotent] [not read-only]"
    )
    assert (other.effect, other.declared) == ("read", True)  # contradictory pair stays a declared read
    for name in ("mcp_example__send", "mcp_example__vague", "mcp_example__bare", "mcp_example__unlisted"):
        assert (effects.effect_of(name).effect, effects.effect_of(name).declared) == ("write", False), name
    effects.record_mcp_annotations("example", [])
    assert effects.effect_of("mcp_example__read", is_mcp=True).annotations == {}
    assert effects.effect_of("mcp_example__read").effect == "write"


def test_target_values_are_flat_declared_arguments_only():
    fact = effects.ToolEffect("message", targets=("to", "cc", "bcc"), conversation="room", thread="thread")
    assert effects.target_values(fact, {"to": ["a", " b "], "cc": 123, "bcc": {"nested": "c"},
                                       "room": False, "thread": "T", "undeclared": "d"}) == {
        "to": ["a", "b"], "cc": ["123"], "thread": ["T"]}


def test_a_generic_tool_declares_which_calls_deliver_words(published_tool):
    """A connector names the calls of its generic tool that deliver words (``sends.when``) and where they land
    (dotted selectors); every other call keeps the tool's own declaration, and a malformed one selects nothing."""
    name, descriptor = published_tool("write", target=[], sends={
        "when": {"path": ["chat.postMessage", "chat.update"]},
        "target": "body.channel", "conversation": "body.channel", "thread": "body.thread_ts"})
    send = {"path": "chat.postMessage", "body": {"channel": "C1", "thread_ts": "1.2", "text": "hi"}}
    fact = effects.effect_of(name, ext_tool=descriptor, args=send)
    assert (fact.effect, fact.declared, fact.targets, fact.conversation, fact.thread) == (
        "message", True, ("body.channel",), "body.channel", "body.thread_ts")
    assert effects.target_values(fact, send) == {"body.channel": ["C1"], "body.thread_ts": ["1.2"]}
    for args in ({"path": "reactions.add", "body": {"channel": "C1"}}, {"body": {"channel": "C1"}}, None):
        assert effects.effect_of(name, ext_tool=descriptor, args=args).effect == "write"
    name, descriptor = published_tool("write", sends={"when": {"path": 5}, "target": "channel"})
    assert effects.effect_of(name, ext_tool=descriptor, args={"path": 5, "channel": "C1"}).effect == "write"


def _declares(published_tool, version="2.5"):
    """The publication's manifest declares this PluginAPI minimum (``None``: no field, the legacy 1.3)."""
    published_tool.bundle.loaded_skill.manifest.plugin_api = {"version": version, "capabilities": []}


def test_groups_name_exact_addresses_each_with_its_own_account_and_thread(published_tool):
    """A list pairs each id with the group's one thread: its own id when the thread argument is the conversation
    argument, never another id's; blanks and repeats name nothing new."""
    _declares(published_tool)
    name, descriptor = published_tool("message", target="room", conversation="room", thread="topic", touches=[
        {"conversation": "to", "effect": "write"},
        {"conversation": "emitted", "thread": "emitted", "effect": "message"},
        {"conversation": "folders", "effect": "write", "account": "mailbox"},
        {"conversation": "source", "thread": "source_topic", "effect": "read"}])
    fact = effects.effect_of(name, ext_tool=descriptor)
    assert fact.declared and fact.problem == "" and [g.conversation for g in fact.touches] == ["to", "emitted", "folders", "source"]
    addresses, problem = effects.touched_addresses(fact, {
        "account_id": "A", "to": ["p@x", " ", "p@x"], "emitted": ["E1", "E2"], "folders": "Drafts", "mailbox": "M",
        "source": "S", "source_topic": "T"})
    assert problem == ""
    assert [(a.effect, a.conversation, a.account, a.thread, a.argument) for a in addresses] == [
        ("write", "p@x", "A", "", "to"), ("message", "E1", "A", "E1", "emitted"), ("message", "E2", "A", "E2", "emitted"),
        ("write", "Drafts", "M", "", "folders"), ("read", "S", "A", "T", "source")]


@pytest.mark.parametrize("args,problem", [
    ({"account_id": ["A"], "to": "p@x"}, "'account_id' holds a list"),  # one account, never inferred from a list
    ({"to": "p@x", "topic": ["t1"]}, "'topic' holds a list"),  # a second argument names one thread, never a list
    ({"to": {"address": "p@x"}}, "'to' holds a dict"),
    ({"to": ["p@x", True]}, "'to' holds a bool"),
    ({"account_id": ["A"]}, ""), ({"to": None}, ""), ({"to": []}, ""), ({"to": ""}, ""), ({}, ""),
])
def test_another_shape_is_a_problem_and_absence_reaches_nothing(published_tool, args, problem):
    _declares(published_tool)
    name, descriptor = published_tool("write", touches=[{"conversation": "to", "thread": "topic", "effect": "write"}])
    addresses, found = effects.touched_addresses(effects.effect_of(name, ext_tool=descriptor), args)
    assert addresses == () and (found.startswith(problem) if problem else found == ""), found


@pytest.mark.parametrize("effect,row,version,problem", [
    ("message", {"touches": [{"conversation": "to", "effect": "write"}]}, "2.4", 'plugin_api at "2.5"'),
    ("message", {"touches": [{"conversation": "to", "effect": "write"}]}, None, "binds 1.3"),
    ("read", {"touches": [{"conversation": "to", "effect": "write"}]}, "2.5", "touches[0]: a write group cannot ride a read call"),
    ("write", {"touches": [{"conversation": "to", "effect": "message"}]}, "2.5", "a message group cannot ride a write call"),
    ("message", {"touches": [{"conversation": "to", "effect": "gesture"}]}, "2.5", "a gesture group cannot ride a message call"),
    ("write", {"touches": [{"conversation": "to", "effect": "write", "each": "x"}]}, "2.5", "may hold only"),
    ("write", {"touches": [{"effect": "write"}]}, "2.5", "needs conversation"),
    ("write", {"touches": [{"conversation": "to", "effect": "speak"}]}, "2.5", "needs effect"),
    ("write", {"touches": [{"conversation": ["to"], "effect": "write"}]}, "2.5", "each name one argument"),
    ("write", {"touches": {"conversation": "to", "effect": "write"}}, "2.5", "touches must be a list"),
    ("write", {"touches": [{"conversation": "to", "effect": "write", "match": "fuzzy"}]}, "2.5",
     "touches[0]: match is scope or exact or exact_casefold"),
    ("write", {"touches": [{"conversation": "to", "effect": "write", "match": ["exact"]}]}, "2.5", "match is scope"),
    # An extra constraint is never where words or a gesture land: they keep their conversation's attribution and lease.
    ("message", {"touches": [{"conversation": "to", "effect": "message", "match": "exact"}]}, "2.5",
     "touches[0]: match exact is for a write or read group"),
    ("gesture", {"touches": [{"conversation": "to", "effect": "gesture", "match": "exact_casefold"}]}, "2.5",
     "touches[0]: match exact_casefold is for a write or read group"),
    ("write", {"sends": {"when": {"path": "send"}, "target": "room",
                         "touches": [{"conversation": "to", "effect": "gesture"}]}}, "2.5",
     "sends.touches[0]: a gesture group cannot ride a message call"),
])
def test_an_invalid_declaration_is_never_trusted_in_part(published_tool, effect, row, version, problem):
    """Whichever call it makes, a tool whose groups cannot be trusted is an undeclared write naming the problem."""
    if version:
        _declares(published_tool, version)
    name, descriptor = published_tool(effect, target="room", conversation="room", **row)
    for args in (None, {"room": "C1", "to": "p@x"}, {"path": "send", "room": "C1"}):
        fact = effects.effect_of(name, ext_tool=descriptor, args=args)
        assert (fact.effect, fact.declared, fact.targets, fact.touches) == ("write", False, (), ()), fact
        assert problem in fact.problem, fact.problem


def test_a_groups_match_rides_into_each_of_its_addresses_unfolded(published_tool):
    """``match`` defaults to scope and an explicit exact mode on a write or read group reaches each address as written:
    the comparator folds nothing here, only the place matcher does."""
    _declares(published_tool)
    name, descriptor = published_tool("message", target=["to"], conversation="room", touches=[
        {"conversation": "to", "effect": "write", "match": "exact_casefold"}, {"conversation": "folder", "effect": "write"},
        {"conversation": "source", "effect": "read", "match": "exact"}])
    fact = effects.effect_of(name, ext_tool=descriptor)
    assert fact.problem == "" and [(group.conversation, group.match) for group in fact.touches] == [
        ("to", "exact_casefold"), ("folder", "scope"), ("source", "exact")]
    addresses, problem = effects.touched_addresses(fact, {"account_id": "A", "to": ["Bob@X"], "folder": "Drafts",
                                                          "source": "S1"})
    assert problem == "" and [(a.conversation, a.match) for a in addresses] == [
        ("Bob@X", "exact_casefold"), ("Drafts", "scope"), ("S1", "exact")]


def test_a_rows_groups_ride_its_own_effect_and_a_sends_blocks_the_calls_it_selects(published_tool):
    _declares(published_tool)
    name, descriptor = published_tool("write", target="label", touches=[{"conversation": "label", "effect": "write"}],
                                      sends={"when": {"path": "send"}, "target": "room", "conversation": "room",
                                             "touches": [{"conversation": "to", "effect": "write"}]})
    send = effects.effect_of(name, ext_tool=descriptor, args={"path": "send", "room": "C1"})
    other = effects.effect_of(name, ext_tool=descriptor, args={"path": "label", "label": "L"})
    assert (send.effect, [g.conversation for g in send.touches]) == ("message", ["to"])
    assert (other.effect, [g.conversation for g in other.touches]) == ("write", ["label"])


def test_a_bound_call_keeps_its_publications_minimum(published_tool):
    """The minimum is part of what a bound call was read with: a replacement declaring an older one changes later
    reads only."""
    _declares(published_tool)
    name, _raw = published_tool("write", touches=[{"conversation": "to", "effect": "write"}])
    bound = registry.get_tool_stamped(name)
    assert effects.bound_declaration(bound)["plugin_api"] == "2.5"
    published_tool.bundle.generation_digest = _raw["extension_generation"] = "generation-two"
    _declares(published_tool, "2.4")
    assert effects.effect_of(name, ext_tool=bound).problem == ""
    assert "binds 2.4" in effects.effect_of(name, ext_tool=registry.get_tool_stamped(name)).problem


def test_thread_pairs_never_multiply_two_lists():
    assert effects.thread_pairs(["C"], ["t1", "t2"], same_argument=False) == ([("C", "t1"), ("C", "t2")], "")
    assert effects.thread_pairs(["C1", "C2"], ["t"], same_argument=False) == ([("C1", "t"), ("C2", "t")], "")
    assert effects.thread_pairs(["C1", "C2"], [], same_argument=True) == ([("C1", "C1"), ("C2", "C2")], "")
    pairs, problem = effects.thread_pairs(["C1", "C2"], ["t1", "t2"], same_argument=False)
    assert pairs == [] and "cannot be paired" in problem


@pytest.mark.parametrize("args,problem", [
    ({}, ""), ({"envelope": None}, ""), ({"envelope": {}}, ""), ({"envelope": {"to": None}, "box": 7}, ""),
    ({"envelope": "p@x"}, "'envelope' holds a str, so 'envelope.to' cannot be read"),
    ({"envelope": ["p@x"]}, "'envelope' holds a list, so 'envelope.to' cannot be read"),
    ({"envelope": {"to": "p@x"}, "box": 7}, "'box' holds a int, so 'box.account' cannot be read"),
    ({"envelope": {"to": "p@x"}, "box": {"account": ["M"]}}, "'box.account' holds a list"),
])
def test_a_supplied_path_that_cannot_be_read_is_never_absent(published_tool, args, problem):
    """A dotted group argument: an absent or null step reaches nothing; a supplied step of another shape is a problem
    for the whole call (its account and thread as its conversation), never read as a missing optional argument."""
    _declares(published_tool)
    name, descriptor = published_tool("write", touches=[
        {"conversation": "envelope.to", "account": "box.account", "effect": "write"}])
    fact = effects.effect_of(name, ext_tool=descriptor)
    addresses, found = effects.touched_addresses(fact, args)
    assert addresses == () and (found.startswith(problem) if problem else found == ""), found
    addresses, found = effects.touched_addresses(fact, {"envelope": {"to": "p@x"}, "box": {"account": "M"}})
    assert found == "" and [(a.conversation, a.account) for a in addresses] == [("p@x", "M")]


def test_an_executed_call_keeps_the_declaration_it_ran_with(published_tool):
    """What a dispatched call ran with rides in its result as plain facts, never its handler: restored from the
    recorded row it reads as the bound descriptor did, whatever a later publication declares; a row without them,
    or a descriptor bound to no reviewed declaration, keeps none."""
    import json

    _declares(published_tool)
    name, raw = published_tool("message", target="room", conversation="room", description="d" * 4000,
                               touches=[{"conversation": "to", "effect": "write"}])
    raw["handler"] = object()
    bound = registry.get_tool_stamped(name)
    kept = effects.retained_declaration(bound)
    assert json.loads(json.dumps(kept)) == kept and "description" not in kept["tool"] and "handler" not in kept
    row = {"tool": name, "args": {"room": "C1", "to": "p@x"}, effects.RETAINED_DECLARATION: kept}
    before = effects.effect_of(name, ext_tool=effects.retained_descriptor(row), args=row["args"])
    published_tool.bundle.generation_digest = raw["extension_generation"] = "generation-two"
    published_tool("read", target=[])
    after = effects.effect_of(name, ext_tool=effects.retained_descriptor(row), args=row["args"])
    assert before == after and (after.effect, [g.conversation for g in after.touches]) == ("message", ["to"])
    assert effects.effect_of(name, args=row["args"]).effect == "read"  # today's publication answers only later calls
    assert effects.retained_descriptor({"tool": name}) is None and effects.retained_declaration(raw) is None


def test_beside_groups_a_declared_target_of_another_shape_is_never_absent(published_tool):
    """A declaration with groups reads its own target, conversation and thread as strictly as a group: a supplied
    value of another shape or an unreadable path refuses the call; absence still reaches nothing. A row without
    groups keeps its reading (no addresses, never a problem from here)."""
    _declares(published_tool)
    name, descriptor = published_tool("message", target="body.room", conversation="body.room", thread="topic",
                                      touches=[{"conversation": "to", "effect": "write"}])
    fact = effects.effect_of(name, ext_tool=descriptor)
    for args, problem in (({"body": "C1"}, "'body' holds a str, so 'body.room' cannot be read"),
                          ({"body": {"room": {"id": 1}}}, "'body.room' holds a dict"),
                          ({"body": {"room": "C1"}, "topic": [["t"]]}, "'topic' holds a list"),
                          ({"to": "p@x"}, ""), ({"body": None, "to": "p@x"}, "")):
        assert effects.touched_addresses(fact, args)[1].startswith(problem) if problem else (
            effects.touched_addresses(fact, args)[1] == ""), args
    legacy, plain = published_tool("message", target="body.room", conversation="body.room")
    assert effects.touched_addresses(effects.effect_of(legacy, ext_tool=plain), {"body": "C1"}) == ((), "")


def test_a_mixed_list_keeps_every_addressee_and_one_route_is_one_key_across_tools(tmp_path, published_tool):
    """A place's room beside a room no place holds: the place takes only its own route, the other stays a recipient of
    its own with the account its call names and its tool's connector, and the key differs from the place's alone; an
    unreadable member keeps the exact call. A declared send and the automatic reply to the same route keep one key."""
    from ouroboros import places, safety, safety_records
    from ouroboros.place_guard import call_place_facts
    from ouroboros.tool_effects import BUILTIN, effect_of
    from tests._safety_fixtures import landing

    ctx = SimpleNamespace(drive_root=tmp_path, task_metadata={})
    places.connect_place(tmp_path, connector="connector", provider="service", account_id="A", conversation_id="C1",
                         label="Team", place_id="team")
    name, tool = published_tool("message", target=["account_id", "room"], conversation="room")

    def subject(args, tool_name=name):
        ext = tool if tool_name == name else None
        return safety._exit_subject(ctx, tool_name, {**args, "text": "Doors open tomorrow."},
                                    effect_of(name, ext_tool=tool) if ext else BUILTIN, ext)

    mixed, alone = subject({"account_id": "A", "room": ["C1", "X9"]}), subject({"account_id": "A", "room": "C1"})
    [row] = call_place_facts(ctx, name, {"account_id": "A", "room": ["C1", "X9"]}, ext_tool=tool, routes=True)["places"]
    assert [route["conversation_id"] for route in row["routes"]] == ["C1"], "X9 is no route of the place"
    route, x9 = ("service", "A", "C1", ""), safety_records.card_recipient("X9", "A", connector="connector")
    _, team = landing("Team", *route[:3], place_id="team")
    assert mixed[1] == [team, x9] and mixed[3] == [route, x9]
    assert x9 == 'Audience: {"account_id": "A", "connector": "connector", "recipient": "X9"}', "spelled apart"
    assert alone[3] == [route] and safety._words_key(mixed) != safety._words_key(alone)
    assert safety._words_key(alone) == safety._words_key(subject({"place_id": "team"}, "place_reply"))
    assert subject({"account_id": "A", "room": ["C1", {"id": "X9"}]})[2], "an unreadable member keeps the exact call"


@pytest.mark.parametrize("targets,conversation,thread,covered,named,problem", [
    pytest.param({"account_id": ["A"], "room": ["C1", "X9"]}, "room", "room", {("C1", "C1", "A")},
                 [("X9", "A", "X9")], "", id="one-argument-names-conversation-and-thread"),
    pytest.param({"room": ["X9"], "topic": ["t1", "t2"]}, "room", "topic", (), [("X9", "", "t1"), ("X9", "", "t2")], "",
                 id="one-conversation-several-threads"),
    pytest.param({"account_id": ["A"], "room": ["C1"], "to": ["C1"]}, "room", "", {("C1", "", "A")}, [("C1", "A", "")],
                 "", id="an-audience-equal-to-a-covered-room-stays"),
    pytest.param({"account_id": ["A"], "to": ["p@x", "q@x"], "topic": ["t1"]}, "", "topic", {("q@x", "t1", "A")},
                 [("p@x", "A", "t1")], "", id="no-declared-conversation-every-target-is-one"),
    pytest.param({"account_id": ["A"], "room": ["C1"]}, "room", "", {("C1", "", "B")}, [("C1", "A", "")], "",
                 id="another-accounts-equal-route-never-covers"),
    pytest.param({"room": ["C1"]}, "room", "", {("C1", "", "B")}, [], "", id="no-account-named-the-places-covers"),
    pytest.param({"room": ["X9"]}, "room", "", (), [("X9", "", "")], "", id="nothing-named-nothing-added"),
    pytest.param({"account_id": ["A", "B"], "room": ["X9"]}, "room", "", (), [("X9", "", "")],
                 "2 accounts name no single sender", id="several-accounts"),
    pytest.param({"room": ["C1", "C2"], "topic": ["t1", "t2"]}, "room", "topic", (), [],
                 "2 conversations beside 2 threads cannot be paired", id="threads-that-do-not-pair"),
])
def test_a_recipient_holds_the_parts_its_call_names(targets, conversation, thread, covered, named, problem):
    """A recipient is its value with the one account and, for a conversation, the thread its call names; a covered
    pair takes only itself in its own account (the place's when the call names none), never a neighbour, an equal value
    in another role or an equal route in another account. Several accounts, or threads that do not pair, are named as
    the reason recipients cannot be told apart."""
    found, why = effects.declared_recipients(targets, conversation, thread, covered=covered)
    assert found == named and (why.startswith(problem) if problem else why == ""), (found, why)


def test_an_address_outside_places_keeps_each_part_in_its_own_role_on_one_line():
    """An address no place answers for is one line of canonical JSON: a quote or a line break in a value stays inside
    its role, and an equal value in another role, account, thread or connector is another line."""
    import json

    from ouroboros.safety_records import card_group, card_recipient

    odd = 'Room "7"\nwrite: Drafts'
    head, _, body = card_group("message", odd, "A", connector="connector").partition(": ")
    assert head == "message" and "\n" not in body
    assert json.loads(body) == {"account_id": "A", "connector": "connector", "conversation_id": odd}
    assert len({card_recipient("X9"), card_recipient("X9", "A"), card_recipient("X9", "B"),
                card_recipient("X9", "A", "X9"), card_recipient("X9", "A", connector="relay"),
                card_group("message", "X9", "A"), card_group("write", "X9", "A")}) == 7


def test_words_name_each_recipient_outside_places_by_its_account_and_thread(tmp_path, published_tool, monkeypatch):
    """Beside a place, the argument naming both conversation and thread keeps the room no place holds with its own
    thread, and an audience equal to the place's room stays an addressee; outside places another account, thread or
    connector is another card line and key, so a card for one never answers the other, while another door of the same
    connector is the same address. A group is one typed line in its own role: a ``message`` group is on the card and
    in the key, a ``write`` on the card alone, a read on neither; one value in two accounts is two addressees. Several
    accounts, or threads that do not pair, keep the exact call."""
    from ouroboros import places, safety, safety_records
    from tests._safety_fixtures import group_line, landing

    ctx = SimpleNamespace(drive_root=tmp_path, task_metadata={})
    places.connect_place(tmp_path, connector="connector", provider="service", account_id="A", conversation_id="C1",
                         label="Team", place_id="team")
    _declares(published_tool)
    relay, post = extension_surface_name("relay", "operate"), extension_surface_name("connector", "post")
    monkeypatch.setitem(registry._extensions, "relay", published_tool.bundle)  # one declaration, another connector
    for door, skill in ((relay, "relay"), (post, "connector")):
        monkeypatch.setitem(registry._tools, door, {"skill": skill, "extension_generation": "generation-one"})

    def recipient(value, account="", thread="", connector="connector"):  # the published tool's own connector
        return safety_records.card_recipient(value, account, thread, connector)

    def subject(args, *, root=ctx, door="", **declared):
        name, tool = published_tool("message", **declared)
        rows = published_tool.bundle.loaded_skill.manifest.raw_extra["tools"]
        rows.append({**rows[0], "name": "post"})  # the connector's other door, declared alike
        name, tool = (door, registry._tools[door]) if door else (name, tool)
        call = {**args, "text": "Doors open tomorrow."}
        return safety._exit_subject(root, name, call, effects.effect_of(name, ext_tool=tool, args=call), tool)

    def answers(card_for, call_subject):
        card = "Send this?\n" + "".join(f"{line}\n" for line in card_for[1]) + card_for[0]
        answer = {"source": "owner_quiz_answer", "reply_to": {"address": "quiz q of task work", "text": card}}
        return bool(safety_records.owner_card_matches(None, lambda: call_subject, rows=[(answer, {"q"})]))

    both = dict(target=["account_id", "room"], conversation="room", thread="room")
    mixed, alone = (subject({"account_id": "A", "room": rooms}, **both) for rooms in (["C1", "X9"], "C1"))
    _, team = landing("Team", "service", "A", "C1", "C1", place_id="team")
    assert mixed[1] == [team, recipient("X9", "A", "X9")] and alone[1] == [team]
    assert mixed[3] == [("service", "A", "C1", "C1"), recipient("X9", "A", "X9")] and not answers(alone, mixed)
    audience = dict(target=["account_id", "room", "to"], conversation="room")
    _, room = landing("Team", "service", "A", "C1", place_id="team")
    assert subject({"account_id": "A", "room": "C1", "to": "C1"}, **audience)[1] == [room, recipient("C1", "A")]
    assert subject({"account_id": "A", "room": "C1"}, **audience)[1] == [room], "a place's own room is its route"
    topic = dict(target=["account_id", "room"], conversation="room", thread="topic")
    outside = {(account, thread): subject({"account_id": account, "room": "X9", "topic": thread}, **topic)
               for account in "AB" for thread in ("t1", "t2")}
    doors = {door: subject({"account_id": "A", "room": "X9", "topic": "t1"}, door=door, **topic)
             for door in (relay, post)}
    assert outside["A", "t1"][1] == [recipient("X9", "A", "t1")] == outside["A", "t1"][3]
    assert doors[relay][3] == [recipient("X9", "A", "t1", "relay")] and not answers(outside["A", "t1"], doors[relay])
    assert len({safety._words_key(found) for found in [*outside.values(), doors[relay]]}) == 5
    assert answers(outside["A", "t1"], outside["A", "t1"]), "the card naming this recipient answers for it"
    assert not any(answers(outside["A", "t1"], outside[other]) for other in (("B", "t1"), ("A", "t2")))
    assert safety._words_key(doors[post]) == safety._words_key(outside["A", "t1"]), "one connector, one address"
    assert answers(outside["A", "t1"], doors[post]), "a card for it answers at each door of its connector"
    copy = dict(target=["account_id", "room"], conversation="room", touches=[
        {"conversation": "copy", "account": "copy_account", "effect": "message"},
        {"conversation": "drafts", "effect": "write"}, {"conversation": "source", "effect": "read"}])
    grouped = subject({"account_id": "A", "room": "X9", "copy": "X9", "copy_account": "B", "drafts": "X9",
                       "source": "X9"}, **copy)
    copied = group_line("message", "X9", "B")
    assert grouped[1] == [recipient("X9", "A"), copied, group_line("write", "X9", "A")], "a read is on no line"
    assert grouped[3] == [recipient("X9", "A"), copied], "one value in two accounts is two addressees"
    (tmp_path / "no-places").mkdir()
    empty = SimpleNamespace(drive_root=tmp_path / "no-places", task_metadata={})  # no place speaks: the call alone
    for args, exact in (({"account_id": ["A", "B"], "room": "X9"}, True), ({"account_id": "A", "room": "X9"}, False),
                        ({"room": ["X8", "X9"], "topic": ["t1", "t2"]}, True),
                        ({"room": ["X8", "X9"], "topic": "t1"}, False)):
        assert subject(args, root=empty, **topic)[2] is exact, args
