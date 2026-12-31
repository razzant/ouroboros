"""A filled optional argument that asks for nothing is not a refusal.

Models may fill every key of a tool schema. These tests pin, through the REAL registry,
that such a value takes the omitted path with one disclosure line, and that a
genuine argument mistake is refused once, typed, naming the value it received.
A refused argument NAME is explained, without its value, in the names this caller
is shown, and the corrected call stays the model's to make.
"""
import json
import queue

import pytest

from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.loop_tool_execution import StatefulToolExecutor, handle_tool_calls
from ouroboros.owner_wait import direct_owner_wait
from ouroboros.task_results import load_task_result
from ouroboros.tools import tool_resolution
from ouroboros.tools.arg_feedback import arg_name_relation, argument_refusal, ignored_argument_note
from ouroboros.tools.registry import ToolContext, ToolEntry, ToolRegistry


def _registry(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path, task_id="root-task",
                      is_direct_chat=True, current_chat_id=1, event_queue=queue.Queue())
    ctx.owner_wait_callback = direct_owner_wait
    registry = ToolRegistry(repo_dir=repo, drive_root=tmp_path)
    registry.set_context(ctx)
    return registry, ctx


def test_helpers_name_the_field_the_value_and_the_repair(tmp_path):
    assert ignored_argument_note("timezone", "UTC", "run_at carries its own offset") == (
        "timezone='UTC' ignored: run_at carries its own offset")
    _registry_unused, ctx = _registry(tmp_path)
    text = argument_refusal(ctx, "DEMO_INVALID", ["a=1 must be 2.", "b is missing"],
                            effect="Nothing was recorded.")
    assert text == "⚠️ DEMO_INVALID: a=1 must be 2; b is missing. Nothing was recorded."


@pytest.mark.parametrize("reflex", [0, 1])
def test_escalate_ignores_a_wait_bound_on_a_quiz_that_does_not_wait(tmp_path, reflex):
    """The live loop: `max_wait_minutes` 0 or 1 beside `wait_for_answer=false` and a real
    assumption was refused eight times in one day. The quiz is sent; the receipt says
    the bound was ignored; the ignored bound is never persisted with the quiz."""
    registry, ctx = _registry(tmp_path)
    result = registry.execute_result("escalate", {
        "question": "Which theme?", "options": ["Light", "Dark"], "stake": "",
        "assumption": "Light meanwhile", "wait_for_answer": False, "max_wait_minutes": reflex,
    })
    assert result.status == "ok" and result.text.startswith("OK: quiz ")
    assert "max_wait_minutes ignored: it applies only to wait_for_answer=true" in result.text
    quiz_id = ctx.event_queue.get_nowait()["quiz_id"]
    block = load_task_result(tmp_path, "root-task")["owner_quiz"][quiz_id]
    assert "max_wait_minutes" not in block


def test_escalate_refuses_a_bound_that_cannot_hold_and_names_the_repair(tmp_path, monkeypatch):
    """A REQUIRED wait keeps the refusal: `0` and a bound past the task's own ceiling both
    ask for something the wait cannot serve, so each is one typed refusal that names the
    repair. The tolerant path is the OPTIONAL question above, not a silent reinterpretation."""
    monkeypatch.setenv("OUROBOROS_TASK_ABS_CEILING_SEC", "21600")  # 360 minutes
    registry, ctx = _registry(tmp_path)
    for asks_for_nothing in (0, 100000):
        refused = registry.execute_result("escalate", {
            "question": "Continue?", "options": ["Yes", "No"],
            "wait_for_answer": True, "max_wait_minutes": asks_for_nothing})
        assert refused.status == "error" and refused.code == "TOOL_ARG_ERROR"
        assert refused.text.startswith("⚠️ QUIZ_WAIT_BOUND_INVALID")
        assert "omit it for an unbounded wait" in refused.text  # the repair, not just the rule
        assert refused.text.endswith("The quiz was not sent.")
    assert not getattr(ctx, "_owner_wait_max_minutes", None) and ctx.event_queue.empty()


@pytest.mark.parametrize("ceiling,budget,limit", [
    ("21600", None, 360), ("21600", 0, 360), ("21600", 50000, 360), ("21600", 1800, 30), (None, 1800, 30)])
def test_escalate_caps_a_required_wait_by_the_task_execution_limit(tmp_path, monkeypatch, ceiling, budget, limit):
    """#939: an owner wait counts as execution, so an explicit task budget narrower than the
    global ceiling ends the task first. Absent or zero adds no bound: the ceiling decides."""
    if ceiling is None:
        monkeypatch.delenv("OUROBOROS_TASK_ABS_CEILING_SEC", raising=False)
    else:
        monkeypatch.setenv("OUROBOROS_TASK_ABS_CEILING_SEC", ceiling)
    registry, ctx = _registry(tmp_path)
    ctx.task_metadata = {} if budget is None else {"execution_timeout_sec": budget}
    ask = {"question": "Continue?", "options": ["Yes", "No"], "wait_for_answer": True}
    refused = registry.execute_result("escalate", {**ask, "max_wait_minutes": limit + 1})
    assert refused.code == "TOOL_ARG_ERROR" and f"at most {limit} (the task's execution time limit)" in refused.text
    assert ctx.event_queue.empty()
    accepted = registry.execute_result("escalate", {**ask, "max_wait_minutes": limit})
    assert accepted.status == "ok" and f"waits up to {limit} minutes" in accepted.text


@pytest.mark.parametrize("budget", [0.5, 30, 59.999])
def test_escalate_subminute_budget_refuses_a_whole_minute_but_keeps_unbounded_wait(tmp_path, monkeypatch, budget):
    monkeypatch.setenv("OUROBOROS_TASK_ABS_CEILING_SEC", "unlimited")
    registry, ctx = _registry(tmp_path)
    ctx.task_metadata = {"execution_timeout_sec": budget}
    ask = {"question": "Continue?", "options": ["Yes", "No"], "wait_for_answer": True}
    refused = registry.execute_result("escalate", {**ask, "max_wait_minutes": 1})
    assert refused.code == "TOOL_ARG_ERROR" and "shorter than one minute" in refused.text
    assert ctx.event_queue.empty()
    assert registry.execute_result("escalate", ask).status == "ok"


def test_escalate_genuine_argument_mistake_is_one_typed_refusal(tmp_path):
    registry, ctx = _registry(tmp_path)
    result = registry.execute_result("escalate", {
        "question": "Continue?", "options": ["Yes", "No"], "wait_for_answer": True, "max_wait_minutes": -3})
    assert result.status == "error" and result.code == "TOOL_ARG_ERROR"
    assert result.text.startswith("⚠️ QUIZ_WAIT_BOUND_INVALID: max_wait_minutes must be ")
    assert result.text.endswith("The quiz was not sent.") and ctx.event_queue.empty()


def test_one_refusal_of_a_question_names_every_fault_of_the_call(tmp_path):
    """A refusal that names one fault costs a round for each of them: a card came back twice before it was sent."""
    registry, ctx = _registry(tmp_path)
    refused = registry.execute_result("escalate", {
        "question": "Which theme?", "options": [{"label": "L" * 130}, {"detail": "no name"}]})
    assert refused.code == "TOOL_ARG_ERROR" and refused.text.startswith("⚠️ QUIZ_OPTIONS_INVALID: option 1: ")
    for fault in ("130 characters", "option 2 has no label", "assumption is empty", "wait_for_answer=true"):
        assert fault in refused.text
    assert refused.text.endswith("The quiz was not sent.") and ctx.event_queue.empty()


@pytest.mark.parametrize("as_text", [True, False])
def test_options_sent_as_their_json_text_are_read_and_the_answer_says_so(tmp_path, as_text):
    """The list's own JSON text has one meaning, and so has a detail under the name "description"; prose is no list."""
    registry, ctx = _registry(tmp_path)
    ask = {"question": "Which theme?", "assumption": "Light meanwhile"}
    refused = registry.execute_result("escalate", {**ask, "options": "light or dark"})
    assert refused.code == "TOOL_ARG_ERROR" and "options is str, not a list" in refused.text
    rows = [{"label": "Light", "description": "Easier to read by day.", "recommended": True}, {"label": "Dark"}]
    sent = registry.execute_result("escalate", {**ask, "options": json.dumps(rows) if as_text else rows})
    assert sent.status == "ok" and ("options came as text" in sent.text) is as_text
    assert ctx.event_queue.get_nowait()["options"] == [
        {"label": "Light", "detail": "Easier to read by day.", "recommended": True}, {"label": "Dark"}]


def test_the_lead_of_escalate_names_the_fields_a_first_call_needs():
    """It stands in no request, so a call is often made from its lead alone: without the name of ``assumption`` there,
    such calls were refused for a field they had not heard of."""
    from ouroboros.tool_capabilities import STANDARD_STANDING_SEED
    from ouroboros.tools.core_artifacts import ESCALATE_TOOL_SCHEMA

    assert "escalate" not in STANDARD_STANDING_SEED
    call = ESCALATE_TOOL_SCHEMA["description"].split("\n\n")[0].partition("A call takes ")[2]
    for field in ("question", "options", "{label, detail, recommended}", "assumption", "wait_for_answer=true"):
        assert field in call, field


def test_a_refused_closing_says_in_words_what_is_missing(tmp_path):
    registry, _ctx = _registry(tmp_path)
    for call, words in (({"quiz_id": "q"}, "reason is empty"),
                        ({"quiz_id": "gone", "reason": "Settled elsewhere."}, "has no question with this quiz_id")):
        refused = registry.execute_result("escalate", {"action": "close", **call})
        assert refused.code == "TOOL_ARG_ERROR" and words in refused.text
        assert refused.text.endswith("The question remains unchanged.")


def test_a_blocked_link_stays_a_policy_denial_and_a_malformed_one_an_argument_fault(tmp_path):
    registry, _ctx = _registry(tmp_path)
    blocked = registry.execute_result("send_links", {"links": [{"label": "x", "url": "javascript:alert(1)"}]})
    assert blocked.status == "blocked" and blocked.text.startswith("⚠️ SEND_LINKS_URL_BLOCKED")
    assert blocked.text.endswith("No links were sent.")
    malformed = registry.execute_result("send_links", {"links": "nope"})
    assert malformed.status == "error" and malformed.text.startswith("⚠️ SEND_LINKS_")



def test_a_refusal_names_a_repair_call_only_where_the_caller_may_make_it(tmp_path):
    """Both directions, one helper for every refusal that names a working call: an ordinary root may name a
    core tool; a contract's disabled_tools, a subagent profile without it, a Presence ceiling without it and a
    Presence grant with host-bound arguments each make the host unable to show the named call works."""
    from ouroboros.presence_authority import (
        PresenceCapabilityCeiling, PresenceToolGrant, presence_ceiling_payload,
    )
    from ouroboros.presence_capabilities import PresenceArgumentBinding
    from ouroboros.tools.arg_feedback import repair_call_available

    def ceiling(*grants):
        return {"capability_ceiling": presence_ceiling_payload(PresenceCapabilityCeiling(
            skill_name="helper", skill_content_hash="a" * 64, profile_fingerprint="b" * 64,
            state_fingerprint="c" * 64, selection_fingerprint="d" * 64, model_slot="main", inline_max_rounds=10,
            tool_grants=grants, resource_grants=(), digest="e" * 64))}

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="root-task")
    assert repair_call_available(ctx, "get_task_result")
    ctx.task_metadata = {"disabled_tools": ["get_task_result"]}
    assert not repair_call_available(ctx, "get_task_result")
    ctx.task_metadata = {"tool_profile": "local_readonly_subagent"}
    assert repair_call_available(ctx, "get_task_result") and not repair_call_available(ctx, "continue_task")
    ctx.task_metadata = {}
    ctx.task_contract = ceiling(PresenceToolGrant("get_task_result"))
    assert repair_call_available(ctx, "get_task_result") and not repair_call_available(ctx, "wait_tasks")
    bound = PresenceArgumentBinding(("mode",), "static", static_value="warm")
    ctx.task_contract = ceiling(PresenceToolGrant("await_messages", (bound,)))
    assert not repair_call_available(ctx, "await_messages")


def _file_registry(tmp_path, monkeypatch):
    """A real registry over an external project workspace (no body candidate in between)."""
    import ouroboros.safety as safety
    from tests._workspace_git import git_repository

    monkeypatch.setattr(safety, "check_safety", lambda *args, **kwargs: (True, ""))
    system, project = git_repository(tmp_path / "system"), git_repository(tmp_path / "project")
    registry = ToolRegistry(repo_dir=system, drive_root=tmp_path / "drive")
    registry.set_context(ToolContext(repo_dir=system, system_repo_dir=system, drive_root=tmp_path / "drive",
                                     workspace_root=project, workspace_mode="external", task_id="root-task"))
    return registry, project


def test_edit_text_count_one_is_the_single_replacement_and_a_larger_count_names_the_edits_form(tmp_path, monkeypatch):
    """`count` is outside edit_text's schema. count=1 (and a null) ask for its default and run, named in the
    result; any other count is refused with the same tool's counted `edits` form, keeping root and the other
    arguments, so the ready call edits the same file; nothing is written by the refused call."""
    registry, repo = _file_registry(tmp_path, monkeypatch)
    (repo / "m.txt").write_text("a a a\n", encoding="utf-8")
    plain = registry.execute_result("edit_text", {"path": "m.txt", "old_str": "a a a", "new_str": "b a a"})
    assert plain.status == "ok" and "count=" not in plain.text
    one = registry.execute_result("edit_text", {"path": "m.txt", "old_str": "b a a", "new_str": "c a a", "count": 1})
    assert one.status == "ok" and "count=1 ignored: one replacement is edit_text's default" in one.text
    null = registry.execute_result("edit_text", {"path": "m.txt", "old_str": "c a a", "new_str": "d a a", "count": None})
    assert null.status == "ok" and "count=None ignored: empty optional value" in null.text
    assert (repo / "m.txt").read_text(encoding="utf-8") == "d a a\n"
    assert registry.execute_result("write_file", {"root": "task_drive", "path": "m.txt", "content": "x x\n"}).status == "ok"
    for count in (2, 0, "all"):
        refused = registry.execute_result("edit_text", {
            "root": "task_drive", "path": "m.txt", "old_str": "x", "new_str": "y", "count": count})
        assert refused.status == "error" and refused.code == "TOOL_ARG_ERROR", refused.text
        assert ('edit_text(path="m.txt", root="task_drive", edits=[{"old_str": <this call\'s old_str>, '
                '"new_str": <this call\'s new_str>, "count": ' + ("2" if count == 2 else "<occurrences>") + "}])"
                ) in refused.text
        assert refused.text.endswith("Nothing was written.")
    ready = registry.execute_result("edit_text", {
        "path": "m.txt", "root": "task_drive", "edits": [{"old_str": "x", "new_str": "y", "count": 2}]})
    assert ready.status == "ok", ready.text
    assert registry.execute_result("read_file", {"root": "task_drive", "path": "m.txt"}).text.endswith("y y\n")
    assert (repo / "m.txt").read_text(encoding="utf-8") == "d a a\n"


def test_read_file_end_line_reads_its_inclusive_window_and_an_unclear_end_names_the_call(tmp_path, monkeypatch):
    """`end_line` is outside read_file's schema and has one reading, the inclusive last line counted from the
    start the reader uses (start_line floored at 1), so it reads that window and says so, also for a memory
    file the default read shows whole. A conflicting max_lines, an end before the start, a value that is not a
    whole line number and `end_char` (window or file?) are refused with the ready call keeping the read's root
    and cursor; the ordinary call is unchanged and a refused read leaves no earlier read's view behind."""
    registry, repo = _file_registry(tmp_path, monkeypatch)
    (repo / "f.txt").write_text("".join(f"line {n}\n" for n in range(1, 11)), encoding="utf-8")
    plain = registry.execute_result("read_file", {"path": "f.txt", "start_line": 3, "max_lines": 3})
    assert "lines 3\u20135 of 10" in plain.text and "end_line" not in plain.text
    read = registry.execute_result("read_file", {"path": "f.txt", "start_line": 3, "end_line": 5})
    assert read.status == "ok" and "lines 3\u20135 of 10" in read.text and "line 6" not in read.text
    assert read.text.endswith("end_line=5 read as max_lines=3 from start_line=3")
    for args, lines in (({"end_line": 2, "max_lines": 2}, "1\u20132"), ({"start_line": 0, "end_line": 2}, "1\u20132"),
                        ({"start_line": -5, "end_line": 3}, "1\u20133"), ({"end_line": "4", "max_lines": 2000}, "1\u20134")):
        assert f"lines {lines} of 10" in registry.execute_result("read_file", {"path": "f.txt", **args}).text, args
    assert registry._ctx.last_read_view is not None
    for args, says in (({"start_line": 3, "end_line": 5, "max_lines": 9}, "asks for 3 lines from start_line=3"),
                       ({"start_line": 6, "end_line": 5}, "end_line=5 is before start_line=6"),
                       ({"end_line": True}, "end_line=True is not a whole line number"),
                       ({"end_line": 2.9}, "end_line=2.9 is not a whole line number"),
                       ({"end_line": "five"}, "end_line='five' is not a whole line number"),
                       ({"end_line": "--2", "max_chars": 1}, "end_line='--2' is not a whole line number"),
                       ({"end_line": "\u00b2"}, "end_line='\u00b2' is not a whole line number"),
                       ({"end_line": 2001, "max_lines": 2000}, "asks for 2001 lines from start_line=1"),
                       ({"max_lines": 1, "end_char": 40}, "end_char=40 could count"),
                       ({"start_line": 2, "start_char": 4, "end_char": 40},
                        "end_char=40 could count from the window or from the file")):
        refused = registry.execute_result("read_file", {"path": "f.txt", "root": "active_workspace", **args})
        assert refused.status == "error" and refused.code == "TOOL_ARG_ERROR", refused.text
        assert says in refused.text and 'read_file(path="f.txt", root="active_workspace"' in refused.text
        assert refused.text.endswith("Nothing was read.") and "line 1\n" not in refused.text
        assert registry._ctx.last_read_view is None
        other = "max_lines" if "end_char" in args else "max_chars"  # the call's other limit stays in the named call
        assert other not in args or f"{other}={args[other]}, start_line=" in refused.text, refused.text
    assert 'start_char=4, start_line=2, max_chars=<characters>)' in refused.text
    (repo / "g.txt").write_text("alpha\nbeta\n", encoding="utf-8")
    for window in ({"end_line": 1}, {"max_lines": 0}):  # one line, by end_line or by max_lines brought to 1
        refused = registry.execute_result("read_file", {"path": "g.txt", "end_char": 40, **window})
        assert 'read_file(path="g.txt", max_lines=1, start_line=1, max_chars=<characters>)' in refused.text, refused.text
        retry = registry.execute_result("read_file", {"path": "g.txt", "max_lines": 1, "start_line": 1, "max_chars": 40})
        assert "alpha" in retry.text and "beta" not in retry.text
    world = tmp_path / "drive" / "memory" / "WORLD.md"
    world.parent.mkdir(parents=True, exist_ok=True)
    world.write_text("".join(f"w {n}\n" for n in range(1, 2002)), encoding="utf-8")
    for default in ({}, {"max_lines": 2000}, {"start_line": 1, "max_lines": 2000}):  # asks for nothing: whole
        whole = registry.execute_result("read_file", {"root": "runtime_data", "path": "memory/WORLD.md", **default})
        assert "w 2001" in whole.text, default
    bounded = registry.execute_result("read_file", {"root": "runtime_data", "path": "memory/WORLD.md", "end_line": 2000})
    assert "w 2000\n" in bounded.text and "w 2001" not in bounded.text, bounded.text[-300:]


# --- a slipped argument NAME ------------------------------------------------

SENT_VALUE = "SENTINEL-VALUE-NOT-REPEATED"


def _inert_entry(name, handler, fields, required):
    parameters = {"type": "object", "properties": {field: {"type": "string"} for field in fields},
                  "required": list(required)}
    return ToolEntry(name, {"name": name, "description": "An inert probe.", "parameters": parameters}, handler)


def _inert_registry(tmp_path, monkeypatch, *entries):
    """The real registry plus extra tools whose handlers touch nothing."""
    import ouroboros.safety as safety

    monkeypatch.setattr(safety, "check_safety", lambda *_args, **_kwargs: (True, ""))
    registry, _ctx = _registry(tmp_path)
    for entry in entries:
        registry.register(entry)
    return registry


@pytest.mark.parametrize("word", ["anyOf", "oneOf"])
def test_redundant_literal_at_wrong_type_does_not_hide_the_branch_type(word):
    from ouroboros.tools.arg_feedback import json_type_refusal

    schema = {"type": "object", "properties": {"pick": {word: [
        {"properties": {"kind": {"const": "quantity"}, "value": {"type": "integer", "enum": [1, 2]}}},
        {"properties": {"kind": {"const": "label"}, "value": {"type": "string"}}},
    ]}}}

    def diagnose(kind, value):
        return json_type_refusal("format_note", schema, {"pick": {"kind": kind, "value": value}})

    refusal = diagnose("quantity", "1")
    assert refusal is not None and refusal.code == "TOOL_ARG_ERROR"
    assert "pick/value" in refusal.text and "integer" in refusal.text and "string" in refusal.text
    assert diagnose("quantity", 1) is None and diagnose("label", "one") is None
    assert diagnose("quantity", 3) is None  # domain's same-type restriction is still the handler's


@pytest.mark.parametrize("word", ["anyOf", "oneOf"])
@pytest.mark.parametrize("key_rule", ["required", "closed"])
@pytest.mark.parametrize("path", ["direct", "nested", "allOf", "nested_allOf"])
def test_disjoint_object_keys_do_not_hide_a_matching_branch_type(word, key_rule, path):
    from ouroboros.tools.arg_feedback import json_type_refusal

    def branch(key, schema):
        keys = {"required": [key]} if key_rule == "required" else {"additionalProperties": False}
        shape = {"properties": {key: schema}, **keys}
        shape = {"allOf": [shape]} if "allOf" in path else shape
        return {"type": "object", **wrap(shape)}

    def wrap(value):
        return {"properties": {"options": value}} if path.startswith("nested") else value

    schema = {"type": "object", "properties": {"choice": {word: [
        branch("enabled", {"type": "boolean"}), branch("label", {"type": "string", "minLength": 2}),
        {"type": "null"},
    ]}}}
    nested = path.startswith("nested")
    args = {"choice": {"options": {"enabled": "yes"}} if nested else {"enabled": "yes"}}
    refused = json_type_refusal("probe_tool", schema, args)
    assert refused is not None and refused.code == "TOOL_ARG_ERROR"
    field = "choice/options/enabled" if nested else "choice/enabled"
    assert f"{field} must be boolean, got string" in refused.text
    for choice in ({"enabled": True}, {"label": "ab"}, {"label": "a"}, {}, {"enabled": "yes", "label": "ab"}, None):
        if nested and choice is not None:
            choice = {"options": choice}
        assert json_type_refusal("probe_tool", schema, {"choice": choice}) is None


@pytest.mark.parametrize("word", ["anyOf", "oneOf"])
@pytest.mark.parametrize("key_rule", ["required", "additionalProperties"])
@pytest.mark.parametrize("array_shape", ["items", "prefixItems", "legacy_tuple", "inside_object"])
def test_array_object_keys_narrow_the_union_type_diagnostic(word, key_rule, array_shape):
    from ouroboros.tools.arg_feedback import json_type_refusal

    positional = array_shape in ("prefixItems", "legacy_tuple")
    nested = array_shape == "inside_object"

    def branch(key, value_schema):
        rule = {key_rule: [key] if key_rule == "required" else False}
        item = {"properties": {"card": {"allOf": [{"properties": {key: value_schema}, **rule}]}}}
        slots = [{"type": "string"}, item] if positional else item
        keyword = "prefixItems" if array_shape == "prefixItems" else "items"
        array = {"type": "array", keyword: slots}
        return {"type": "object", "properties": {"entries": array}} if nested else array

    def arguments(card):
        values = ["heading", {"card": card}] if positional else [{"card": card}]
        return {"choice": {"entries": values} if nested else values}

    schema = {"properties": {"choice": {word: [
        branch("enabled", {"type": "boolean"}), branch("label", {"type": "string", "minLength": 2}),
        {"type": "null"},
    ]}}}
    if array_shape == "legacy_tuple":
        schema["$schema"] = "http://json-schema.org/draft-07/schema#"
    for card in ({"enabled": True}, {"label": "ok"}, {"label": "a"}, {}):
        assert json_type_refusal("probe_tool", schema, arguments(card)) is None
    refused = json_type_refusal("probe_tool", schema, arguments({"enabled": "yes"}))
    prefix = "choice/entries" if nested else "choice"
    assert refused is not None and refused.code == "TOOL_ARG_ERROR"
    assert f"{prefix}/{int(positional)}/card/enabled must be boolean, got string" in refused.text


@pytest.mark.parametrize("word", ["anyOf", "oneOf"])
@pytest.mark.parametrize("key_rule", ["required", "additionalProperties"])
@pytest.mark.parametrize("map_shape", ["additionalProperties", "patternProperties", "array_of_maps"])
def test_map_object_keys_narrow_the_union_type_diagnostic(word, key_rule, map_shape):
    from ouroboros.tools.arg_feedback import json_type_refusal

    in_array = map_shape == "array_of_maps"

    def branch(key, value_schema):
        rule = {key_rule: [key] if key_rule == "required" else False}
        value = {"allOf": [{"properties": {key: value_schema}, **rule}]}
        mapping = {"type": "object", "properties": {"heading": {"type": "string"}}}
        if map_shape == "patternProperties":
            mapping["patternProperties"] = {"^card-": value}
        else:
            mapping["additionalProperties"] = value
        return {"type": "array", "items": mapping} if in_array else mapping

    def arguments(card):
        mapping = {"heading": "List", "card-one": card}
        return {"choice": [mapping] if in_array else mapping}

    schema = {"properties": {"choice": {word: [
        branch("count", {"type": "integer"}), branch("label", {"type": "string", "minLength": 2}),
        {"type": "null"},
    ]}}}
    refused = json_type_refusal("probe_tool", schema, arguments({"count": "one"}))
    assert refused is not None and refused.code == "TOOL_ARG_ERROR"
    path = "choice/0" if in_array else "choice"
    assert f"{path}/card-one/count must be integer, got string" in refused.text
    for card in ({"count": 1}, {"label": "ok"}, {"label": "a"}, {}):
        assert json_type_refusal("probe_tool", schema, arguments(card)) is None
    assert json_type_refusal("probe_tool", schema, {"choice": None}) is None
    if map_shape == "patternProperties":
        assert json_type_refusal("probe_tool", schema, {"choice": {"other": {"count": "one"}}}) is None


@pytest.mark.parametrize("word", ["anyOf", "oneOf"])
@pytest.mark.parametrize("in_array", [False, True])
def test_nested_union_does_not_lend_one_alternatives_key_failure_to_the_whole_branch(word, in_array):
    from ouroboros.tools.arg_feedback import json_type_refusal

    schema = {"properties": {"choice": {word: [
        {"properties": {"options": {"properties": {"enabled": {"type": "boolean"}}}}},
        {"properties": {"options": {word: [
            {"required": ["label"]}, {"properties": {"enabled": {"type": "string", "minLength": 2}}},
        ]}}},
    ]}, "count": {"type": "integer"}}}
    args = {"choice": {"options": {"enabled": "x"}}}
    valid = {"choice": {"options": {"enabled": "xx"}}}
    if in_array:
        branches = schema["properties"]["choice"][word]
        branches[:] = [{"items": branch} for branch in branches]
        args["choice"], valid["choice"] = [args["choice"]], [valid["choice"]]
    assert json_type_refusal("probe_tool", schema, args) is None  # a handler-owned minLength failure
    assert json_type_refusal("probe_tool", schema, valid) is None
    refused = json_type_refusal("probe_tool", schema, {**args, "count": "2"})
    assert refused is not None and refused.code == "TOOL_ARG_ERROR"
    assert "count must be integer, got string" in refused.text and "choice" not in refused.text


@pytest.mark.parametrize("in_map", [False, True])
def test_conditional_keys_do_not_select_an_outer_union_branch(in_map):
    from ouroboros.tools.arg_feedback import json_type_refusal

    schema = {"properties": {"choice": {"anyOf": [
        {"properties": {"amount": {"type": "integer"}}},
        {"if": {"required": ["accent"]}, "then": {
            "required": ["label"], "properties": {"accent": {"type": "boolean"}},
        }},
    ]}}}
    value = {"amount": "one", "accent": "yes"}
    if in_map:
        branches = schema["properties"]["choice"]["anyOf"]
        branches[:] = [{"additionalProperties": branch} for branch in branches]
        value = {"card": value}
    refused = json_type_refusal("probe_tool", schema, {"choice": value})
    assert refused is not None and refused.code == "TOOL_ARG_ERROR"
    path = "choice/card" if in_map else "choice"
    assert f"{path}/amount must be integer, got string" in refused.text
    assert f"{path}/accent must be boolean, got string" in refused.text


@pytest.mark.parametrize("in_array", [False, True])
def test_unreadable_closed_shape_remains_an_opaque_union_branch(in_array):
    from ouroboros.tools.arg_feedback import json_type_refusal

    schema = {"properties": {"choice": {"anyOf": [
        {"properties": {"amount": {"type": "integer"}}},
        {"properties": {"options": {"patternProperties": {"[": {}}, "additionalProperties": False}}},
    ]}}}
    choice = {"amount": "one", "options": {"label": "x"}}
    if in_array:
        branches = schema["properties"]["choice"]["anyOf"]
        branches[:] = [{"items": branch} for branch in branches]
    refused = json_type_refusal("probe_tool", schema, {"choice": [choice] if in_array else choice})
    assert refused is not None and refused.code == "TOOL_ARG_ERROR"
    path = "choice/0/options" if in_array else "choice/options"
    assert f"JSON type of {path} cannot be established" in refused.text and "must be integer" not in refused.text


def test_type_check_uses_bound_json_and_keeps_admitted_handler_values(tmp_path, monkeypatch):
    from ouroboros.tools import registry_core, registry_guards

    seen = []

    def handler(_ctx, label, max_results=1):
        seen.append((label, max_results))
        return "RECORDED"

    entry = _inert_entry("probe_tool", handler, ("label", "max_results"), ("label",))
    entry.schema["parameters"]["properties"]["max_results"] = {"type": "integer"}
    registry = _inert_registry(tmp_path, monkeypatch, entry)
    bind, admit = registry_core._presence_bound_args, registry_guards._capability_resource_guard_result

    def bound(ctx, name, args, **kw):
        result, error = bind(ctx, name, args, **kw)
        if result.get("label") == 7:
            result["label"] = " host "
        return result, error

    def admitting(ctx, name, args, *rest):
        refusal = admit(ctx, name, args, *rest)
        if refusal is None:
            args["label"] = str(args["label"] or "").strip()
        return refusal

    monkeypatch.setattr(registry_core, "_presence_bound_args", bound)
    monkeypatch.setattr(registry_guards, "_capability_resource_guard_result", admitting)
    refused = registry.execute_result(entry.name, {"label": False}, check_types=True)
    assert refused.code == "TOOL_ARG_ERROR" and "label must be string, got boolean" in refused.text and seen == []
    refused = registry.execute_result(entry.name, {"label": " ok ", "max_entries": "2"}, check_types=True)
    assert refused.code == "TOOL_ARG_ERROR" and "max_results must be integer" in refused.text and seen == []
    assert registry.execute_result(entry.name, {"label": 7, "max_entries": 2}, check_types=True).text == "RECORDED"
    assert registry.execute_result(entry.name, {"label": False}).text == "RECORDED"
    assert seen == [("host", 2), ("", 1)]


@pytest.fixture
def probe(tmp_path, monkeypatch):
    """One inert tool in the real registry, and the calls that reached it."""
    calls: list = []

    def handler(ctx, path, start_line=1, count=0, answer=None):
        calls.append((path, start_line, count))
        return "CALLED"

    entry = _inert_entry("probe_tool", handler, ("path", "start_line", "count", "answer"), ("path", "count"))
    return _inert_registry(tmp_path, monkeypatch, entry), calls


def _advertised(text):
    """The names a refusal lists as accepted, whatever their order."""
    return set(text.split("Accepted parameters: ", 1)[1].rstrip(".").split(", "))


def _catalog_refusal(registry, name, args):
    """Use the real public preparation path, never the real tool handler."""
    text = tool_resolution._prepare_public_builtin_args(
        registry._entries[name], dict(args), ctx=registry._ctx, registry=registry)
    assert text.startswith("⚠️ TOOL_ARG_ERROR"), text
    return text


def test_the_loop_returns_the_hint_in_that_calls_tool_message_and_runs_only_the_corrected_call(probe, tmp_path):
    """The corrected call omits `count`, which the schema requires and the handler defaults: it still runs."""
    registry, calls = probe
    sent = {"slipped": {"path": "x", "start_lien": SENT_VALUE}, "corrected": {"path": "x", "start_line": 7}}
    (tmp_path / "logs").mkdir(exist_ok=True)
    executor = StatefulToolExecutor()
    messages = []
    for key, args in sent.items():
        refused = key == "slipped"
        call = {"id": key, "type": "function", "function": {"name": "probe_tool", "arguments": json.dumps(args)}}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        errors = handle_tool_calls([call], registry, tmp_path / "logs", "root-task", executor, messages,
                                   {"tool_calls": []}, lambda _text: None)
        [reply] = [row for row in messages if row.get("role") == "tool" and row["tool_call_id"] == key]
        assert errors == int(refused), reply
        assert calls == ([] if refused else [("x", 7, 0)])
        if refused:
            assert "TOOL_ARG_ERROR" in reply["content"]
            assert "Did you mean 'start_line' for 'start_lien'?" in reply["content"]
            assert SENT_VALUE not in reply["content"]
        else:
            assert "CALLED" in reply["content"]


@pytest.mark.parametrize("sent,shown,meant", [
    ({"path": "x", "coun": SENT_VALUE}, "coun", "count"),
    ({"path": "x", "answerr": SENT_VALUE}, "answerr", "answer"),
    ({"path": "x", "start-line": SENT_VALUE}, "start-line", "start_line"),
    ({"Path": SENT_VALUE}, "Path", "path"),
    ({"path\u200b": SENT_VALUE}, "path\\u200b", "path"),  # one invisible mark, shown escaped
])
def test_one_clear_spelling_slip_is_asked_about_and_nothing_runs(probe, sent, shown, meant):
    registry, calls = probe
    result = registry.execute_result("probe_tool", sent)
    assert result.status == "error" and result.code == "TOOL_ARG_ERROR"
    assert f"unsupported argument(s): {shown}. Did you mean '{meant}' for '{shown}'? " in result.text
    assert SENT_VALUE not in result.text and "\u200b" not in result.text
    assert "missing required" not in result.text  # the field this reply renames a key to is not also forgotten
    assert calls == []


@pytest.mark.parametrize("sent", [
    {"path": "x", "total": 1},  # a different word
    {"path": "x", "start_line": 1, "start_lien": 2},  # the meant name was already sent
    {"path": "x", "answer`": 1, "anser": 2},  # two keys claim one name
    {"path": "x", "answer`": 1, "answer\n": 2},  # a claimant that is never shown still claims
    {"p\u0430th": "x"},  # a look-alike letter gets neither a guess nor an echo
    {"path": "x", "answer\n": 1, "MARKER\u00e9key": 2, "_MARKERcarrier": 3, "M" * 41: 4},
])
def test_anything_less_than_one_clear_slip_gets_only_the_list(probe, sent):
    registry, calls = probe
    result = registry.execute_result("probe_tool", sent)
    assert result.status == "error" and result.code == "TOOL_ARG_ERROR"
    assert "Did you mean" not in result.text
    assert not [part for part in ("\n", "\u0430", "MARKER", "M" * 41) if part in result.text]
    assert _advertised(result.text) == {"path", "start_line", "count", "answer"}
    assert calls == []


@pytest.mark.parametrize("sent,name,related", [
    ("paths", "path", True),
    ("Start-Line", "start_line", True), ("max lines", "max_lines", True),
    ("date", "data", False), ("max_entry", "max_entries", False), ("start", "start_line", False),
    ("sane", "start_line", False), ("start-lin", "start_line", False),
    ("\u212aind", "kind", False),  # the Kelvin sign lowercases to "k": only ASCII is folded
])
def test_only_one_spelling_slip_relates_two_names(sent, name, related):
    assert arg_name_relation(sent, name) is related


@pytest.mark.parametrize("tool,key", [("schedule_subagent", "model"), ("edit_text", "patch"), ("apply_patch", "path")])
def test_another_tools_real_parameter_is_not_called_a_slip(tmp_path, tool, key):
    """Each key is one edit from a name of the called tool, and a parameter other built-ins declare."""
    registry, _ctx = _registry(tmp_path)
    text = _catalog_refusal(registry, tool, {key: "x"})
    assert f"unsupported argument(s): {key}." in text
    assert "Did you mean" not in text


def test_every_claimant_blocks_another_keys_guess_and_distinct_pairs_keep_theirs(tmp_path):
    registry, _ctx = _registry(tmp_path)
    contested = _catalog_refusal(registry, "run_command", {"cmd": ["fixture-command"], "cd": "a", "cwwd": "b"})
    assert "Did you mean" not in contested
    lone = _catalog_refusal(registry, "run_command", {"cmd": ["fixture-command"], "cwwd": "b"})
    assert "Did you mean 'cwd' for 'cwwd'?" in lone
    pairs = _catalog_refusal(registry, "finish_task", {"action": "finish", "answer`": "A", "answer_sha256`": "B"})
    assert "Did you mean 'answer' for 'answer`'?" in pairs
    assert "Did you mean 'answer_sha256' for 'answer_sha256`'?" in pairs


@pytest.mark.parametrize("tool,call,rewritten,slipped,meant", [
    ("delegate_start", {"prompt": "x"}, {"root": "active_workspace"}, "rooot", "root"),
    ("run_command", {"cmd": ["fixture-command"]}, {"timeout": 5}, "timeout_sce", "timeout_sec"),
])
def test_a_name_the_call_sent_is_not_offered_back_after_normalization(
        tmp_path, tool, call, rewritten, slipped, meant):
    """Normalization drops the default `root` and reads the alias `timeout` as `timeout_sec`: both were sent."""
    registry, _ctx = _registry(tmp_path)
    both = _catalog_refusal(registry, tool, {**call, **rewritten, slipped: 5})
    assert f"unsupported argument(s): {slipped}." in both
    assert "Did you mean" not in both
    alone = _catalog_refusal(registry, tool, {**call, slipped: 5})
    assert f"Did you mean '{meant}' for '{slipped}'?" in alone


@pytest.mark.parametrize("child", [False, True])
def test_the_refusal_speaks_only_the_names_this_caller_is_shown(tmp_path, child):
    registry, ctx = _registry(tmp_path)
    if child:
        ctx.task_constraint = TaskConstraint(mode="local_readonly_subagent")
    shown = set(registry.get_schema_by_name("finish_task")["function"]["parameters"]["properties"])
    assert ("pending_review" in shown) is not child
    text = _catalog_refusal(registry, "finish_task", {"action": "finish", "pending_reveiw": "wait"})
    assert _advertised(text) == shown
    assert ("Did you mean 'pending_review' for 'pending_reveiw'?" in text) is not child
    assert ("pending_review" in text) is not child


def test_a_forgotten_required_field_is_named_beside_kwargs_and_pure_kwargs_still_runs(tmp_path, monkeypatch):
    ran: list = []

    def strict(ctx, *, field, count=0, **kwargs):
        ran.append("strict")
        return "CALLED"

    def loose(ctx, **kwargs):
        ran.append("loose")
        return "CALLED"

    fields = ("field", "count", "extra")
    registry = _inert_registry(tmp_path, monkeypatch, _inert_entry("probe_strict", strict, fields, fields),
                               _inert_entry("probe_loose", loose, ("field",), ("field",)))
    for tool, field in (("run_command", "cmd"), ("query_code", "op"), ("probe_strict", "field")):
        text = _catalog_refusal(registry, tool, {})
        assert f"missing required argument(s): {field}. " in text
    assert ran == []
    assert registry.execute_result("probe_loose", {}).text == "CALLED" and ran == ["loose"]


def test_an_unknown_key_and_a_forgotten_field_are_named_together_but_not_one_it_renames(probe):
    registry, calls = probe
    both = registry.execute_result("probe_tool", {"total": 1})
    assert "unsupported argument(s): total. missing required argument(s): path. Accepted parameters: " in both.text
    renamed = registry.execute_result("probe_tool", {"Path": "x", "total": 1})
    assert "Did you mean 'path' for 'Path'? " in renamed.text and "missing" not in renamed.text
    assert calls == []


@pytest.mark.parametrize("key,slip", [("Path", True), ("patCh", False)])
def test_a_case_variant_of_another_tools_word_is_that_word_and_not_a_slip(tmp_path, key, slip):
    """`patCh` is one letter from read_file's `path` but spells apply_patch's `patch`: its sender meant that word.
    `Path` folds to `path` itself, whose own name never counts against it, so it stays a slip."""
    registry, _ctx = _registry(tmp_path)
    text = _catalog_refusal(registry, "read_file", {key: "x"})
    assert (f"Did you mean 'path' for '{key}'? " in text) is slip
    assert ("missing required argument(s): path. " in text) is not slip  # a renamed field is not also forgotten


def test_an_ascii_backslash_and_an_escaped_mark_have_distinct_spellings(tmp_path):
    registry, _ctx = _registry(tmp_path)
    text = _catalog_refusal(registry, "read_file", {"path\u200b": 1, "path\\u200b": 2})
    assert "unsupported argument(s): path\\\\u200b, path\\u200b. " in text
    assert "Did you mean 'path' for 'path\\u200b'? " in text and text.count("Did you mean") == 1


@pytest.mark.parametrize("tool,call", [
    ("run_command", {"cmd": ["fixture-command"]}), ("run_script", {"script": "fixture"}),
    ("start_service", {"cmd": ["fixture-command"]}),
])
def test_the_root_note_does_not_choose_between_two_sources_for_the_directory(tmp_path, tool, call):
    """An additional cwd or a competing key leaves the directory choice to the caller."""
    registry, _ctx = _registry(tmp_path)
    alone = _catalog_refusal(registry, tool, {**call, "root": "system_repo"})
    assert alone.endswith(" Use cwd=system_repo or cwd=system_repo/subdir, not root.")
    sent = _catalog_refusal(registry, tool, {**call, "cwd": "sub", "root": "system_repo"})
    slipped = _catalog_refusal(registry, tool, {**call, "cwwd": "sub", "root": "system_repo"})
    for text in (sent, slipped):
        assert text.endswith(" Choose the working directory with cwd, not root.")
        assert "system_repo" not in text and "Did you mean" not in text
    lone = _catalog_refusal(registry, tool, {**call, "cwwd": "sub"})
    assert "Did you mean 'cwd' for 'cwwd'? " in lone


# --- #4830: a failed call that left out a required key carries the tool's schema --------------------------

def _reported_failure(ctx, path="", count=None):
    """Python defaults on keys its schema requires, and its own typed failure (as ``set_task_cost_cap``'s binding)."""
    from ouroboros.tools.tool_result import ToolResult

    if count in (None, "bad"):
        return ToolResult(status="error", code="TOOL_REPORTED_FAILURE", meta={"reason_code": "invalid_count"},
                          text=json.dumps({"ok": False, "error": "invalid_count"}))
    return "CALLED"


@pytest.fixture
def reported(tmp_path, monkeypatch):
    """A cold reporting tool and a cold defaulted one beside the loop's own text-loop binding (``call_tool``)."""
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools.tool_discovery import bind_resident_schemas

    registry = _inert_registry(
        tmp_path, monkeypatch,
        _inert_entry("probe_report", _reported_failure, ("path", "count"), ("path", "count")),
        _inert_entry("probe_default", lambda ctx, path="", count=0: "CALLED", ("path", "count"), ("path", "count")))
    resident = initial_tool_schemas(registry, context_mode="low")
    assert "call_tool" in {schema["function"]["name"] for schema in resident}
    assert not {"probe_report", "probe_default"} & {schema["function"]["name"] for schema in resident}
    bind_resident_schemas(registry, resident, gateway=True)
    (tmp_path / "logs").mkdir(exist_ok=True)
    return registry, resident


def _loop_row(registry, tmp_path, name, args, **kwargs):
    from ouroboros.loop_tool_execution import _execute_single_tool
    from ouroboros.tools.tool_discovery import resolve_gateway_call

    call = {"id": f"c-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
    return _execute_single_tool(registry, resolve_gateway_call(call, tools=registry), tmp_path / "logs",
                                "root-task", **kwargs)["tool_result"]


def _with_schema(result, raw):
    """The tool's own result and typed facts unchanged, its text kept whole as ``producer_text``, and exactly one
    schema block after it, as a host note."""
    assert (result.status, result.code, result.meta) == (raw.status, raw.code, raw.meta)
    assert result.producer_text == raw.text and result.host_annotations == (result.text[len(raw.text) + 2:],)
    assert result.text.startswith(raw.text + "\n\n✅ Call schemas for call_tool(name, arguments): probe_report.")
    assert result.text.count("\n## probe_report\n") == 1 and '"required": ["path", "count"]' in result.text, result.text
    return result


@pytest.mark.parametrize("args", [{}, {"path": "x"}, {"count": None}])
def test_a_failure_after_a_call_that_left_out_a_required_key_carries_the_schema(reported, tmp_path, args):
    from ouroboros.tools.tool_discovery import with_gateway_schema

    registry, _resident = reported
    raw = registry.execute_result("probe_report", args)
    assert (raw.status, raw.code) == ("error", "TOOL_REPORTED_FAILURE")
    assert raw.text == json.dumps({"ok": False, "error": "invalid_count"}), "the tool's own call stays its own JSON"
    door = registry.execute_result("call_tool", {"name": "probe_report", "arguments": args})
    _with_schema(door, raw)
    assert with_gateway_schema(registry, "probe_report", door, via="call_tool", args=args) is door, "added once"
    unwrapped = _loop_row(registry, tmp_path, "call_tool", {"name": "probe_report", "arguments": args})
    _with_schema(unwrapped, raw)
    _with_schema(_loop_row(registry, tmp_path, "probe_report", args), raw)  # a direct call of a cold tool


@pytest.mark.parametrize("args", [{"path": "x", "count": None}, {"path": "x", "count": "bad"}])
def test_a_failure_of_a_call_that_gave_every_required_key_stays_as_it_is(reported, tmp_path, args):
    """An explicit null is a key given; a business failure of a complete call is no argument fault."""
    registry, _resident = reported
    raw = registry.execute_result("probe_report", args)
    assert raw.code == "TOOL_REPORTED_FAILURE"
    for result in (registry.execute_result("call_tool", {"name": "probe_report", "arguments": args}),
                   _loop_row(registry, tmp_path, "call_tool", {"name": "probe_report", "arguments": args}),
                   _loop_row(registry, tmp_path, "probe_report", args)):
        assert (result.status, result.code, result.text) == (raw.status, raw.code, raw.text)


def test_a_defaulted_call_still_runs_and_no_schema_follows(reported, tmp_path):
    registry, _resident = reported
    for result in (registry.execute_result("probe_default", {"path": "x"}),
                   registry.execute_result("call_tool", {"name": "probe_default", "arguments": {}}),
                   _loop_row(registry, tmp_path, "call_tool", {"name": "probe_default", "arguments": {}}),
                   _loop_row(registry, tmp_path, "probe_default", {})):
        assert (result.status, result.text) == ("ok", "CALLED")


def test_no_schema_beside_a_resident_a_hidden_a_blocked_or_a_host_refused_call(reported, tmp_path):
    from ouroboros.tools.tool_discovery import bind_resident_schemas, with_gateway_schema
    from ouroboros.tools.tool_result import ToolResult, launch_refusal_result

    registry, resident = reported
    failure = registry.execute_result("probe_report", {})
    for refusal in (launch_refusal_result("owner_operation_refused", not_started=True),
                    ToolResult(status="error", code="TOOL_REPORTED_FAILURE", text="host refused")):
        assert _loop_row(registry, tmp_path, "probe_report", {}, host_refusal=refusal).text == refusal.text
    blocked = ToolResult(status="blocked", code="ACCESS_BLOCKED", text="⚠️ TOOL_ACCESS_BLOCKED: no.")
    assert with_gateway_schema(registry, "probe_report", blocked, via="call_tool", args={}) is blocked
    bind_resident_schemas(registry, [*resident, registry.get_schema_by_name("probe_report")], gateway=True)
    assert _loop_row(registry, tmp_path, "probe_report", {}).text == failure.text  # its schema is in the request
    registry._ctx.task_contract = {"disabled_tools": ["probe_report"]}
    assert with_gateway_schema(registry, "probe_report", failure, via="call_tool", args={}) is failure
    hidden = registry.execute_result("call_tool", {"name": "probe_report", "arguments": {}})
    assert "## probe_report" not in hidden.text and "invalid_count" not in hidden.text
