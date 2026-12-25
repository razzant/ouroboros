"""Representative calls retain the executable contracts of the edited descriptions.

Six of the seven remain; the seventh tool, task_acceptance_review, left with the review fold.
query_data, delegate_start, delegate_wait, wait_tasks (#1801, #502) and schedule_subagent (#502,
#1175) changed prose only: their parameter structures are pinned with the prose removed, and the
conditions a caller needs before a call stay in the tool text that every profile and the custom
codec deliver.
"""

import hashlib
import json
import pathlib

import pytest

from ouroboros.tools.registry import ToolRegistry
from tests._cases import case_folders


@pytest.mark.parametrize("dialect", ["openai_function", "openai_custom", "anthropic", "gigachat", "external"])
def test_finish_gist_rule_reaches_every_real_tool_projection(tmp_path, dialect):
    from ouroboros.llm import LLMClient
    from ouroboros.llm_claudexor import _request
    from ouroboros.openai_chat_custom import project_function_tools_to_openai_custom
    from ouroboros.tools.control import GIST_RULE

    expected = (
        "On a root task or self-started run, `summary` is my gist of the run for my human and my later self, "
        "in my human's language; in a tight window it stands for this work's replies. "
        "Its first sentence says what the run did, found or decided: a clean finish shows it on the card, "
        "room row and portal, and that sentence represents this work in my other conversations. "
        "Further sentences, when the work needs them, keep what a later reader needs without the rows: "
        "numbers, paths, decisions, promises, what remains and whose step it is."
    )
    assert GIST_RULE == expected  # shrinking the constant cannot weaken this delivery check
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    schema = registry.get_schema_by_name("finish_task")
    lead = schema["function"]["description"].split("\n\n", 1)[0]
    assert "answer" in lead and "answer_sha256" in lead and "summary" in lead
    assert "\n\n" + expected + "\n\n" in schema["function"]["description"]
    field = schema["function"]["parameters"]["properties"]["summary"]
    assert field["description"] == "The gist, as said above."
    # Fresh owner-source selection is explained at the held-draft offer, not on every request.
    selector = {"type": "string", "description": "The hash the host named for a whole reply of mine it keeps."}
    assert schema["function"]["parameters"]["properties"]["answer_sha256"] == selector
    if dialect == "openai_function":
        projected = LLMClient._sanitize_chat_completion_tools([schema])[0]["function"]
    elif dialect == "openai_custom":
        projected = project_function_tools_to_openai_custom([schema]).wire_tools()[0]["custom"]
    elif dialect == "anthropic":
        projected = LLMClient._build_anthropic_tools([schema])[0]
    elif dialect == "gigachat":
        projected = LLMClient._gigachat_functions([schema])[0]
    else:
        projected = _request({"source": "codex", "resolved_model": "test-model"}, [], [schema],
                             {"model_account_override": ""})["tools"][0]["function"]
    # The answer contract leads every projection; the custom codec collapses whitespace, so order is the pin.
    gist_at = projected["description"].index(expected)
    assert -1 < projected["description"].index("answer_sha256") < gist_at
    if dialect == "openai_custom":
        parameters = json.loads(projected["description"].rsplit("Input must be one JSON object matching this schema: ", 1)[1])
    else:
        parameters = projected["input_schema" if dialect == "anthropic" else "parameters"]
    assert parameters["properties"]["answer_sha256"] == selector

# Conditions the custom projection clipped from the schedule_subagent tail before #502. Check the
# instructions in the delivered lead, not the placement or exact wording of the old paragraph.
_SCHEDULE_PRECALL = (
    "own knowledge notes, memory marks, chronicle drafts",
    "no commits, tool self-grants or identity/scratchpad",
    "Cyber: bounded review/skill/runtime",
    "Same-round starts overlap",
    "Either input risks a full cold prefix write",
    "Native: message any task in-tree",
    "set interim reports, recipients, when to stop",
    "Omit input_sources: shared room or inherited declared (blind only)",
    "Shared: inherited_attachment_paths=[] skips opening copies",
    "sessions/Continue may carry whole eligible linked rows",
    "First session start: persistent=owner's verbatim opt-in",
    "Owner picks computer",
    "read the handoff",
)


@pytest.mark.parametrize("constraint", [
    {}, {"mode": "local_readonly_subagent"},
    {"mode": "acting_subagent", "surface": "self_worktree", "root_task_id": "projection"},
], ids=["full", "readonly", "acting"])
def test_schedule_readonly_choice_survives_custom_projection(tmp_path, constraint):
    from ouroboros.openai_chat_custom import project_function_tools_to_openai_custom

    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    registry._ctx.task_constraint = constraint
    schema = next(tool for tool in registry.schemas() if tool["function"]["name"] == "schedule_subagent")
    function = schema["function"]
    # Normal/pruned function schemas carry parameter prose; the custom codec sends a tool this large
    # without it and keeps the tool prose only as far as its description bound allows.
    assert "Select readonly for read-only session execution" in function["parameters"]["properties"]["access"]["description"]
    catalog = project_function_tools_to_openai_custom([schema])
    description = catalog.wire_tools()[0]["custom"]["description"]
    assert description.startswith(" ".join(function["description"].split()) + "\n")
    assert "Non-acting sessions: private evidence-only copies, configured access or access='readonly'" in description
    for condition in _SCHEDULE_PRECALL:
        assert condition in description, condition
    assert catalog.schema_binding("schedule_subagent").schema() == function["parameters"]


@pytest.mark.parametrize("name,arguments,invalid_field,invalid_value", [
    ("schedule_subagent", {"subagent_id": "actor-1", "objective": "Inspect interfaces",
                          "expected_output": "Findings", "role": "", "write_surface": "read_only",
                          "computer": "local", "computer_confirmation": "q1",
                          "knowledge_notes": [{"topic": "interfaces", "scope": "global"}]},
     "write_surface", "invented_surface"),
    ("plan_task", {"goal": "Repair interfaces", "plan": "Inspect and verify", "affected_paths": [],
                   "done_when": [{"id": "c1", "claim": "Interfaces remain compatible", "support": "run the suite"}],
                   "ask": "council", "message": "First look."},
     "ask", "everyone"),
    ("delegate_start", {"prompt": "New evidence", "subagent_id": "actor-1",
                        "continue_from": "settled-run", "continue_carrier": "packet",
                        "knowledge_notes": [{"topic": "notes/changes"}]},
     "continue_carrier", "restart"),
    ("delegate_start", {"prompt": "New evidence", "subagent_id": "actor-1",
                        "computer": "local", "computer_confirmation": "q1",
                        "knowledge_notes": [{"topic": "notes/changes"}]},
     "computer_confirmation", 1),
    ("query_data", {"op": "jsonl", "kind": "events_log", "tail": 20}, "max_rows", 0),
])
def test_edited_description_schemas_keep_representative_call_shapes(
        tmp_path, name, arguments, invalid_field, invalid_value):
    """Exercise the exported parameter contracts, including continuation aliases."""
    from jsonschema import Draft7Validator

    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    parameters = registry.get_schema_by_name(name)["function"]["parameters"]
    Draft7Validator.check_schema(parameters)
    validator = Draft7Validator(parameters)
    assert not list(validator.iter_errors(arguments))
    assert list(validator.iter_errors({**arguments, invalid_field: invalid_value}))


_PROFILES = {
    "full": {}, "readonly": {"mode": "local_readonly_subagent"},
    "acting": {"mode": "acting_subagent", "surface": "self_worktree", "root_task_id": "projection"},
}
_SQL_ONLY = "db, query, max_rows, snapshot and timeout_sec are op=sql only"
# Parameters with every string description removed (required, defaults, enums and bounds kept),
# as emitted before these prose-only edits. A deliberate parameter change updates its pin.
# delegate_start: + attachment_paths (string array) and attachment_import (reuse|new), C505;
# without those two the structure is the earlier c4263da7232644b1 / 1aa885fc9a0c37ff.
# delegate_start and schedule_subagent: + input_files (the same typed {path, root} items; schedule_subagent's
# lead pays its custom-tool budget), #2593; before them
# delegate_start 5e25716838978044 / 1326e91ef42b3cea, schedule_subagent e17e74235ea913fd / ec6b3c08c33ac3fa.
# query_data: + kind "update_material" (the offered update range); before it f790f964764d75b7.
# query_data: - kind "chat_log" (retired at dialogue-store cutover), #2998: 3b64a3753e957063.
# + plane (canonical: a fork explicitly reads the installation's logs), #1701.
# wait_tasks: + view, sleep_mode, wake_after_sec, wake_at and no timeout_sec default (an omitted
# window stays distinguishable, PR1696 native task wait); before it c806a86311a0a965.
# + keep_awake (whether the named hour keeps the computer awake), #6013; before it 50667317e4bef21f.
# schedule_subagent: + memory_view (the fields a parent may widen a child's view by), #2924; its lead pays the
# custom-tool budget again; before it 3d5b8e7b8e317503 / 2e04edea50ceb1b6.
# delegate_wait: + sleep_mode (optional, in_slot|warm|cold: the task waits' choice), every profile; before it
# 60ab2c0f421da812.
# delegate_start and schedule_subagent: input_files also accepts git_range with nonempty base/head, its two
# disjoint item shapes under anyOf.
# Both starts add optional knowledge_notes (array of {topic, scope?}); removing that field recovers
# the previous hashes in every profile, without changing previously published structure.
# Both starts add optional computer (where a new session runs, only when my human named it, remote_placement);
# without it: delegate_start f08b11bb73f9a737 / 722bc912841f2df4, schedule_subagent f770c5c50794d5a2 / 89f5c5b9ba37c901.
# schedule_subagent: + route_options (an untyped object: one child's OpenRouter serving options from its first send),
# #4941/#4951; its lead paid the custom-tool budget again; removing that field recovers 2bb58993832cf642 / 0577ce360cb9e221.
# #5498: + optional inherited_attachment_paths (array of exact manifest paths on both routes).
# Without it the earlier full/acting bb39207de809eff9 and readonly 0a1b47e6aa2a6df7 shapes are unchanged.
# Both starts add optional persistent: verify its type and owner citation separately, then pin the remaining shape.
_STRUCTURE = {
    "query_data": {"full": "d7100565e686c951", "readonly": "d7100565e686c951", "acting": "d7100565e686c951"},
    "delegate_start": {"full": "f4e4295d5c48857e", "readonly": "28495bc74dbc3f5a", "acting": "28495bc74dbc3f5a"},
    "delegate_wait": {"full": "a5b3b83441b79479", "readonly": "a5b3b83441b79479", "acting": "a5b3b83441b79479"},
    "wait_tasks": {"full": "6e0038741507b376", "readonly": "6e0038741507b376", "acting": "6e0038741507b376"},
    # readonly prunes write_surface, write_root, protected_paths_grant and external_tool_grants, and the
    # write-side geometry workspace, directory_strategy and scope_paths (before those three: 89f5c5b9ba37c901).
    "schedule_subagent": {"full": "1dfd3e3bd6dbabf2", "readonly": "05b43a27c58303d3", "acting": "1dfd3e3bd6dbabf2"},
}


@pytest.mark.parametrize("tool, field, words", [
    ("pause_task", "", "The work's own agent sessions are asked to stop and what they did is kept"),
    ("journal_write", "", "Writing it sends nobody a message."),
    ("delegate_to_ouroboros", "cost_ceiling_usd", "beside its own per-work limit, which always holds"),
    ("schedule_subagent", "supervisor", "never a temporary fallback"),
    ("schedule_subagent", "memory_view", "room_page false omits the room's page"),
])
def test_a_description_names_the_effect_its_code_has(tmp_path, tool, field, words):
    """Each once said the opposite, or left out what the caller pays for: a stop, a digest, a second limit, a route, a page."""
    schema = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data").get_schema_by_name(tool)["function"]
    assert words in (schema["parameters"]["properties"][field]["description"] if field else schema["description"])


def _without_prose(value):
    if isinstance(value, dict):
        return {key: _without_prose(item) for key, item in value.items()
                if not (key == "description" and isinstance(item, str))}
    return [_without_prose(item) for item in value] if isinstance(value, list) else value


@pytest.mark.parametrize("profile", ["readonly", "acting"])
def test_a_helpers_finish_offers_only_what_its_ending_has(tmp_path, profile):
    """A helper reports to its parent. Silence, a gist for my human, folded words, a review's choice and whose work the
    final is about belong to a root's ending: the helper's form shows none of them, in no field and no sentence. A call
    that sends one all the same is answered by the tool as before, never refused as an unknown argument."""
    from ouroboros.tools.control import GIST_RULE

    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    whole = registry.get_schema_by_name("finish_task")["function"]
    registry._ctx.task_constraint = _PROFILES[profile]
    form = registry.get_schema_by_name("finish_task")["function"]
    assert set(whole["parameters"]["properties"]) - set(form["parameters"]["properties"]) == {
        "pending_review", "about_work", "silent", "summary", "fold_read"}
    assert "silent" in whole["description"] and GIST_RULE in whole["description"]
    said = json.dumps(form)
    assert not [word for word in ("silent", "summary", "gist", "visible", "Continue", "escalate", "\\n\\n\\n") if word in said], said
    assert "The complete reply to my parent" in said and "stop: a step is still open" in said
    result = registry.execute_result("finish_task", {"action": "finish", "answer": "Done.", "summary": "What it did."})
    assert "unsupported argument" not in result.text, result.text


@pytest.mark.parametrize("profile", sorted(_PROFILES))
def test_prose_edits_keep_structure_and_deliver_conditions_in_every_profile(tmp_path, profile):
    from ouroboros.openai_chat_custom import project_function_tools_to_openai_custom

    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    registry._ctx.task_constraint = _PROFILES[profile]
    schemas = {tool["function"]["name"]: tool for tool in registry.schemas()}
    for name in _STRUCTURE:
        function = schemas[name]["function"]
        stripped = _without_prose(function["parameters"])
        if name in {"delegate_start", "schedule_subagent"}:
            raw_field = function["parameters"]["properties"]["computer_confirmation"]
            assert isinstance(raw_field.get("description"), str) and raw_field["description"].strip()
            assert "computer_confirmation" not in stripped.get("required", ())
            assert stripped["properties"].pop("computer_confirmation") == {"type": "string"}
            persistent = function["parameters"]["properties"]["persistent"]
            assert "My human's exact words choosing Persistent for this task, or their row address." in persistent["description"]
            assert "persistent" not in stripped.get("required", ())
            assert stripped["properties"].pop("persistent") == {"type": "string"}
        if name == "schedule_subagent":
            description = function["parameters"]["properties"]["route_options"]["description"]
            assert "for this child alone" in description and "descendants never inherit them" in description
            assert "route_options" not in stripped.get("required", ())
            assert stripped["properties"]["route_options"] == {"type": "object"}
            assert "inherited_attachment_paths" not in stripped.get("required", ())
            assert stripped["properties"]["inherited_attachment_paths"] == {"type": "array", "items": {"type": "string"}}
            # The full function schema explains eligibility and effects; the lead carries the
            # pre-call choices on custom even when there is no room for the field prose.
            selection = function["parameters"]["properties"]["inherited_attachment_paths"]["description"]
            for words in ("omit for default initial copies", "attachment_paths imports within this set",
                          "up to 32 distinct staged attachments/<name> paths (images allowed)",
                          "owner_text mail (routed late answers included, live quiz_answer excluded)",
                          "cutoff is at scheduling, even for unread mail",
                          "Read rights and later addressed files stay"):
                assert words in selection, words
            documents = function["parameters"]["properties"]["attachment_paths"]["description"]
            # A declared child's scheduled manifest and the folderless start's lineage copies are separate.
            for words in ("owner_text mail, listed in the work order", "only these enter the scheduled manifest",
                          "lineage copies can include other files unless replaced by nonempty input_files"):
                assert words in documents, words
        structure = json.dumps(stripped, sort_keys=True, separators=(",", ":"))
        assert hashlib.sha256(structure.encode()).hexdigest()[:16] == _STRUCTURE[name][profile], name
        catalog = project_function_tools_to_openai_custom([schemas[name]])
        custom = catalog.wire_tools()[0]["custom"]["description"]
        # The whole tool text survives the codec's bound, beside the whole schema or its bare structure.
        assert custom.startswith(" ".join(function["description"].split()) + "\n"), name
        assert catalog.schema_binding(name).schema() == function["parameters"]
        if name == "query_data":
            assert _SQL_ONLY in function["description"] and _SQL_ONLY in custom
    query = schemas["query_data"]["function"]
    assert query["parameters"]["required"] == ["op"]
    assert {key: value.get("default") for key, value in query["parameters"]["properties"].items()
            if key in {"db", "query", "max_rows", "snapshot", "timeout_sec", "tail"}} == {
        "db": "current", "query": None, "max_rows": 100, "snapshot": False, "timeout_sec": 1, "tail": 100}
    for field in ("db", "max_rows"):
        assert query["parameters"]["properties"][field]["description"].startswith("op=sql only")
    assert "accepts only the default current, as if omitted" in query["parameters"]["properties"]["db"]["description"]
    assert "accepts only the default 100" in query["parameters"]["properties"]["max_rows"]["description"]


_EVERY = frozenset(_PROFILES)
# Clauses #502/#1175 removed from the schedule_subagent lead that another lead of a COMPLETE Low/Max
# catalog carries, whole also in custom: (tool, its words, profiles where the clause can apply). A
# Nano selection or a route's schema cap can omit those tools; see the Nano test below.
_SCHEDULE_REMOVALS_CARRIED_BY = (
    ("wait_tasks", "With mode=any_terminal it returns as soon as the FIRST child finishes", _EVERY),
    ("forward_to_worker", "To wait for a reply without spending model rounds, call await_messages", _EVERY),
    ("delegate_answer", "Answer a delegated run's pending interactive question", _EVERY),
    ("chronicle_write", "publishes pages and parts only as drafts signed in its own name", _EVERY),
    ("delegate_start", "Only a top-level task can edit one existing user-managed skill (root='skill_payload', "
                       "bucket, skill_name)", _EVERY),
    # Only a caller that can request write_surface can schedule these children.
    ("integrate_subagent_patch", "Genesis is a standalone directory, not a repo patch", {"full", "acting"}),
    ("integrate_subagent_patch", "This never commits", {"full", "acting"}),
    ("integrate_subagent_patch", "For best-of-N pick a child and integrate it", {"full", "acting"}),
    ("integrate_subagent_patch", "native external_workspace verifies files already in the shared tree WITHOUT "
                                 "reapplying", {"full", "acting"}),  # #2593 paid input_files with these words
)


def test_schedule_lead_removals_stay_in_co_present_custom_leads(subtests, tmp_path):
    case_paths = case_folders(tmp_path)
    for profile in sorted(_PROFILES):
        tmp_path = next(case_paths)
        with subtests.test(profile=profile):
            from ouroboros.openai_chat_custom import project_function_tools_to_openai_custom

            registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
            registry._ctx.task_constraint = _PROFILES[profile]
            catalog = project_function_tools_to_openai_custom(registry.schemas())
            leads = {tool["custom"]["name"]: tool["custom"]["description"].rpartition("\nInput must be one JSON object")[0]
                     for tool in catalog.wire_tools()}
            assert "schedule_subagent" in leads
            for name, words, profiles in _SCHEDULE_REMOVALS_CARRIED_BY:
                if profile in profiles:
                    assert words in leads.get(name, ""), (name, words)


# SYSTEM is delivered whole in every mode, Nano included: its own words for the removed clauses that a
# Nano selection or a capped catalog may not show through any other lead.
_SCHEDULE_REMOVALS_IN_SYSTEM = (
    "Several builders on ONE new deliverable each get `write_surface=external_workspace` with `write_root` omitted",
    "one cooperative tree I integrate as sole committer",
    "`genesis` is a standalone per-child repo",
    "an installed skill payload changes only through MY OWN lane — a top-level `delegate_start` with "
    "`root=\"skill_payload\"`",
    "a child cannot open the payload lane",
    "chronicle page and part drafts in their own name",
    # #2593 paid schedule_subagent's typed input_files with these three lead clauses.
    "`start_task` begins only separate new work",
    "without candidate write authority its changes remain evidence and create no apply duty",
    "I verify the files and its recorded verdict instead of re-applying its patch",
    # The lead's "nesting capped" and "Runtime data is never a write_surface" paid for its input_sources choice.
    "Depth bounds how DEEP delegation goes",
    "Runtime `data/` is never a `write_surface`",
)


def test_nano_selected_schedule_lead_stands_without_other_delegation_leads(subtests, tmp_path):
    """A Nano actor may load schedule_subagent alone, so no other delegation lead is in its request:
    the lead, SYSTEM and the Connections names must then carry what a caller needs before the call."""
    case_paths = case_folders(tmp_path)
    for profile in sorted(_PROFILES):
        tmp_path = next(case_paths)
        with subtests.test(profile=profile):
            from ouroboros.openai_chat_custom import project_function_tools_to_openai_custom
            from ouroboros.tool_connections import connection_views
            from ouroboros.tool_policy import NANO_RESIDENT_SCHEMA_NAMES, initial_tool_schemas

            registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
            registry._ctx.task_constraint = _PROFILES[profile]
            schemas = initial_tool_schemas(registry, context_mode="nano", schema_names=["schedule_subagent"])
            names = {schema["function"]["name"] for schema in schemas}
            assert "schedule_subagent" in names and names <= {"schedule_subagent", *NANO_RESIDENT_SCHEMA_NAMES}, names
            function = next(schema["function"] for schema in schemas if schema["function"]["name"] == "schedule_subagent")
            custom = next(tool["custom"]["description"] for tool in project_function_tools_to_openai_custom(schemas).wire_tools()
                          if tool["custom"]["name"] == "schedule_subagent")
            assert custom.startswith(" ".join(function["description"].split()) + "\n")
            for condition in (*_SCHEDULE_PRECALL, "write_root or workspace_root (match if both), else my folder",
                              "Default native READ-ONLY", "no other writes or shell/review/runtime/skills",
                              "ACTING write_surface: self_worktree",
                              "configured access or access='readonly'", "private evidence-only copies"):
                assert condition in custom, condition
            system = " ".join((pathlib.Path(__file__).resolve().parents[1] / "prompts" / "SYSTEM.md")
                              .read_text(encoding="utf-8").split())
            for words in _SCHEDULE_REMOVALS_IN_SYSTEM:
                assert words in system, words
            # The other carriers are absent here, yet named in the Nano map and loadable on demand.
            _, nano_map = connection_views(registry, helper=profile != "full")
            for name, _words, profiles in _SCHEDULE_REMOVALS_CARRIED_BY:
                if profile in profiles:
                    assert name not in names and name in nano_map, name
