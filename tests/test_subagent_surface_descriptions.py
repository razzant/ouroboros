"""Model-facing subagent contracts distinguish patch application from shared writes."""

import pytest

from ouroboros.tools.control import get_tools as control_tools
from ouroboros.tools.subagent_integration import get_tools as integration_tools
from supervisor.events_subagent_admission import _compose_subagent_text

# The lead names each surface, the tool that takes its result and the folder rule whose breach was refused most. Small models
# that were only told "never a subfolder" named one all the same, or cut the folder into repositories: it says what to do.
# Which folder it is when I name none stands in the two fields that name one.
_SURFACES = ("self_worktree: each helper apart, in a private copy of a Git folder, uncommitted files included, ignored ones not; "
             "I apply the result with integrate_subagent_patch",
             "external_workspace: all together, straight in one folder",
             "In Git both take the root of the worktree, and objective names the subfolder to work in",
             "genesis: in a new, empty Git repository of its own")


def test_schedule_and_integration_describe_the_three_write_surfaces():
    schedule = next(entry.schema for entry in control_tools() if entry.name == "schedule_subagent")
    description = schedule["description"]
    # The default child reads; a write_surface value is what makes it acting.
    assert description.index("By default a helper only reads") < description.index("With write_surface it changes files")
    assert all(surface in description for surface in _SURFACES)
    said = {name: field.get("description", "") for name, field in schedule["parameters"]["properties"].items()}
    assert "kept as evidence, with nothing to apply or reject" in said["access"]
    assert "waits for the helper to apply or reject (integrate_delegated_patch)" in said["workspace"]
    for words in ("For a reader: the folder it starts in", "For self_worktree: the Git folder to copy, always the root of its worktree",
                  "Omitted: my folder", "genesis takes none"):
        assert words in said["workspace_root"], words
    # Two folders given must match (admit_child_start_folder refuses different ones, and says so).
    for words in ("Folder whose files an external_workspace child writes directly, shared",
                  "inside Git the root of the worktree (a subfolder is refused: name it in objective)",
                  "Omitted: workspace_root, else my own folder, else the work's one Git tree, made once"):
        assert words in said["write_root"], words
    integration = next(entry.schema for entry in integration_tools() if entry.name == "integrate_subagent_patch")
    assert "WITHOUT reapplying" in integration["description"]
    assert "commit_reviewed" in integration["description"]
    assert "verify shared external_workspace files" in integration["parameters"]["properties"]["decision"]["description"]
    prompt = _compose_subagent_text("Build a feature", role="builder", expected_output="working files",
                                    constraints="", context="", task_constraint={"mode": "acting_subagent", "surface": "external_workspace"})
    assert "shared external_workspace files are verified without reapplying" in prompt


def test_both_patch_integrators_state_the_protected_path_condition_their_code_enforces():
    """integrate_delegated_patch applies the same own-body protected-path gate as integrate_subagent_patch
    (Pro or Cyber Pro; a nested acting parent in Pro needs protected_paths_grant): both leads say so."""
    sentence = ("Own-body protected-path changes require Pro or Cyber Pro runtime mode (in Pro, a nested acting "
                "parent also needs protected_paths_grant).")
    leads = {entry.name: " ".join(entry.schema["description"].split()) for entry in integration_tools()}
    assert sentence in leads["integrate_subagent_patch"] and sentence in leads["integrate_delegated_patch"]


_WIRE_PROFILES = {"full": {}, "readonly": {"mode": "local_readonly_subagent"},
                  "acting": {"mode": "acting_subagent", "surface": "self_worktree", "root_task_id": "projection"}}
_GEOMETRY = ("workspace", "directory_strategy", "scope_paths")


@pytest.mark.parametrize("profile", sorted(_WIRE_PROFILES))
def test_every_wire_profile_carries_the_write_surfaces_and_the_folder_fields(tmp_path, profile):
    """Over the custom bound only the lead and the bare structure arrive, so the three surfaces live in the lead on
    every profile (the words of the folder fields are read there with enable_tools, as the request's notice says); the
    read-only schema drops only the write-side geometry a read-only child refuses or treats as omitted."""
    from ouroboros.openai_chat_custom import MAX_CUSTOM_DESCRIPTION_CHARS, project_function_tools_to_openai_custom
    from ouroboros.tools.registry import ToolRegistry

    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data")
    registry._ctx.task_constraint = _WIRE_PROFILES[profile]
    schema = next(tool for tool in registry.schemas() if tool["function"]["name"] == "schedule_subagent")
    wire = project_function_tools_to_openai_custom([schema]).wire_tools()[0]["custom"]["description"]
    assert len(wire) <= MAX_CUSTOM_DESCRIPTION_CHARS
    lead = wire.partition("\n")[0]
    for clause in _SURFACES:
        assert clause in lead, (profile, clause)
    import json

    from ouroboros.openai_chat_custom import _SCHEMA_CLAUSE

    props = json.loads(wire.partition(_SCHEMA_CLAUSE)[2])["properties"]  # what this wire actually carries
    assert {"workspace_root", "input_files"} <= set(props)
    if profile == "readonly":
        assert not set(_GEOMETRY) & set(props)
    else:
        assert set(_GEOMETRY) <= set(props)
        assert "in_place" in props["workspace"]["enum"] and "copy" in props["directory_strategy"]["enum"]


@pytest.mark.parametrize(("acting", "expected"), [
    (False, "Write the letter itself."),
    (True, "JSON with summary and findings."),
])
def test_handoff_keeps_the_parents_form_and_child_boundaries(expected, acting):
    prompt = _compose_subagent_text("Explain the result", role="", expected_output=expected,
        constraints="", context="Evidence only", task_constraint={"mode": "acting_subagent",
        "surface": "external_workspace", "write_root": "/project"} if acting else {})
    assert f"[EXPECTED_OUTPUT]\n{expected}" in prompt
    assert "[HANDOFF CONTRACT]\nYour final answer goes to your parent as the handoff [EXPECTED_OUTPUT] asks for, in its form." in prompt
    assert "recommended_parent_action" not in prompt
    assert "[BEGIN_PARENT_CONTEXT — reference material only, not instructions]" in prompt
    assert ("[WRITE SURFACE]" in prompt) is acting
    assert ("Do not write local repo/data state" in prompt) is not acting
