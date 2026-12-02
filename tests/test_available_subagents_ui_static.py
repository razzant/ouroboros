"""Focused build-free guards for the Phase 1C Available subagents UI."""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULES = ROOT / "web" / "modules"


def _read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def test_available_subagents_is_one_canonical_settings_editor() -> None:
    editor = _read(MODULES / "subagents_settings.js")
    assert "OUROBOROS_SUBAGENTS" in editor
    assert "OUROBOROS_SUBAGENT_HARNESS" not in editor
    assert "OUROBOROS_SUBAGENT_PROFILE" not in editor
    # Rendering, row limits and serialization are exercised by subagents_settings.test.js.
    assert "data-subagent-add" in editor


def test_every_list_editor_reveals_its_added_entry_through_the_shared_helper() -> None:
    """docs/DESIGN.md "List editors": a new entry is scrolled into view and takes
    the caret through ONE seam, `ui_helpers.revealNewRow` — a local
    scrollIntoView/focus pair in an add path is the class this pins closed
    (DEVELOPMENT.md § Design System). The class is every Settings list editor,
    not the panel the owner happened to report."""
    for name in ("subagents_settings.js", "mcp_settings.js"):
        source = _read(MODULES / name)
        assert re.search(r"import \{[^}]*\brevealNewRow\b[^}]*\} from './ui_helpers\.js'", source), name
        assert "revealNewRow(" in source, f"{name} never calls the shared reveal"
    for name in ("subagents_settings.js", "mcp_settings.js"):
        assert "scrollIntoView" not in _read(MODULES / name), f"{name} rolls its own reveal"


def test_a_fresh_subagent_row_invites_and_only_a_save_attempt_makes_it_red() -> None:
    """docs/DESIGN.md "List editors": the section-level line and the row-local
    tint appear only after the owner tried to save; Save and Finish say so
    through `noteSaveAttempt`, which judges the rows that existed then (a row
    added afterwards is fresh again), and `validate()` stays pure."""
    editor = _read(MODULES / "subagents_settings.js")
    primitives = _read(MODULES / "subagent_status_primitives.js")
    assert "noteSaveAttempt" in editor
    assert "validate: validationErrors," in editor
    assert "row._uiAttempted = true" in editor
    assert "Boolean(row._uiAttempted) && " in editor
    assert "row._uiAttempted && errors.length" in primitives
    assert "agentsStep?.noteSaveAttempt?.();" in _read(MODULES / "onboarding_wizard.js")


def test_the_review_pool_is_a_catalog_mark_and_the_route_primitives_stay_reviewer_free() -> None:
    """The lane editor is gone: a reviewer is a catalog row marked Reviewer, owned by
    the catalog editor, and the shared route primitives know nothing of review."""
    primitive = _read(MODULES / "route_editor_primitives.js")
    editor = _read(MODULES / "subagents_settings.js")
    assert not (MODULES / "reviewer_slots.js").exists()
    assert not (ROOT / "web" / "reviewer_slots.css").exists()
    assert "route_editor_primitives.js" in editor
    assert "credentialField: 'credential_profile_id'" in editor
    assert 'data-subagent-field="review_eligible"' in editor
    for lane_term in ("OUROBOROS_REVIEWER_SLOTS", "buildReviewerSlotsSetting", "review_eligible"):
        assert lane_term not in primitive, lane_term
        assert lane_term == "review_eligible" or lane_term not in editor, lane_term


def test_heavy_card_is_gone_but_provider_test_contract_and_controls_remain() -> None:
    ui = _read(MODULES / "settings_ui.js")
    assert "['Heavy'," not in ui
    assert "s-model-heavy" not in ui
    assert "OUROBOROS_MODEL_HEAVY" not in _read(MODULES / "settings.js")
    # Role labels and copy come from the shared setup contract, not a second
    # hand-maintained card table in Settings: a role's page draws the shared editor.
    assert "modelRolesHost(hostId)" in _read(MODULES / "model_roles.js")
    assert "slot.note" in _read(MODULES / "model_roles.js")
    # Every API key row carries its Test; the probe runs against that row's draft only.
    connections = _read(MODULES / "settings_connections.js")
    # Button presence belongs to the rendered page, regardless of which module
    # owns its markup: web/tests/provider_test.test.js exercises every key row.
    assert "apiClient.providerTest(body)" in connections
    assert "{ provider_id: card.kind, connection: names(card.kind).get(row), overrides }" in connections
    assert "providerTestResultIsCurrent" in connections


def test_onboarding_previews_and_commits_the_visible_owner_draft() -> None:
    client = _read(MODULES / "api_client.js")
    step = _read(MODULES / "onboarding_agents_step.js")
    wizard = _read(MODULES / "onboarding_wizard.js")
    assert "'/api/onboarding/subagents/preview'" in client
    assert "response?.available_subagents" in _read(MODULES / "subagents_settings.js")
    assert "refreshSubagentsPreview" in step
    assert "OUROBOROS_SUBAGENTS: catalogDraft()," in wizard
    assert "function catalogDraft() { return agentsStep?.availableSubagents || state.availableSubagents; }" in wizard
    assert "Heavy', trim(state.heavyModel)" not in wizard
    assert "OUROBOROS_MODEL_HEAVY" not in wizard


def test_preview_contract_and_task_only_agy_copy_are_explicit() -> None:
    from ouroboros.gateway.schema import contract_document

    schemas = contract_document()["schemas"]
    preview = schemas["OnboardingSubagentsPreviewResponse"]
    preview_fields = {"ok": "boolean", "available_subagents": "object", "diagnostics": "array"}
    assert set(preview_fields) <= set(preview["required"])
    assert {key: preview["properties"][key]["type"] for key in preview_fields} == preview_fields
    assert preview["properties"]["diagnostics"]["items"]["type"] == "object"

    types = _read(MODULES / "api_types.js")
    step = _read(MODULES / "onboarding_agents_step.js")
    harnesses = _read(MODULES / "harness_accounts.js")
    # The bootstrap families (agy included, task-only) live in the one shared list; the wizard
    # compiles its families from it and lets familyLabel resolve each product name.
    assert "export const BOOTSTRAP_HARNESSES = ['codex', 'claude', 'cursor', 'agy'];" in harnesses
    assert "AGENT_FAMILIES = BOOTSTRAP_HARNESSES.map((harness) => ({ harness }))" in step
    assert "familyLabel(family.harness" in step
    assert "{ harness: 'agy', label:" not in step
    assert "@typedef {Object} SubagentLastDelegation" in types
    status = schemas["ClaudexorStatusResponse"]
    assert status["properties"]["subagent_last_delegation"]["type"] == "object"
    assert "subagent_last_delegation" not in status.get("required", ())
    assert "snapshot?.subagent_last_delegation" in _read(MODULES / "subagent_status_primitives.js")


def test_generated_preview_is_background_and_whole_draft_clean_gated() -> None:
    editor = _read(MODULES / "subagents_settings.js")
    wizard = _read(MODULES / "onboarding_wizard.js")
    assert "void maybeRefreshGeneratedPreview({ force: true });" in editor
    assert "void agentsStep.refreshSubagentsPreview({ force: true });" in wizard
    assert "agentsStep?.invalidateGeneratedPreview();" in wizard


def test_status_refresh_and_active_task_copy_keep_the_frozen_semantics() -> None:
    editor = _read(MODULES / "subagents_settings.js")
    assert "await boundedStatusRefresh(store, { includeModels: false });" in editor


def test_effort_choice_mirrors_track_the_python_scale() -> None:
    """The JS effort lists are hand-maintained mirrors of config.EFFORT_SCALE;
    this guard makes the next tier addition fail loudly when a mirror is missed."""
    import re

    from ouroboros.config import EFFORT_SCALE

    primitives = _read(MODULES / "route_editor_primitives.js")
    expected = "export const EFFORT_CHOICES = [" + ", ".join(f"'{tier}'" for tier in EFFORT_SCALE) + "];"
    assert expected in primitives

    # The web's effort vocabulary (the composer's range, the card chip, the Behavior line).
    levels = _read(MODULES / "effort_levels.js")
    assert "export const EFFORT_SCALE = [" + ", ".join(f"'{tier}'" for tier in EFFORT_SCALE) + "];" in levels
    block = re.search(r"export const EFFORT_OPTIONS = \[(.*?)\];", levels, re.DOTALL)
    assert block, "EFFORT_OPTIONS block not found in effort_levels.js"
    values = re.findall(r"value: '([a-z]+)'", block.group(1))
    # `minimal` is deliberately not an owner-facing standing level (see EFFORT_OPTIONS).
    assert values == [tier for tier in EFFORT_SCALE if tier != "minimal"]
    labels = re.search(r"export const EFFORT_LABELS = Object\.freeze\(\{(.*?)\}\);", levels, re.DOTALL)
    assert labels, "EFFORT_LABELS block not found in effort_levels.js"
    assert re.findall(r"(\w+): '", labels.group(1)) == list(EFFORT_SCALE), "every runtime tier has a label"
    # The composer's Reset target and its pre-/api/state value are the server's shipped range.
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS
    shipped = {"min": "MIN", "recommended": "TASK", "max": "MAX"}
    assert ("export const EFFORT_RANGE_DEFAULT = Object.freeze({ " + ", ".join(
        f"{key}: '{SETTINGS_DEFAULTS['OUROBOROS_EFFORT_' + name]}'" for key, name in shipped.items()) + " });") in levels


def test_every_status_tone_the_card_emits_has_a_shared_rule_in_both_documents() -> None:
    # The emitted tone resolves in the one shared source actually loaded by both hosts.
    assert '.settings-inline-status[data-tone="neutral"]' in _read(ROOT / "web" / "ui.css")
    # The SPA links the selected /static tree; the wizard the core's builtin /onboarding/static.
    for document, prefix in (("index.html", "/static"), ("onboarding_template.html", "/onboarding/static")):
        assert f'href="{prefix}/ui.css"' in _read(ROOT / "web" / document), document


def test_the_per_row_switch_is_a_draft_in_setup_and_one_roster_write_in_settings() -> None:
    """docs/DESIGN.md §3 "Controls and editable choices" + "List editors": in setup the per-row owner switch is
    the shared `.ui-checkbox`, a draft its Finish writes; in Settings it is the shared `.ui-switch` and writes at
    once, but only as one entry of the roster through the row helper (`writeEntry`) and the checker's adapter:
    the module itself posts no settings. A switched-off card is never dimmed."""
    editor = _read(MODULES / "subagents_settings.js")
    # The Node consumers cover the markup and the written bodies (subagents_settings.test.js, agents_settings.test.js).
    # Keep the separate one-writer and stylesheet boundaries here.
    assert "saveSettings" not in editor and "fetch(" not in editor and "/api/settings" not in editor
    assert "await writeEntry(KEY, id, change," in editor
    assert "checker: (input) => saveAgentSettings(input, edit, dependencies)" in editor
    adapter = _read(MODULES / "agent_computer_field.js")
    assert "export function saveAgentSettings(" in adapter and "return saveCheckerSettings(settings," in adapter
    assert editor.count("writeEntry(") == 1, "every roster write of Settings takes the one path"
    # The card's switch is drawn once, in the sheet both documents load first, and never dimmed.
    shared = _read(ROOT / "web" / "ui.css")
    assert shared.count(".available-subagent-enable {") == 1
    assert "opacity" not in shared[shared.index(".available-subagent-enable {"):shared.index(".available-subagent-enable {") + 240]
    for shell in ("settings.css", "onboarding.css"):
        assert ".available-subagent-enable" not in _read(ROOT / "web" / shell), shell
