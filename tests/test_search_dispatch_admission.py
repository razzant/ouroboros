"""Ordinary web_search still follows the enclosing task's resource and Presence policy."""
from dataclasses import replace
import json

import pytest

from ouroboros.presence_authority import PresenceToolGrant, presence_ceiling_payload
from ouroboros.task_results import write_task_result
from tests._extension_loader_shared import _clear_loader_state  # noqa: F401 (autouse loader isolation)
from tests._presence_authority_fixtures import _ceiling
from tests.test_search_sources import ADAPTER, BOTH, ELSEWHERE, FOUND, OWN_TOOL
from tests.test_search_sources import stand as stand


@BOTH
def test_presence_web_search_grant_carries_only_the_selected_source(stand, isolated):
    assert stand.install(isolated=isolated, extra="tools:\n- name: web_search_provider\n  effect: read\n") is None
    stand.confirm()
    admitted = replace(_ceiling(), tool_grants=(PresenceToolGrant("web_search"),))
    registry = stand.tools(task_contract={"capability_ceiling": presence_ceiling_payload(admitted)})
    assert "web_search" in registry.available_tools() and ADAPTER not in registry.available_tools()
    args = {"query": json.dumps(FOUND)}
    for name in (ADAPTER, OWN_TOOL):
        outcome = registry.execute_result(name, args)
        assert "PRESENCE_CAPABILITY_BLOCKED" in outcome.text and not outcome.meta.get("physical_dispatch")
    assert not stand.sent
    outcome, answer = stand.search(registry, **FOUND)
    assert outcome.status == "ok" and answer["status"] == "ok" and len(stand.sent) == 1

    registry._ctx.task_contract = {"capability_ceiling": presence_ceiling_payload(replace(admitted, tool_grants=()))}
    outcome, _ = stand.search(registry, **FOUND)
    assert "PRESENCE_CAPABILITY_BLOCKED" in outcome.text and len(stand.sent) == 1
    for resource in ("web", "network"):
        registry._ctx.task_contract = {"capability_ceiling": presence_ceiling_payload(admitted),
                                      "allowed_resources": {resource: False}}
        outcome, _ = stand.search(registry, **FOUND)
        assert outcome.code == "RESOURCE_CONSTRAINT_BLOCKED" and len(stand.sent) == 1


@BOTH
@pytest.mark.parametrize("catch_and_restore", [False, True], ids=["raises", "caught_and_restored"])
def test_a_settings_change_keeps_the_adapters_already_latched_stop(stand, isolated, catch_and_restore):
    assert stand.install(isolated=isolated) is None
    stand.confirm()
    write_task_result(stand.root, "root", "running", root_task_id="root")
    registry = stand.tools(task_id="root", task_lifecycle_bound=True)
    result, _ = stand.search(registry, stop="root", save={"FINDER_URL": ELSEWHERE},
                             catch_and_restore=catch_and_restore, **FOUND)
    assert (result.status, result.code) == ("error", "EXTENSION_ERROR"), result.text
    assert {**stand.record, "refused_step": True, "operation_outcome": "unknown",
            "settings_changed": True}.items() <= result.meta.items()
    assert result.meta["control_reason"] and len(stand.sent) == stand.entered == 1
