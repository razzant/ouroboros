from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest

from ouroboros import light_text, project_naming
from ouroboros.task_results import STATUS_RUNNING, write_task_result
from ouroboros.usage_accounting import UsageScope, current_usage_scope, usage_scope


class _ScopedNamingClient:
    def __init__(self, captured):
        self.captured = captured

    def chat(self, **_kwargs):
        self.captured.append(current_usage_scope())
        return {"content": "Scoped title"}, {"cost": 0.25}


def test_project_namer_reconstructs_persisted_budget_scope_without_double_increment(
    tmp_path,
    monkeypatch,
):
    budget_root = tmp_path / "budget-root"
    budget_root.mkdir()
    write_task_result(
        tmp_path,
        "task-1",
        STATUS_RUNNING,
        root_task_id="root-1",
        parent_task_id="parent-1",
        budget_drive_root=str(budget_root),
    )
    monkeypatch.setenv("TOTAL_BUDGET", "9")
    monkeypatch.setenv("OUROBOROS_PER_TASK_COST_USD", "3")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "openai/test-light")
    captured = []

    with patch("supervisor.state.update_budget_from_usage") as legacy_increment:
        title = project_naming.llm_project_name(
            "Build the thing",
            use_local=True,
            llm_client=_ScopedNamingClient(captured),
            drive_root=tmp_path,
            task_id="task-1",
        )

    assert title == "Scoped title"
    legacy_increment.assert_not_called()
    scope = captured[0]
    assert scope.drive_root == str(budget_root)
    assert scope.task_id == "task-1"
    assert scope.root_task_id == "root-1"
    assert scope.parent_task_id == "parent-1"
    assert scope.category == "project_naming"
    assert scope.source == "project_naming"
    assert scope.global_limit_usd is None  # no copy of the total budget: its reservation reads the live one
    assert scope.root_limit_usd == 3


def test_async_project_namer_preserves_active_tree_scope_across_to_thread(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", "openai/test-light")
    captured = []
    active = UsageScope(
        drive_root=tmp_path,
        task_id="active-task",
        root_task_id="active-root",
        parent_task_id="active-parent",
        category="task",
        source="agent.task",
        global_limit_usd=0.0,
        root_limit_usd=0.0,
    )

    with patch("supervisor.state.update_budget_from_usage") as legacy_increment:
        with usage_scope(active):
            title = asyncio.run(project_naming.llm_project_name_async(
                "Build the async thing",
                timeout_sec=2,
                use_local=True,
                llm_client=_ScopedNamingClient(captured),
                drive_root=tmp_path,
                task_id="ignored-because-active",
            ))

    assert title == "Scoped title"
    legacy_increment.assert_not_called()
    scope = captured[0]
    assert scope.task_id == "active-task"
    assert scope.root_task_id == "active-root"
    assert scope.parent_task_id == "active-parent"
    assert scope.category == "project_naming"
    assert scope.source == "project_naming"
    # Explicit zero rails must survive the category/source replacement.
    assert scope.global_limit_usd == 0.0
    assert scope.root_limit_usd == 0.0


def _reach_one_dollar(root):
    """$1 known on ROOT's ledger: the $1 total budget the test sets is reached."""
    from ouroboros import usage_accounting as ua, usage_store

    (root / "state").mkdir(parents=True, exist_ok=True)
    usage_store.migrate_from_journal(root)
    spent = ua.reserve_attempt(ua.AttemptRequest(model="openai/gpt-5.2", provider="openai", reservation_usd=1.0,
                                                 drive_root=root, task_id="spender", root_task_id="spender",
                                                 source="test", global_limit_usd=1.0))
    ua.mark_dispatched(spent)
    ua.settle_attempt(spent, {}, cost_usd=1.0, cost_final=True)


@pytest.mark.parametrize("cap", [None, 3.0])
def test_a_review_scope_passes_a_callers_own_cap_through_and_copies_none(tmp_path, cap):
    """A review scope keeps a cap its caller bound, with that cap's source and revision, and adds none of its own:
    without one, its reservations resolve the live total budget."""
    from ouroboros import review_substrate
    from ouroboros.usage_accounting import UsageScope

    caller = UsageScope(drive_root=tmp_path, task_id="t", global_limit_usd=cap,
                        global_limit_source="caller" if cap else "", global_limit_revision="r-1" if cap else None)
    with usage_scope(caller):
        scope = review_substrate.build_review_usage_scope(None, drive_root=tmp_path, task_id="t", surface="plan")
    assert (scope.global_limit_usd, scope.global_limit_source, scope.global_limit_revision) == (
        (3.0, "caller", "r-1") if cap else (None, "", None))


@pytest.mark.parametrize("surface", ["naming", "translation", "review"])
def test_a_surface_scope_reserves_against_the_live_total_budget(tmp_path, monkeypatch, surface):
    """A naming, translation or review scope carries no copy of the total budget: one built while the limit is
    reached admits a paid call once the owner raises the limit, and refuses one again once it is lowered."""
    from ouroboros import review_substrate, ui_translation
    from ouroboros import usage_accounting as ua

    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", tmp_path / "settings.json")  # none saved: the env answers
    monkeypatch.setenv("TOTAL_BUDGET", "1")
    _reach_one_dollar(tmp_path)
    scope = {"naming": lambda: light_text.light_usage_scope(tmp_path, "naming-task", "project_naming"),
             "translation": lambda: ui_translation._usage_scope(tmp_path),
             "review": lambda: review_substrate.build_review_usage_scope(None, drive_root=tmp_path,
                                                                       task_id="review-task", surface="plan"),
             }[surface]()
    assert scope.global_limit_usd is None
    paid = ua.AttemptRequest(model="openai/gpt-5.2", provider="openai", reservation_usd=0.5)
    monkeypatch.setenv("TOTAL_BUDGET", "10")  # the owner raises it
    with usage_scope(scope):
        ua.release_attempt(ua.reserve_attempt(paid))
    monkeypatch.setenv("TOTAL_BUDGET", "1")  # and lowers it again
    with usage_scope(scope), pytest.raises(ua.BudgetExceeded):
        ua.reserve_attempt(paid)
