"""Isolated /api/state producer, wire assertions and a held helper with two possible rooms."""
import asyncio
import json
import types

import pytest
from starlette.requests import Request

from ouroboros import store_bindings, usage_store
from ouroboros.gateway import state as gateway_state
from ouroboros.projects_registry import bind_task_to_project, create_project
from ouroboros.task_results import write_task_result
from tests._budget_pause_exact_helpers import _install_queue

# The StateResponse fields /api/state answered before the publication (gateway/state.py at 1d88f843b).
STATE_FIELDS = {
    "uptime", "workers_alive", "workers_total", "pending_count", "running_count", "spent_usd", "budget_limit",
    "budget_pct", "branch", "sha", "evolution_enabled", "bg_consciousness_enabled", "state_quality",
    "evolution_cycle", "evolution_state", "bg_consciousness_state", "spent_calls", "supervisor_ready",
    "supervisor_error", "boot", "runtime_mode", "context_mode", "subagents_mode", "subagents_availability",
    "context_mode_auto_low", "effort_range", "safety_mode", "skills_repo_configured", "github_token_configured",
    "computers",
    "accounting", "projects", "project_messages_revision", "project_listable_count", "project_chat_ids",
    "main_visible_revision", "task_bindings", "task_bindings_revision", "task_bindings_unchanged", "active_direct_turns", "active_chat_activities",
    "active_chat_activities_complete", "current_questions", "current_questions_complete", "current_questions_gaps",
    "main_attention", "main_attention_complete", "main_attention_gaps", "works", "rooms", "work_summary",
    "works_complete", "works_gaps", "served_ui",
} | {"main_route", "processing_tiers", "main_chat", "model_routing", "media_recipients", "main_account", "panic_recovery", "panic_recovery_complete", "panic_recovery_reason"}


@pytest.fixture(name="serving")
def serving_gateway(tmp_path, monkeypatch):
    from ouroboros import config, utils
    from supervisor import queue as queue_mod
    from supervisor.active_activity import get_direct_activity_registry

    root = tmp_path / "data"
    (root / "state").mkdir(parents=True)
    (root / "logs").mkdir(parents=True)
    usage_store.migrate_from_journal(root)
    queue, _state, workers = _install_queue(root, monkeypatch)
    monkeypatch.setattr(config, "REPO_DIR", tmp_path / "no-checkout")
    monkeypatch.setattr(queue_mod, "get_evolution_status_snapshot", lambda **_kwargs: {})
    # The files this test writes are seconds old; the racy-stamp guard is about coarse clocks, not APFS.
    monkeypatch.setattr(utils, "_RACY_NS", 0)
    get_direct_activity_registry().clear()
    app = types.SimpleNamespace(state=types.SimpleNamespace(drive_root=root, app_start=0.0))
    yield types.SimpleNamespace(root=root, app=app, queue=queue, workers=workers)
    get_direct_activity_registry().clear()


def _request(app, query=b""):
    return Request({"type": "http", "method": "GET", "path": "/api/state", "headers": [], "query_string": query,
                    "scheme": "http", "server": ("test", 80), "client": ("test", 1), "app": app})


def _get(app, query=b""):
    return asyncio.run(gateway_state.api_state(_request(app, query)))


def _payload(response):
    def no_duplicates(pairs):
        keys = [key for key, _ in pairs]
        assert len(keys) == len(set(keys)), f"duplicate keys: {keys}"
        return dict(pairs)

    assert response.status_code == 200, response.body
    return json.loads(response.body, object_pairs_hook=no_duplicates)


def _chain(root, bound_to):
    """``atlas-root → atlas-middle (bound to ``bound_to``) → atlas-parent → atlas-helper``: Main work whose middle
    task the owner turned into a Project. The census re-homes ``atlas-helper`` from its root's room, skipping that."""
    names = ["atlas-root", "atlas-middle", "atlas-parent", "atlas-helper"]
    for index, task_id in enumerate(names):
        write_task_result(root, task_id, "running", chat_id=1, root_task_id="atlas-root",
                          parent_task_id=names[index - 1] if index else "",
                          delegation_role="subagent" if index else "root")
    if bound_to is not None:
        bind_task_to_project(root, "atlas-middle", bound_to["id"], origin={"absent": "system"})


def _held(gateway, task_id="atlas-helper", parent="atlas-parent"):
    """A helper held until its owner's Resume, as its queue row carries it."""
    helper = {"id": task_id, "chat_id": 1, "budget_drive_root": str(gateway.root), "parent_task_id": parent,
              "root_task_id": "atlas-root", "delegation_role": "subagent",
              "_budget_pause_hold": {"reason": "owner_restart_hold", "selected": False, "dispatchable": False}}
    gateway.pending.append(helper)
    return helper


def _nested(gateway, *, bound=True):
    """The live root leases the OUTER room; its held helper sits below a middle task bound to the NEARER room."""
    outer = create_project(gateway.root, "outer-room", name="Outer room")
    nearer = create_project(gateway.root, "nearer-room", name="Nearer room")
    _chain(gateway.root, nearer if bound else None)
    bind_task_to_project(gateway.root, "atlas-root", outer["id"], origin={"absent": "system"})
    root = {"id": "atlas-root", "root_task_id": "atlas-root", "chat_id": outer["chat_id"], "project_id": outer["id"],
            "budget_drive_root": str(gateway.root), "_attempt": 3}
    gateway.running["atlas-root"] = {"task": root, "attempt": 3, "started_at": 1.0}
    _held(gateway)
    return outer, nearer


def fail_actor_selection(monkeypatch, task_id):
    """Refuse the batch naming this actor. The legacy map still reads successfully."""
    select = store_bindings.slim_rows_in

    def unavailable(txn, keys):
        if task_id in keys:
            raise OSError("Actor addresses temporarily unavailable")
        return select(txn, keys)

    monkeypatch.setattr(store_bindings, "slim_rows_in", unavailable)
