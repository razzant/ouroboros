"""Shared owner context and local HTTP surface for schedule source tests."""

from ouroboros.tools.registry import ToolContext


def _owner_root(tmp_path, metadata=None):
    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data", task_id="root-1",
                      task_metadata={"root_task_id": "root-1", "delegation_role": "root", **(metadata or {})},
                      task_contract={"objective": "x", "delegation_role": "root"})
    (tmp_path / "repo").mkdir(exist_ok=True)
    (tmp_path / "data").mkdir(exist_ok=True)
    return ctx


def _gateway(tmp_path):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.schedules import (
        api_schedules_action, api_schedules_delete, api_schedules_list, api_schedules_upsert,
    )

    app = Starlette(routes=[
        Route("/api/schedules", endpoint=api_schedules_list, methods=["GET"]),
        Route("/api/schedules", endpoint=api_schedules_upsert, methods=["POST"]),
        Route("/api/schedules/{schedule_id}/action", endpoint=api_schedules_action, methods=["POST"]),
        Route("/api/schedules/{schedule_id}", endpoint=api_schedules_delete, methods=["DELETE"]),
    ])
    app.state.drive_root = tmp_path
    return TestClient(app)
