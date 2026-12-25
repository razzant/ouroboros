"""The real capture and download doors shared by Wrap up tests."""
from types import SimpleNamespace

from ouroboros.cancel_intents import SCOPE_CASCADE, STOP_POLICY_FINALIZE, request_cancel
from ouroboros.task_results import load_task_result
from supervisor import owner_stop


def _capture(root, task_id, stop=()):
    owner_stop._child_result_projection(SimpleNamespace(DRIVE_ROOT=root), task_id, stop=stop)
    return (load_task_result(root, task_id) or {}).get("delegate_terminal_reconciliation") or {}


def _wrap_up(root, task_id="parent1"):
    intent = request_cancel(root, task_id, scope=SCOPE_CASCADE, requested_stop_policy=STOP_POLICY_FINALIZE)
    return intent, (task_id, intent["request_id"])


def _client(root):
    """The real detail and artifact routes, backed by this test's own data."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.tasks import api_task_artifact, api_task_get

    (root / "state").mkdir(parents=True, exist_ok=True)
    (root / "state" / "queue_snapshot.json").write_text('{"pending": [], "running": []}', encoding="utf-8")
    app = Starlette(routes=[
        Route("/api/tasks/{task_id}", endpoint=api_task_get, methods=["GET"]),
        Route("/api/tasks/{task_id}/artifacts/{name}", endpoint=api_task_artifact, methods=["GET", "HEAD"]),
    ])
    app.state.drive_root = root
    return TestClient(app)


def _download(client, task_id="parent1", **kwargs):
    """The owner's door: the task detail's ``wrap_up_document``, addressed as ``taskWrapUpDocumentUrl`` builds it."""
    saved = client.get(f"/api/tasks/{task_id}").json()["wrap_up_document"]
    return saved, client.get(f"/api/tasks/{task_id}/artifacts/{saved['name']}",
                             params={"wrap_up": saved["request_id"]}, **kwargs)
