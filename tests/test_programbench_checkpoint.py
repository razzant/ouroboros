"""A transient task lookup cannot authorize a second submit or a workspace reset."""
import io
import json
from urllib.error import HTTPError

import pytest

from devtools.benchmarks.programbench import programbench_adapter as adapter
from devtools.benchmarks.programbench import run_programbench_e2e as e2e


def test_unconfirmed_admission_survives_a_missing_lookup_then_reattaches(tmp_path, monkeypatch):
    calls, actions = [], []
    instance = {"instance_id": "trial", "image_name": "test"}
    cfg = e2e.InstanceRunConfig(tmp_path, "http://unused", 1, "1", "1g", [], False, True, False)
    checkpoint = tmp_path / "trial" / e2e.TASK_CHECKPOINT_BASENAME

    def respond(request, **_kw):
        calls.append((request.method, request.selector))
        if request.method == "POST":
            payload = b'{"task_id":"prior","status":"unconfirmed","error":"settlement unknown"}'
            raise HTTPError(request.full_url, 503, "unconfirmed", {}, io.BytesIO(payload))
        if len(calls) == 2:
            raise HTTPError(request.full_url, 404, "not found", {}, io.BytesIO())
        return io.BytesIO(b'{"task_id":"prior","status":"completed"}')

    monkeypatch.setattr(adapter.urllib.request, "urlopen", respond)
    monkeypatch.setattr(e2e, "build_ouroboros_task_body", lambda **_kw: {})
    for name in ("seed_workspace_from_image", "start_cleanroom_container",
                 "stop_cleanroom_container", "create_submission_tarball"):
        monkeypatch.setattr(e2e, name, lambda *_a, action=name, **_kw: actions.append(action))

    for _ in range(2):
        row = e2e._process_instance(instance, cfg)
        assert row["status"] == "failed" and not row["prediction_written"]
        assert row["reason_code"] == "admission_unconfirmed_reattachable"
        assert row["details"]["container_left_running"]
        saved = json.loads(checkpoint.read_text())
        assert (saved["task_id"], saved["status"]) == ("prior", "unconfirmed")
        assert actions == ["seed_workspace_from_image", "start_cleanroom_container"]

    row = e2e._process_instance(instance, cfg)
    assert row["status"] == "completed" and row["details"]["harness"]["reattached_task_id"] == "prior"
    assert calls[0] == ("POST", "/api/tasks") and len(calls) >= 3
    assert set(calls[1:]) == {("GET", "/api/tasks/prior")}
    assert actions[2:] == ["create_submission_tarball", "stop_cleanroom_container"]


@pytest.mark.parametrize("code, payload", [
    (409, b'{"status":"unconfirmed","task_id":"prior"}'),
    (503, b'{"status":"rejected","task_id":"prior"}'),
    (503, b'{"status":"unconfirmed","task_id":" "}'),
    (503, b'{"status":"unconfirmed","task_id":42}'),
    (503, b'{"status":"unconfirmed"}'),
    (503, b'unavailable'),
])
def test_other_create_errors_leave_no_checkpoint(tmp_path, monkeypatch, code, payload):
    def fail(request, **_kw):
        raise HTTPError(request.full_url, code, "unavailable", {}, io.BytesIO(payload))

    monkeypatch.setattr(adapter.urllib.request, "urlopen", fail)
    checkpoint = tmp_path / "checkpoint.json"
    with pytest.raises(RuntimeError, match=f"POST /api/tasks failed .{code}"):
        adapter.submit_and_wait("http://unused", {}, checkpoint_path=checkpoint)
    assert not checkpoint.exists()


@pytest.mark.parametrize("method, path", [("GET", "/api/tasks/prior"), ("POST", "/api/tasks/prior/cancel")])
def test_503_outside_creation_remains_an_http_error(monkeypatch, method, path):
    def fail(request, **_kw):
        payload = b'{"task_id":"prior","status":"unconfirmed"}'
        raise HTTPError(request.full_url, 503, "unavailable", {}, io.BytesIO(payload))

    monkeypatch.setattr(adapter.urllib.request, "urlopen", fail)
    with pytest.raises(RuntimeError, match=f"{method} {path} failed .503"):
        adapter.ouroboros_api_request("http://unused", method, path)


@pytest.mark.parametrize("status", ["unconfirmed", "submitted"])
def test_redo_treats_a_missing_task_as_absent_only_after_confirmed_admission(tmp_path, monkeypatch, status):
    cfg = e2e.InstanceRunConfig(tmp_path, "http://unused", 1, "1", "1g", [], False, True, True)
    checkpoint = tmp_path / e2e.TASK_CHECKPOINT_BASENAME
    checkpoint.write_text(json.dumps({"task_id": "prior", "status": status}))

    def missing(_url, method, path, **_kw):
        assert (method, path) == ("GET", "/api/tasks/prior")
        raise adapter.TaskNotFound("missing")

    monkeypatch.setattr(e2e, "ouroboros_api_request", missing)
    if status == "unconfirmed":
        with pytest.raises(RuntimeError):
            e2e._start_over(tmp_path, cfg)
        assert checkpoint.exists()
    else:
        e2e._start_over(tmp_path, cfg)
        assert not checkpoint.exists()


def unavailable(url, method, path, *_args, **_kwargs):
    assert method == "GET" and path == "/api/tasks/prior"
    try:
        raise HTTPError(url, 503, "try later", {}, None)
    except HTTPError as exc:
        raise RuntimeError("synthetic server unavailable") from exc


def test_initial_lookup_failure_preserves_the_cleanroom(tmp_path, monkeypatch):
    instance = tmp_path / "trial"
    work = instance / "workspace"
    work.mkdir(parents=True)
    answer = work / "source.txt"
    answer.write_text("still here", encoding="utf-8")
    checkpoint = instance / e2e.TASK_CHECKPOINT_BASENAME
    checkpoint.write_text(json.dumps({"task_id": "prior"}), encoding="utf-8")
    monkeypatch.setattr(e2e, "ouroboros_api_request", unavailable)
    for name in ("pull_cleanroom_image", "seed_workspace_from_image", "start_cleanroom_container",
                 "submit_and_wait", "stop_cleanroom_container", "create_submission_tarball"):
        monkeypatch.setattr(e2e, name, lambda *_a, **_kw: pytest.fail("cleanroom must stay intact"))

    cfg = e2e.InstanceRunConfig(tmp_path, "http://unused", 1, "1", "1g", [], False, False, False)
    row = e2e._process_instance({"instance_id": "trial", "image_name": "test"}, cfg)
    assert row["status"] == "failed"
    assert row["reason_code"] == "client_poll_error_reattachable"
    assert answer.read_text(encoding="utf-8") == "still here"
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["task_id"] == "prior"


def test_pollers_do_not_submit_again_after_an_unavailable_checkpoint_lookup(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text('{"task_id": "prior"}', encoding="utf-8")
    monkeypatch.setattr(adapter, "ouroboros_api_request", unavailable)
    with pytest.raises(RuntimeError, match="unavailable"):
        adapter.submit_and_wait("http://unused", {}, checkpoint_path=checkpoint)
    assert json.loads(checkpoint.read_text(encoding="utf-8"))["task_id"] == "prior"


def test_distinct_run_folders_never_use_the_same_cleanroom_name(tmp_path, monkeypatch):
    names = []
    monkeypatch.setattr(e2e, "seed_workspace_from_image", lambda *_a: {})
    monkeypatch.setattr(e2e, "start_cleanroom_container", lambda name, *_a, **_kw: names.append(name) or {})
    monkeypatch.setattr(e2e, "stop_cleanroom_container", lambda _name: None)
    monkeypatch.setattr(e2e, "build_ouroboros_task_body", lambda **_kw: {"disabled_tools": []})
    for run in ("first", "second", "first"):
        cfg = e2e.InstanceRunConfig(tmp_path / run, "http://unused", 1, "1", "1g", [], True, True, False)
        assert e2e._process_instance({"instance_id": "trial", "image_name": "test"}, cfg)["status"] == "completed"
    assert names[0] == names[2] and names[0] != names[1]
