"""Synthesis sees task observations without mistaking tool success for receipt."""

from tests import _dialogue as dialogue_test

import hashlib
import json
from types import SimpleNamespace
from pathlib import Path

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import agent_task_pipeline as pipeline
from ouroboros.artifacts import task_artifact_dir_path, store_task_artifact_bytes
from ouroboros.gateway.tasks import api_task_artifact
from ouroboros.headless import copy_child_task_result
from ouroboros.projects_registry import bind_task_to_project, create_project
from ouroboros.task_finalization import build_completion_observations, build_sealed_final_package, sealed_final_prompt_section
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.task_status import load_effective_task_result
from tests._store_shared import remove_store_tree


def _trace():
    return {"tool_calls": [{"tool": "send_photo", "tool_call_id": "photo1", "status": "ok",
                            "result": "OK: photo sent to owner chat."}] + [
        {"tool": "send_user_message", "tool_call_id": f"message{i}", "status": "ok",
         "result": f"queued message {i}"} for i in range(40)], "reasoning_notes": []}


@pytest.mark.parametrize(("user_file", "mode"), [
    (False, "root"),
    (False, "child"),
    (True, "project"),
    (True, "project_child"),
])
def test_sealed_observations_survive_copyback_and_recovery_without_global_attribution(tmp_path, monkeypatch, mode, user_file):
    source_root = tmp_path / "execution"
    canonical = tmp_path / "canonical" if "child" in mode else source_root
    source_root.mkdir()
    canonical.mkdir(exist_ok=True)
    if "project" in mode:
        create_project(canonical, "viewer-project")
        bind_task_to_project(canonical, "observation", "viewer-project", origin={"absent": "system"})
    if source_root != canonical:
        write_task_result(canonical, "observation", "running", child_drive_root=str(source_root))
    if user_file:
        store_task_artifact_bytes(source_root, "observation", "answer.txt", b"genuine result", kind="user_file")
    seen = []
    def related_skills(root, trace, root_task_id, **kwargs):
        seen.append((root, root_task_id))
        kwargs["history_coverage"].update(complete=True)
        return [{"name": "viewer", "enabled": True, "ready": True, "blockers": []}]
    monkeypatch.setattr("ouroboros.skill_readiness.acceptance_skill_lifecycle", related_skills)
    env = SimpleNamespace(drive_root=source_root, repo_dir=source_root)
    task = {"id": "observation", "root_task_id": "observation", "type": "task",
            "text": "Show the completed viewer."}
    if source_root != canonical:
        task["budget_drive_root"] = str(canonical)
    pipeline._store_task_result(env, task, "", {"rounds": 4, "cost": 0}, _trace())
    stored = load_task_result(source_root, "observation")
    observations = stored["completion_observations"]
    assert seen == [(str(canonical) if source_root != canonical else canonical, "observation")]
    assert observations["delivery_counts"]["send_photo"] == {"calls": 1, "reported_ok": 1, "status_unknown": 0}
    assert observations["delivery_counts"]["send_user_message"]["calls"] == 40
    assert observations["delivery_results_omitted"] == 39
    assert any(row["tool"] == "send_photo" for row in observations["delivery_results"])
    assert observations["delivery_receipt_coverage"] == "not_observed_by_tool_trace"
    assert "not action attribution" in observations["skill_state_scope"]
    from tests._source_store_helpers import read_retained_source_bytes, retained_source_exists

    ref = observations["source_ref"]
    raw = read_retained_source_bytes(canonical, "observation", ref)
    assert hashlib.sha256(raw).hexdigest() == ref["sha256"]
    assert len(json.loads(raw)["delivery_results"]) == 41
    expected = "ready" if user_file else "not_applicable"
    assert stored["artifact_bundle"]["status"] == expected
    assert [row["name"] for row in stored["artifacts"]] == (["answer.txt"] if user_file else [])
    def download():
        app = Starlette(routes=[Route("/api/tasks/{task_id}/artifacts/{name}", api_task_artifact)])
        app.state.drive_root = canonical
        with TestClient(app) as client:
            response = client.get(f"/api/tasks/observation/artifacts/{Path(ref['path']).name}",
                                  params={"source": ref["path"]})
            assert response.status_code == 200 and response.content == raw
    download()  # canonical custody exists before any child artifact copy-back
    if source_root != canonical:
        assert not retained_source_exists(source_root, "observation", ref)
        copied = copy_child_task_result(canonical, {"id": "observation", "drive_root": str(source_root)})
        remove_store_tree(source_root)
    else:
        copied = stored
    assert read_retained_source_bytes(canonical, "observation", ref) == raw
    for materialize in (False, True):
        effective = load_effective_task_result(canonical, "observation", materialize_artifacts=materialize)
        assert effective["artifact_bundle"]["status"] == expected
        assert effective["outcome_axes"]["artifacts"]["status"] == expected
    download()
    if user_file:
        assert (task_artifact_dir_path(canonical, "observation") / "answer.txt").read_bytes() == b"genuine result"
    # Recovery uses the stored observations, without replaying an absent trace.
    sealed = build_sealed_final_package(copied, "")
    assert sealed["completion_observations"] == observations
    assert not any(row["name"] == ref["path"] for row in sealed["artifact_manifest"])
    prompt = sealed_final_prompt_section(sealed)
    assert "send_photo" in prompt and "photo sent to owner chat" in prompt
    assert "not a chat receipt" in prompt
    assert "not evidence that no action occurred" in prompt
    assert "viewer" in prompt and '"ready": true' in prompt
    assert "does not attribute an owner's click" in prompt


@pytest.mark.parametrize("failure", [OSError, ValueError, TimeoutError])
def test_full_source_failure_is_disclosed_without_inventing_a_ref(tmp_path, monkeypatch, failure):
    monkeypatch.setattr("ouroboros.skill_readiness.acceptance_skill_lifecycle", lambda *_a, **_k: [])
    def fail(*args, **kwargs):
        raise failure("source unavailable")
    monkeypatch.setattr("ouroboros.artifacts.store_actor_source_bytes", fail)
    trace = {"tool_calls": [{"tool": "send_photo", "status": "error", "is_error": True,
                             "result_partial": True, "result": "submission incomplete"}]}
    result = build_completion_observations(tmp_path, {"id": "partial"}, trace)
    assert result["source_status"] == "unavailable" and "source_ref" not in result
    assert result["delivery_results"][0]["result_partial"] is True
    assert result["delivery_results"][0]["is_error"] is True
    assert result["delivery_counts"]["send_photo"]["reported_ok"] == 0


def test_container_write_the_volume_refuses_is_an_os_error_and_degrades_the_completion_source(tmp_path, monkeypatch):
    import sqlite3

    from ouroboros import artifacts
    from ouroboros import task_source_store as tss

    monkeypatch.setattr("ouroboros.skill_readiness.acceptance_skill_lifecycle", lambda *_a, **_k: [])
    first = b'{"kept": "' + b"a" * 2000 + b'"}'
    kept = artifacts.store_actor_source_bytes(tmp_path, "full", category="context_checkpoints", source_id="kept",
                                              data=first, extension="json")
    opened = tss._open_verified_rw

    def full_volume(*args, **kwargs):
        conn = opened(*args, **kwargs)
        if conn is not None:  # the container may not grow by one page: SQLite answers SQLITE_FULL, as on a full disk
            conn.execute(f"PRAGMA max_page_count = {conn.execute('PRAGMA page_count').fetchone()[0]}")
        return conn

    monkeypatch.setattr(tss, "_open_verified_rw", full_volume)
    big = ",".join(hashlib.sha256(str(i).encode()).hexdigest() for i in range(4000)).encode()
    with pytest.raises(OSError) as refused:
        artifacts.store_actor_source_bytes(tmp_path, "full", category="context_checkpoints", source_id="big",
                                           data=big, extension="json")
    assert isinstance(refused.value.__cause__, sqlite3.OperationalError)
    from ouroboros.delivery_facts import DISPLACED_ANSWER_KEY

    trace = {"tool_calls": [], DISPLACED_ANSWER_KEY: [big.decode()]}
    result = build_completion_observations(tmp_path, {"id": "full"}, trace, final_text="short final")
    assert result["source_status"] == "unavailable" and "source_ref" not in result
    monkeypatch.setattr(tss, "_open_verified_rw", opened)
    again = artifacts.store_actor_source_bytes(tmp_path, "full", category="context_checkpoints", source_id="big",
                                               data=big, extension="json")
    assert artifacts.read_actor_source_bytes(tmp_path, "full", again) == big
    assert artifacts.read_actor_source_bytes(tmp_path, "full", kept) == first


def test_empty_and_legacy_observations_remain_unknown_without_an_extra_artifact(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.skill_readiness.acceptance_skill_lifecycle", lambda *_a, **_k: [])
    empty = build_completion_observations(tmp_path, {"id": "empty"}, {"tool_calls": []})
    assert empty["trace_available"] is True and empty["delivery_counts"] == {}
    assert "source_ref" not in empty
    assert not task_artifact_dir_path(tmp_path, "empty").exists()
    legacy = sealed_final_prompt_section(build_sealed_final_package({}, ""))
    assert '"status": "unavailable"' in legacy
    assert "not evidence that no action occurred" in legacy


def test_sealed_prompt_carries_byte_names_through_a_utf8_request_and_ordinary_names_unchanged():
    """A POSIX byte name in the manifest or an observation reaches the synthesis prompt as an exact JSON
    escape, so the provider request encodes; the sealed package keeps what was stored."""
    import httpx

    name = b"report-\xff.txt".decode("utf-8", "surrogateescape")
    literal, ordinary = r"report-\udcff.txt", "отчёт 雪.txt"

    def sealed_for(names):
        observations = {"trace_available": True, "delivery_results": [
            {"tool": "send_file", "status": "error", "result": f"Not delivered: {item}"} for item in names]}
        row = {"artifacts": [{"name": item, "size": 3, "status": "ready"} for item in names],
               "completion_observations": observations}
        sealed = build_sealed_final_package(row, "Done.")
        assert [item["name"] for item in sealed["artifact_manifest"]] == names
        assert sealed["completion_observations"] == observations
        return sealed, sealed_final_prompt_section(sealed)

    sealed, prompt = sealed_for([name, literal, ordinary])
    # The strict UTF-8 JSON body a provider client builds from the prompt.
    httpx.Request("POST", "https://provider.invalid/v1/chat/completions",
                  json={"messages": [{"role": "user", "content": prompt}]})
    manifest, observed = prompt.split("Artifact store manifest (task_results/artifacts/<task_id>/):\n", 1)[1].split(
        "\nTask completion observations:\n", 1)
    assert manifest == f'- "report-\\udcff.txt" (3 bytes)\n- {literal} (3 bytes)\n- {ordinary} (3 bytes)'
    assert json.loads(manifest.splitlines()[0][2:-10]).encode("utf-8", "surrogateescape") == b"report-\xff.txt"
    assert json.loads(observed) == sealed["completion_observations"]

    # Without a byte name the section is the text it always was.
    sealed, prompt = sealed_for([literal, ordinary])
    assert prompt.endswith(
        f"- {literal} (3 bytes)\n- {ordinary} (3 bytes)\nTask completion observations:\n"
        + json.dumps(sealed["completion_observations"], ensure_ascii=False, default=str) + "\n\n")


def test_facts_row_buys_no_packet_and_persists_no_narrative(tmp_path, monkeypatch):
    """Owner decision 2=A: the paid task narrative is gone. The host facts row
    keeps the exact tool census for history with empty text, custodies no
    model prompt, and leaves no continuation narrative on the result."""
    from ouroboros.observability import OBSERVABILITY_DIR

    monkeypatch.setattr("ouroboros.skill_readiness.acceptance_skill_lifecycle", lambda *_a, **_k: [])
    monkeypatch.setattr("ouroboros.llm_observability.chat_observed",
                        lambda *_a, **_k: pytest.fail("the facts row buys no model call"))
    task = {"id": "summary", "root_task_id": "summary", "chat_id": 1, "type": "task", "text": "show it"}
    env = SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path)
    pipeline._store_task_result(env, task, "Photo sent.", {"rounds": 4, "cost": 0}, _trace())
    pipeline._record_task_facts(env, task, {"rounds": 4, "cost": 0}, _trace(), tmp_path / "logs")
    [row] = dialogue_test.log_rows(tmp_path / "logs" / "chat.jsonl")
    assert row["summary_kind"] == "host_task_facts" and row["text"] == ""
    assert row["tool_calls"] == 41 and row["tool_errors"] == 0 and row["routing_tool_calls"] == 0
    assert row["tool_call_counts"] == {"send_photo": 1, "send_user_message": 40}
    assert "continuation_narrative" not in load_task_result(tmp_path, "summary")
    calls_root = tmp_path / OBSERVABILITY_DIR / "calls"
    manifests = [json.loads(path.read_text(encoding="utf-8")) for path in calls_root.glob("*/*.json")]
    assert [row for row in manifests if row.get("call_type") == "task_summary"] == []
