"""What `ouroboros run` tells a person about the task it sent: its number when the command stops first, the files that did
not go with it, and the answer as soon as there is one. The requests, their JSON and the refusals are the real client's."""
import json
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import cli
from tests._task_file_http import use_cli_http

LOOK = ("The task may be running. Look before you send it again: ouroboros tasks show t1\n"
        "To stop it: ouroboros tasks cancel t1\n")


@pytest.fixture
def run(monkeypatch):
    """Run the command against a server whose two answers the test gives: to the start, and to each look at the task."""
    def call(*words, start=(200, {"ok": True, "task_id": "t1"}), look=(200, {"status": "completed", "result": "Done."})):
        async def answer(request):
            status, body = start if request.url.path == "/api/tasks" else look
            return JSONResponse(body(await request.json()) if callable(body) else body, status_code=status)

        app = Starlette(routes=[Route("/api/tasks", answer, methods=["POST"]), Route("/api/tasks/t1", answer),
                                Route("/api/tasks/t1/events", answer, methods=["POST"])])
        with TestClient(app) as http:
            client, _ = use_cli_http(monkeypatch, http)
            monkeypatch.setattr(cli, "_client", lambda *a, **kw: client)
            return cli.main(["run", *words, "hello"])
    return call


def test_a_start_the_server_could_not_confirm_names_its_task(run, capsys, monkeypatch):
    # The answer of gateway/tasks.py to an admission whose saving is not known: the task may well be at work.
    unsure = {"task_id": "t1", "status": "unconfirmed", "error": "Task admission persistence is unconfirmed."}
    said = "error: HTTP 503: Task admission persistence is unconfirmed.\n" + LOOK
    assert run(start=(503, unsure)) == 2
    assert capsys.readouterr().err == said
    # A run with a folder or a file goes through the second client, the one of this installation's own server.
    from ouroboros import cli_local_http

    monkeypatch.setattr(cli, "_client", lambda *a, **kw: SimpleNamespace(
        request=lambda *a, **kw: cli_local_http._decode(503, json.dumps(unsure), "http://127.0.0.1:8765")))
    assert cli.main(["run", "hello"]) == 2
    assert capsys.readouterr().err == said


@pytest.mark.parametrize("words", [["--no-stream"], ["--quiet"]])
def test_ctrl_c_names_the_task_that_goes_on(run, capsys, monkeypatch, words):
    def pressed(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_wait_task", pressed)
    monkeypatch.setattr(cli, "_watch_task", pressed)
    assert run(*words) == 130
    assert capsys.readouterr().err == "\n" + LOOK
    monkeypatch.setattr(cli, "_client", pressed)  # before anything was sent there is no task to name
    assert cli.main(["run", "hello"]) == 130
    assert capsys.readouterr().err == "\n"


@pytest.mark.parametrize("words", [["--no-stream"], ["--quiet"], ["--no-stream", "--jsonl"]])
def test_a_command_that_loses_the_server_names_the_task_it_leaves(run, capsys, words):
    assert run(*words, look=(500, {"error": "the disk is full"})) == 2
    assert capsys.readouterr().err == "error: HTTP 500: the disk is full\n" + LOOK


def test_a_command_that_waited_its_time_out_names_the_task_it_leaves(run, capsys, monkeypatch):
    monkeypatch.setattr(cli, "_deadline_wait_timeout", lambda seconds: 0.01)
    assert run("--no-stream", "--timeout", "1", look=(200, {"status": "running"})) == 1
    assert capsys.readouterr().err.endswith("did not finish within 0.01s\n" + LOOK)


@pytest.mark.parametrize("refusal", [
    (400, {"error": "description is required"}),
    (409, {"error": "Not admitted.", "status": "rejected", "task_id": "t1"}),  # a number without a task behind it
])
def test_a_refused_start_leaves_no_task_to_look_at(run, capsys, refusal):
    assert run(start=refusal) == 2
    assert "tasks show" not in capsys.readouterr().err


@pytest.mark.parametrize("words", [["--no-stream"], ["--detach"], ["--no-stream", "--jsonl"]])
def test_a_file_that_did_not_go_with_the_task_is_named(run, capsys, tmp_path, words):
    from ouroboros.artifacts import stage_task_attachments

    good, typo = tmp_path / "notes.txt", tmp_path / "tpyo.pdf"
    good.write_text("notes", encoding="utf-8")

    def admitted(body):  # as the server does by default: the task starts with the files it could take
        return {"task_id": "t1", "attachment_manifest": stage_task_attachments(tmp_path / "data", "t1", body["attachments"])}

    assert run(*words, "--attach", str(good), "--attach", str(typo), start=(200, admitted)) == 0
    said = capsys.readouterr()
    assert said.err == "Not attached to the task: tpyo.pdf\n" and "Not attached" not in said.out
    assert run(*words, "--attach", str(good), start=(200, admitted)) == 0
    assert capsys.readouterr().err == ""


def test_an_answer_does_not_wait_for_its_cost(run, capsys, monkeypatch, tmp_path):
    waited = []
    monkeypatch.setattr(cli, "_await_cost_finality", lambda client, task_id, result: waited.append(task_id) or {**result, "cost_final": True})
    look = (200, {"status": "completed", "result": "Done.", "cost_final": False})
    assert run("--no-stream", look=look) == 0
    assert capsys.readouterr().out == "Done.\n" and not waited
    # The two outputs that carry the cost still wait for it.
    assert run("--no-stream", "--jsonl", look=look) == 0
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["result"]["cost_final"] is True and waited == ["t1"]
    saved = tmp_path / "result.json"
    assert run("--no-stream", "--result-json-out", str(saved), look=look) == 0
    assert json.loads(saved.read_text(encoding="utf-8"))["cost_final"] is True and waited == ["t1", "t1"]
