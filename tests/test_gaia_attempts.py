"""GAIA: an answer belongs to the attempt that produced it, and an absent one stays absent.

Synthetic arithmetic prompts and a stand-in for the CLI process; no dataset, server or model."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import pathlib
import stat
import subprocess
from types import SimpleNamespace

import pytest

from devtools.benchmarks.gaia.inspect_solver import ouroboros_solver as solver

MODEL = "openai/gpt-5.5"


def _record(answer: str, task_id: str = "0123456789abcdef", *, model: str = MODEL) -> str:
    """A task record of the shape ``ouroboros run --result-json-out`` writes."""
    return json.dumps({"task_id": task_id, "status": "completed", "final_answer": answer,
                       "model_execution": {"requested_model": model, "used_model": model, "reported_model": model,
                                           "source": "usable_solve_response"},
                       "task_contract": {"disabled_tools": ["claude_code_edit"]}})


def _looked(cmd: list[str]) -> None:
    """What the wrapper leaves before it may send: its observation beside the result file."""
    folder = pathlib.Path(cmd[cmd.index("--result-json-out") + 1]).parent
    (folder / solver.observed_run.OBSERVATION).write_text('{"available": true, "refuse": []}', encoding="utf-8")


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """The CLI process, replaced by the next scripted behaviour: a text for the result file, a
    return code alone (no file), or an exception. Like the real wrapper it has looked at the server
    before any of those, except for an ``OSError``, which never started it."""
    monkeypatch.setenv("GAIA_OUROBOROS_RUN_ROOT", str(tmp_path / "run"))
    monkeypatch.setenv("GAIA_OUROBOROS_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("GAIA_OUROBOROS_SOLVE_MODEL", MODEL)
    monkeypatch.setenv("GAIA_DISABLE_TOOLS", "claude_code_edit")
    monkeypatch.setenv("GAIA_BWRAP_ISOLATE", "0")
    monkeypatch.setattr(solver.time, "sleep", lambda _seconds: None)
    script: list = []
    calls: list[list[str]] = []

    def run(cmd, **_kwargs):
        calls.append(cmd)
        step = script.pop(0)
        if not isinstance(step, OSError):
            _looked(cmd)
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, str):
            pathlib.Path(cmd[cmd.index("--result-json-out") + 1]).write_text(step, encoding="utf-8")
            step = 0
        code, stderr = step if isinstance(step, tuple) else (step, "")
        return SimpleNamespace(returncode=code, stdout="", stderr=stderr)

    monkeypatch.setattr(solver.subprocess, "run", run)
    return SimpleNamespace(script=script, calls=calls, samples=tmp_path / "run" / "samples")


def _solve(**state) -> SimpleNamespace:
    """One Inspect solve; ``output``/``metadata`` start the way a fresh TaskState has them."""
    made = SimpleNamespace(**{"input_text": "What is 6 times 7?", "metadata": {}, "output": None, **state})
    return asyncio.run(solver.ouroboros_solver()(made, None))


@pytest.mark.parametrize("second, status, code", [
    ((3, "the server went away"), "missing", 3),
    ("{\"final_answer\": \"4", "unreadable", 0),
    ("[\"42\"]", "unreadable", 0),
    (subprocess.TimeoutExpired("ouroboros", 5), "timeout", -1),
    (OSError("spawn failed"), "not_started", -1),
])
def test_an_earlier_answer_never_stands_in_for_an_attempt_that_produced_none(cli, second, status, code):
    cli.script[:] = [_record("42"), second]
    first, later = _solve(sample_id="toy-1", epoch=1), _solve(sample_id="toy-1", epoch=1)

    assert first.output.completion == "42" and first.metadata["ouroboros_result_status"] == "read"
    assert later.output.completion == ""
    assert (later.metadata["ouroboros_result_status"], later.metadata["ouroboros_returncode"]) == (status, code)
    assert later.metadata["ouroboros_task"] == {"available": False}
    # The earlier evidence is kept, in its own folder.
    assert json.loads(pathlib.Path(first.metadata["ouroboros_result_json"]).read_text())["final_answer"] == "42"


def test_without_the_launchers_own_server_nothing_is_sent(cli, monkeypatch):
    monkeypatch.delenv("GAIA_OUROBOROS_URL")
    with pytest.raises(RuntimeError, match="GAIA_OUROBOROS_URL"):
        _solve(sample_id="toy-1")
    assert cli.calls == [] and not cli.samples.exists()


def test_epochs_and_ids_that_spell_one_folder_name_keep_their_own_answers(cli):
    ids = [("toy-1", 1), ("toy-1", 2), ("a/b", 1), ("a-b", 1), ("..", 1)]
    cli.script[:] = [_record(str(n), f"{n:016x}") for n in range(len(ids))]
    solved = [_solve(sample_id=sample, epoch=epoch) for sample, epoch in ids]

    assert [s.output.completion for s in solved] == ["0", "1", "2", "3", "4"]
    folders = [pathlib.Path(s.metadata["ouroboros_result_json"]).parent for s in solved]
    assert len(set(folders)) == len(ids) and all(cli.samples in folder.parents for folder in folders)
    assert [(lambda a: (a["sample_id"], a["epoch"]))(json.loads((f / "attempt.json").read_text())) for f in folders] == ids


def test_the_attempt_names_only_the_identity_inspect_gave(cli):
    cli.script[:] = [_record("42"), _record("42")]
    unnamed = _solve()
    named = _solve(sample_id="toy-1", epoch=2, uuid="Xy12")

    def attempt(state):
        return json.loads((pathlib.Path(state.metadata["ouroboros_result_json"]).parent / "attempt.json").read_text())

    assert attempt(unnamed) == {"sample_id": None, "epoch": None, "inspect_sample_uuid": None}
    assert attempt(named) == {"sample_id": "toy-1", "epoch": 2, "inspect_sample_uuid": "Xy12"}


def test_the_sample_names_the_task_and_model_its_own_record_names(cli):
    cli.script[:] = [_record("42", "00000000000000aa"), _record("42", model="openai/gpt-4.1")]
    pinned, other = _solve(sample_id="toy-1"), _solve(sample_id="toy-2")

    assert pinned.metadata["ouroboros_task"] == {
        "available": True, "task_id": "00000000000000aa", "used_model": MODEL, "reported_model": MODEL,
        "provider_failure": "unknown", "used_model_is_the_pinned_one": True, "tools_withheld": True}
    assert other.metadata["ouroboros_task"]["used_model_is_the_pinned_one"] is False


def test_a_failed_task_keeps_its_own_partial_answer_beside_the_code(cli, monkeypatch):
    def run(cmd, **_kwargs):
        pathlib.Path(cmd[cmd.index("--result-json-out") + 1]).write_text(_record("41"), encoding="utf-8")
        return SimpleNamespace(returncode=1, stdout="", stderr="task failed")

    monkeypatch.setattr(solver.subprocess, "run", run)
    state = _solve(sample_id="toy-1")
    assert state.output.completion == "41"
    assert (state.metadata["ouroboros_result_status"], state.metadata["ouroboros_returncode"]) == ("read", 1)


def test_only_a_server_that_accepted_nothing_is_asked_again(cli):
    cli.script[:] = [(2, "error: HTTP 503: supervisor is still starting"), _record("42")]
    assert _solve(sample_id="toy-1").output.completion == "42"
    assert len(cli.calls) == 2

    cli.script[:] = [(1, "error: connection reset while the task was running"), _record("42")]
    assert _solve(sample_id="toy-1").output.completion == ""
    assert len(cli.calls) == 3 and len(cli.script) == 1  # an accepted task is never sent twice


def test_a_second_attempt_stages_its_inputs_once(cli, tmp_path):
    source = tmp_path / "numbers.csv"
    source.write_text("6,7\n", encoding="utf-8")
    cli.script[:] = [_record("42"), _record("42")]
    for _ in range(2):
        state = _solve(sample_id="toy-1", files={str(source): "/shared_files/numbers.csv"})
        folder = pathlib.Path(state.metadata["ouroboros_result_json"]).parent / "attachments"
        assert sorted(p.name for p in folder.iterdir()) == ["numbers.csv", "provenance.json"]
        assert len(json.loads((folder / "provenance.json").read_text())) == 1


def test_an_input_that_cannot_be_staged_is_not_an_attempt_at_the_answer(cli):
    state = _solve(sample_id="toy-1", input_text="Add the numbers in /shared_files/missing.csv.")
    assert state.output.completion == "" and cli.calls == []
    assert state.metadata["ouroboros_result_status"] == "not_started"
    assert "gaia_attachment_staging_error" in state.metadata


def test_words_quoted_by_an_accepted_task_do_not_send_it_again(cli):
    waiting = "error: HTTP 503: supervisor is still starting"
    for step in [(1, waiting), (2, f"note: {waiting}")]:
        cli.script[:], cli.calls[:] = [step, _record("42")], []
        assert _solve(sample_id="toy-1").output.completion == ""
        assert len(cli.calls) == 1


@pytest.mark.parametrize("refuse, sent, code", [([], True, 0), (["OUROBOROS_SAFETY_MODE"], False, 3)])
def test_the_task_goes_only_to_a_server_that_serves_the_plan(monkeypatch, tmp_path, refuse, sent, code):
    from devtools.benchmarks.gaia.inspect_solver import observed_run
    from ouroboros import cli as product

    asked, tasks = [], []
    monkeypatch.setattr(product, "_client", lambda args, start: SimpleNamespace(base_url=args.url))
    monkeypatch.setattr(product, "main", lambda argv: tasks.append(argv) or 0)
    monkeypatch.setattr(observed_run, "observe_server", lambda url, **_kw: asked.append(url) or {
        "available": True, "refuse": refuse, "mismatches": [{"key": key} for key in refuse]})
    monkeypatch.delenv(observed_run.PLANNED_SETTINGS, raising=False)
    result = tmp_path / "result.json"
    argv = ["--url", "http://127.0.0.1:1", "run", "--result-json-out", str(result), "What is 6 times 7?"]

    assert observed_run.main(argv) == code
    assert asked == ["http://127.0.0.1:1"] and tasks == ([argv] if sent else [])
    assert solver._observed_server(tmp_path) == {"available": True, "refuse": refuse, "mismatches": refuse}


def test_a_refused_server_is_no_attempt_at_the_answer(cli, monkeypatch):
    def run(cmd, **_kwargs):
        folder = pathlib.Path(cmd[cmd.index("--result-json-out") + 1]).parent
        (folder / solver.observed_run.OBSERVATION).write_text(json.dumps(
            {"available": True, "refuse": ["OUROBOROS_SAFETY_MODE"], "mismatches": [{"key": "OUROBOROS_SAFETY_MODE"}]}))
        return SimpleNamespace(returncode=3, stdout="", stderr="server refused before the task")

    monkeypatch.setattr(solver.subprocess, "run", run)
    state = _solve(sample_id="toy-1")
    assert state.metadata["ouroboros_result_status"] == "not_started"
    assert state.metadata["ouroboros_server"]["refuse"] == ["OUROBOROS_SAFETY_MODE"]


def test_the_selection_is_the_one_inspect_recorded():
    from devtools.benchmarks.gaia import run_gaia, score_gaia

    ids = score_gaia.selected_sample_ids({"eval": {"dataset": {"sample_ids": ["b7", "a1"]}}})
    limited = {"requested_task_ids": [], "requested_count": 0, "extra": {"selection": {"by": "limit"}}}
    run_gaia._record_selection(limited, ids)
    assert (limited["requested_task_ids"], limited["requested_count"]) == (["b7", "a1"], 2)

    named = {"requested_task_ids": ["a1", "typo"], "extra": {"selection": {"by": "sample_id"}}}
    run_gaia._record_selection(named, ["a1"])
    assert named["extra"]["selection"]["requested_but_not_selected"] == ["typo"]

    unread = {"requested_task_ids": [], "extra": {"selection": {"by": "limit"}}}
    run_gaia._record_selection(unread, None)
    assert unread["requested_task_ids"] == [] and unread["extra"]["selection"]["dataset_ids"].startswith("unknown")


def test_a_score_reads_only_its_own_log_and_counts_what_it_leaves_out(tmp_path):
    from devtools.benchmarks.gaia import score_gaia

    def log(name, scores, status="read"):
        path = tmp_path / "inspect_logs" / name
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"eval": {"dataset": {"sample_ids": ["a", "b", "c"]}}, "samples": [
            {"id": key, "output": {"completion": "x"}, "scores": {"gaia": {"value": value}},
             "metadata": {"ouroboros_result_status": status}} for key, value in scores.items()]}), encoding="utf-8")
        return path

    log("old.json", {"a": "C", "b": "C", "c": "C"})
    own = log("own.json", {"a": "C", "b": "I"}, "not_started")
    with pytest.raises(SystemExit, match="several Inspect logs"):
        score_gaia.summarize(tmp_path)

    (tmp_path / "run_manifest.json").write_text(json.dumps(
        {"extra": {"inspect_eval": {"log_files": ["inspect_logs/own.json"]}}}), encoding="utf-8")
    for summary in (score_gaia.summarize(tmp_path), score_gaia.summarize(tmp_path, logs=[own])):
        assert (summary["official_scored"], summary["official_correct"]) == (2, 1)
        assert (summary["selected_by_inspect"], summary["scored_without_a_task"], summary["official_accuracy"]) == (3, 2, 1 / 2)
        # A folder that holds a log no launch recorded is no whole run; the launch's own log, named, has its denominator.
        whole = not summary["logs_of_no_launch"]
        assert (summary["raw_accuracy"], summary["unscored"]) == ((1 / 3, 1) if whole else (None, None))
        assert ("old.json" in summary["raw_accuracy_unknown_because"]) is not whole
    assert whole


def test_gaia_no_current_logs_and_duplicate_sample_epochs(tmp_path):
    from devtools.benchmarks.gaia import score_gaia

    folder = tmp_path / "inspect_logs"
    folder.mkdir()
    path = folder / "old.json"
    row = {"id": "a", "epoch": 1, "scores": {"score": "C"}}
    log = {"eval": {"dataset": {"sample_ids": ["a", "b"]}, "config": {"epochs": 2}}, "samples": [row]}
    path.write_text(json.dumps(log))
    manifest = tmp_path / "run_manifest.json"
    manifest.write_text(json.dumps({"extra": {"inspect_eval": {"log_files": []}}}))
    assert score_gaia.summarize(tmp_path)["official_scored"] == 0
    manifest.write_text("{")
    with pytest.raises(SystemExit, match="manifest"):
        score_gaia.summarize(tmp_path)
    assert score_gaia.summarize(tmp_path, logs=[path])["raw_accuracy"] == 1 / 4
    for extra in (row, dict(row, id="other"), dict(row, epoch=3)):
        path.write_text(json.dumps(dict(log, samples=[row, extra])))
        with pytest.raises(SystemExit, match="sample/epoch"):
            score_gaia.summarize(tmp_path, logs=[path])


def test_equal_observations_are_told_once(tmp_path):
    from devtools.benchmarks.gaia import run_gaia

    folders = [tmp_path / str(n) for n in range(4)]
    for folder, refuse in zip(folders, ([], [], ["OUROBOROS_MODEL"], None)):
        folder.mkdir()
        (folder / "prompt.txt").write_text("6 x 7")
        if refuse is not None:
            (folder / run_gaia.OBSERVATION).write_text(json.dumps({"available": True, "refuse": refuse}))
    told = run_gaia.summarize_attempts(folders)
    # One was refused; one never wrote what the wrapper writes before it may send.
    assert (told["attempts"], told["not_observed"], told["no_task_sent"]) == (4, 1, 2)
    assert [row["attempts"] for row in told["observations"]] == [2, 1]


# --- The task reaches exactly the server the attempt looked at ------------------------------- #

def test_only_the_observed_endpoint_gets_the_task(tmp_path, monkeypatch):
    from devtools.benchmarks.gaia.inspect_solver import observed_run
    from ouroboros import cli

    sent: dict = {}
    monkeypatch.setattr(cli, "_client", lambda args, start=False: SimpleNamespace(
        base_url="http://127.0.0.1:4242"))  # `--start` resolved to a port of its own choosing
    monkeypatch.setattr(cli, "main", lambda argv: sent.setdefault("argv", argv) is None or 0)
    monkeypatch.setattr(observed_run, "observe_server", lambda base_url, **kwargs: {
        "available": True, "refuse": [], "asked": base_url,
        "no_web": kwargs["no_web"], "skills_root": str(kwargs["skills_root"] or "")})
    argv = ["--url", "http://127.0.0.1:8765", "run", "--start", "--quiet",
            "--disable-tools", "web_search", "--result-json-out", str(tmp_path / "result.json")]
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.delenv(observed_run.NO_WEB_TOOLS_ENV, raising=False)

    assert observed_run.main(argv) == 0
    # Without this, `cli.main` resolves its own client a second time and may start or attach to a
    # server the observation never described.
    assert sent["argv"][:2] == ["--url", "http://127.0.0.1:4242"]
    assert "--start" not in sent["argv"]
    assert sent["argv"].count("--url") == 1
    assert sent["argv"][2:] == [token for token in argv[2:] if token != "--start"]
    seen = json.loads((tmp_path / observed_run.OBSERVATION).read_text(encoding="utf-8"))
    assert seen["asked"] == "http://127.0.0.1:4242"
    assert seen["no_web"] is None  # a searching profile asks about no web route

    # Under a method that forbids the web, the same look also checks the served settings and the
    # skills installed on the server's own data root.
    monkeypatch.setenv(observed_run.NO_WEB_TOOLS_ENV, "web_search,browse_page")
    assert observed_run.main(argv) == 0
    seen = json.loads((tmp_path / observed_run.OBSERVATION).read_text(encoding="utf-8"))
    assert (seen["no_web"], seen["skills_root"]) == ("web_search,browse_page", str(tmp_path / "data"))


def test_a_pinned_url_is_rewritten_in_either_form():
    from devtools.benchmarks.gaia.inspect_solver import observed_run

    for spelling in (["--url", "http://a:1"], ["--url=http://a:1"], []):
        assert observed_run.bound_argv([*spelling, "run", "--start", "--quiet"], "http://b:2") == [
            "--url", "http://b:2", "run", "--quiet"]


# --- A sample no task was sent for is not an attempt, nor part of a complete success ---------- #

@pytest.mark.parametrize("step", [
    2,  # the server could not be started: the CLI's error before any look
    1,  # the look itself died
    subprocess.TimeoutExpired("ouroboros", 5),  # killed before it ever looked
])
def test_a_wrapper_that_never_looked_sent_no_task(cli, monkeypatch, step):
    def run(cmd, **_kwargs):
        if isinstance(step, BaseException):
            raise step
        return SimpleNamespace(returncode=step, stdout="", stderr="error: could not start the server")

    monkeypatch.setattr(solver.subprocess, "run", run)
    state = _solve(sample_id="toy-1")
    assert state.output.completion == "" and state.metadata["ouroboros_result_status"] == "not_started"


def test_a_server_that_never_accepted_got_no_task(cli):
    waiting = (2, "error: HTTP 503: supervisor is still starting")
    cli.script[:] = [waiting] * 5
    assert _solve(sample_id="toy-1").metadata["ouroboros_result_status"] == "not_started"


def test_a_retry_is_judged_by_its_own_look(cli, monkeypatch):
    answers = [True, False]

    def run(cmd, **_kwargs):
        if answers.pop(0):
            _looked(cmd)
            return SimpleNamespace(returncode=2, stdout="", stderr="error: HTTP 503: supervisor is still starting")
        return SimpleNamespace(returncode=2, stdout="", stderr="error: could not start the server")

    monkeypatch.setattr(solver.subprocess, "run", run)
    assert _solve(sample_id="toy-1").metadata["ouroboros_result_status"] == "not_started"


@pytest.mark.parametrize("statuses, outcome", [
    (["read", "read"], ("completed", 0)),
    (["read", "timeout", "missing"], ("completed", 0)),  # sent, or not known to be unsent
    (["read", "not_started"], ("unattempted_samples", 1)),
    (["not_started", "not_started"], ("no_task_sent", 1)),
])
def test_a_scored_empty_answer_of_an_unsent_task_is_not_a_complete_run(tmp_path, statuses, outcome):
    from devtools.benchmarks.gaia import run_gaia

    path = tmp_path / "log.json"
    path.write_text(json.dumps({"status": "success", "samples": [
        {"id": str(n), "scores": {"gaia": {"value": "I"}}, "metadata": {"ouroboros_result_status": status}}
        for n, status in enumerate(statuses)]}), encoding="utf-8")
    summary = run_gaia.read_inspect_eval_summary([path])
    assert summary["scored_samples"] == len(statuses)
    assert summary["unattempted_samples"] == statuses.count("not_started")
    assert run_gaia.classify_inspect_outcome(summary, 0) == outcome


@pytest.mark.parametrize("ids, assigned, outcome", [("a", 1, ("completed", 0)),
                                                    ("a,typo", 2, ("unattempted_samples", 1))])
def test_an_assigned_id_inspect_did_not_select_stays_in_the_run(tmp_path, monkeypatch, ids, assigned, outcome):
    """The launcher end to end with a stand-in for Inspect; then the score of the folder it left."""
    from devtools.benchmarks.gaia import run_gaia, score_gaia

    out = tmp_path / "run"
    real = subprocess.run

    def inspect(argv, *args, **kwargs):
        if "inspect_ai" not in argv:
            return real(argv, *args, **kwargs)  # the admission's own read of the checkout
        attempt = pathlib.Path(kwargs["env"]["GAIA_OUROBOROS_RUN_ROOT"]) / "samples" / "a" / "attempt-1"
        attempt.mkdir(parents=True)
        (attempt / run_gaia.OBSERVATION).write_text('{"available": true, "refuse": []}')
        logs = pathlib.Path(argv[argv.index("--log-dir") + 1])
        logs.mkdir()
        (logs / "own.json").write_text(json.dumps(
            {"status": "success", "eval": {"dataset": {"sample_ids": ["a"]}},
             "samples": [{"id": "a", "scores": {"gaia": {"value": "C"}},
                          "metadata": {"ouroboros_result_status": "read"}}]}))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_gaia.subprocess, "run", inspect)
    monkeypatch.setattr(run_gaia, "_free_port", lambda: 1)
    monkeypatch.setattr(run_gaia, "_resolve_provider_keys", lambda keys: {key: "stub" for key in keys})
    monkeypatch.setattr(run_gaia, "own_server", lambda *_a, **_k: contextlib.nullcontext())

    command = ["--allow-dirty-seed", "--out-dir", str(out), "--solve-model", MODEL,
               "--sample-id", ids, "--shared-files-root", str(tmp_path)]
    code = run_gaia.main(command)
    manifest = json.loads((out / "run_manifest.json").read_text(encoding="utf-8"))
    assert (manifest["extra"]["outcome"], code) == outcome

    summary = score_gaia.summarize(out)
    assert (summary["assigned"], summary["selected_by_inspect"]) == (assigned, 1)
    assert summary["assigned_but_not_selected"] == ids.split(",")[1:]
    assert (summary["raw_accuracy"], summary["official_accuracy"]) == (1 / assigned, 1.0)
    assert summary["unscored"] == summary["unattempted"] == assigned - 1
    # A log named by hand is not this run's selection, so the run's assigned ids are not applied to it.
    log = out / manifest["extra"]["inspect_eval"]["log_files"][0]
    other = tmp_path / "other.json"
    other.write_text(log.read_text())
    assert score_gaia.summarize(out, logs=[other])["assigned"] == 1

    # A later launch into the folder becomes the current one and, having sent nothing, hides nothing.
    kept = (out / manifest["extra"]["launch"] / "run_manifest.json").read_bytes()
    assert run_gaia.main([*command[:-4], "--sample-id", "z", "--dry-run"]) == 0
    told = "launches_without_an_answer"
    for again, silent in ((score_gaia.summarize(out), ["dry_run"]), (score_gaia.summarize(out, logs=[log]), [])):
        assert [row["outcome"] for row in again[told]] == silent
        assert {**again, told: []} == {**summary, told: []}
    assert again["log_sources"][0]["unchanged_since_launch"] is True
    assert (out / manifest["extra"]["launch"] / "run_manifest.json").read_bytes() == kept


def test_provider_trouble_is_told_beside_the_score_and_only_as_recorded(tmp_path):
    from devtools.benchmarks.gaia import score_gaia

    tasks = {"a": {"provider_failure": "provider_unavailable"}, "b": {"provider_failure": ""},
             "c": {"available": False}, "d": None}
    path = tmp_path / "log.json"
    path.write_text(json.dumps({"eval": {"dataset": {"sample_ids": list(tasks)}}, "samples": [
        {"id": key, "scores": {"gaia": {"value": "C" if key in "ab" else "I"}},
         "metadata": {"ouroboros_result_status": "not_started" if task is None else "read",
                      "ouroboros_task": task or {"available": False}}}
        for key, task in tasks.items()]}))
    summary = score_gaia.summarize(tmp_path, logs=[path])
    assert summary["provider_failures"] == {"provider_unavailable": 1}
    assert (summary["provider_record_unknown"], summary["unattempted"]) == (1, 1)
    assert (summary["official_scored"], summary["official_correct"], summary["raw_accuracy"]) == (4, 2, 0.5)


# --- A profile that forbids the web says so to the task, and its live settings are private ---- #

@pytest.mark.parametrize("no_web", [False, True])
def test_the_no_web_run_tells_the_task_contract(cli, monkeypatch, no_web):
    """The solver's own argv, sent by the real CLI to a stand-in transport and folded by the real
    gateway and contract code: no server."""
    from ouroboros import cli as product
    from ouroboros.contracts.task_contract import build_task_contract
    from ouroboros.gateway.tasks import _fold_contract_policies
    from ouroboros.loop_budget import _server_web_allowed_by_task
    from ouroboros.tools.registry_guards import _resource_allowed

    if no_web:
        monkeypatch.setenv(solver.observed_run.NO_WEB_TOOLS_ENV, "web_search")
    else:
        monkeypatch.delenv(solver.observed_run.NO_WEB_TOOLS_ENV, raising=False)
    cli.script[:] = [_record("42")]
    _solve(sample_id="toy-1")

    class Sent(Exception):
        pass

    def request(method, path, body):
        raise Sent(body)

    monkeypatch.setattr(product, "_client", lambda args, start=False: SimpleNamespace(
        base_url="http://127.0.0.1:1", request=request))
    command = cli.calls[0]
    argv = command[command.index("--url"):]
    with pytest.raises(Sent) as sent:
        args = product.build_parser().parse_args(argv)
        args.func(args)
    body = sent.value.args[0]
    metadata = dict(body["metadata"])
    allowed = _fold_contract_policies(body, body["metadata"], metadata)[0]
    assert allowed == ({"web": False} if no_web else {})
    contract = build_task_contract({"description": body["description"], "metadata": metadata})
    ctx = SimpleNamespace(task_metadata={}, task_contract=contract)
    assert _resource_allowed(ctx, "web") is not no_web and _server_web_allowed_by_task(ctx) is not no_web
    assert _resource_allowed(ctx, "network")  # only the web is closed: local tools keep working
    assert metadata["answer_protocol"] == "final_answer_line"


def test_the_no_web_profile_drops_a_named_search_backend():
    from devtools.benchmarks.gaia import run_gaia

    args = SimpleNamespace(profile="web_off_baseline", disable_tools=None, websearch_backend="openai",
                           main_web_search="openrouter", main_web_search_engine="auto")
    run_gaia._apply_profile_defaults(args)
    assert (args.websearch_backend, args.main_web_search) == ("ddgs", "off")
    assert run_gaia._planned_credential_keys((MODEL,), args.websearch_backend) == \
        run_gaia._credential_keys_for_model(MODEL)


def test_live_settings_are_owner_only_and_an_earlier_file_is_kept(tmp_path, monkeypatch):
    from devtools.benchmarks.gaia import run_gaia

    monkeypatch.setattr(run_gaia, "_resolve_provider_keys", lambda keys: {key: "stub" for key in keys})
    base = run_gaia.HERE / "settings_base.json"
    first = run_gaia._render_run_settings(base, MODEL, tmp_path)
    before = first.read_bytes()
    second = run_gaia._render_run_settings(base, MODEL, tmp_path)
    assert (first.name, second.name) == ("settings.json", "settings-2.json")
    assert first.read_bytes() == before
    if os.name != "nt":
        assert {stat.S_IMODE(path.stat().st_mode) for path in (first, second)} == {0o600}


@pytest.mark.parametrize("statuses, outcome", [
    (["missing", "missing"], "no_task_result"),
    (["timeout", "timeout"], "no_task_result"),
    (["unreadable", "missing", "not_started"], "no_task_result"),
    (["read", "read"], "completed"),
    (["not_started", "not_started"], "no_task_sent"),
    (["missing", "completed"], "completed"),
])
def test_a_run_where_no_sample_left_a_task_result_is_not_completed(tmp_path, statuses, outcome):
    from devtools.benchmarks.gaia import run_gaia, score_gaia

    ids = [f"q{number}" for number, _status in enumerate(statuses)]
    log = tmp_path / "eval.json"
    log.write_text(json.dumps({
        "status": "success",
        "eval": {"dataset": {"sample_ids": ids}, "config": {"epochs": 1}},
        "samples": [{"id": name, "epoch": 1, "scores": {"match": {"value": "I"}},
                     "metadata": {"ouroboros_result_status": status}} for name, status in zip(ids, statuses)],
    }), encoding="utf-8")
    summary = run_gaia.read_inspect_eval_summary([log])
    assert run_gaia.classify_inspect_outcome(summary, 0)[0] == outcome
    # The same split in the launcher and the scorer: a wrong answer a task gave, and an empty one no task did.
    wrong, empty = statuses.count("read"), sum(status in score_gaia.NO_TASK_RESULT for status in statuses)
    assert (summary["incorrect_with_result"], summary["scored_without_result"]) == (wrong, empty)
    scored = score_gaia.summarize(tmp_path, logs=[log])
    assert (scored["incorrect_with_task_result"], scored["scored_without_task_result"]) == (wrong, empty)
    assert scored["raw_accuracy"] == 0
