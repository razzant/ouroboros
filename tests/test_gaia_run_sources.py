"""GAIA: every number names the log, the attempt, the connection and the server it came from.

Synthetic logs, made-up keys and a stand-in process that listens on nothing; no dataset, server or model."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import json
import os
import pathlib
import signal
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from devtools.benchmarks.gaia import audit_leakage, launch_server, run_gaia, score_gaia
from ouroboros.safety_config import OWN_LIFE_COVERAGE_KEY, OWNER_COVERAGE_KEY

MODEL = "openai/gpt-5.5"
LOOKUP = "https://huggingface.co/datasets/gaia-benchmark/GAIA"
_GRANTS = {"available": True, "granted": {}, "granted_connections": []}
_PROFILE = "a" * 64


def _write(path: pathlib.Path, value) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = value if isinstance(value, str) else json.dumps(value)
    path.write_text(text, encoding="utf-8")
    return path


def _log(path: pathlib.Path, samples: list[dict], *, epochs: int = 1, **said) -> pathlib.Path:
    ids = list(dict.fromkeys(sample["id"] for sample in samples))
    return _write(path, {"status": "success", "samples": samples,
                         "eval": {"dataset": {"sample_ids": ids}, "config": {"epochs": epochs}, **said}})


def _sample(name: str, *, epoch: int = 1, value: str = "C", task: str = "", **metadata) -> dict:
    if task:
        metadata.update(ouroboros_result_status="read", ouroboros_task={"task_id": task})
    return {"id": name, "epoch": epoch, "scores": {"gaia_scorer": {"value": value}}, "metadata": metadata}


# --- A log keeps the assignment of the launch that wrote it ----------------------------------- #

def test_a_manifest_from_before_launch_folders_still_counts_its_own_log(tmp_path):
    old = _log(tmp_path / "inspect_logs" / "old.json", [_sample("a")])
    current = _write(tmp_path / "run_manifest.json", {
        "requested_task_ids": ["a", "typo"],
        "extra": {"selection": {"by": "sample_id"}, "inspect_eval": {"log_files": ["inspect_logs/old.json"]}}})
    before = current.read_bytes()
    launch = tmp_path / "launches" / "launch_2"
    _write(launch / "run_manifest.json", {"extra": {"launch": "launches/launch_2", "inspect_eval": {"log_files": []}}})
    for _ in range(2):  # at admission and again on exit
        run_gaia._publish_current(tmp_path, launch)

    assert json.loads(current.read_text())["extra"]["launch"] == "launches/launch_2"
    assert [p.read_bytes() for p in tmp_path.glob("launches/earlier_*/run_manifest.json")] == [before]
    summary = score_gaia.summarize(tmp_path, logs=[old])
    assert (summary["raw_accuracy"], summary["assigned_but_not_selected"]) == (0.5, ["typo"])
    assert summary["log_sources"][0]["unchanged_since_launch"] == "unknown"  # it recorded no digest


def test_a_killed_launch_owns_the_logs_in_its_folder_and_no_others(tmp_path):
    launch = tmp_path / "launches" / "launch_1"
    _write(launch / "run_manifest.json", {"requested_task_ids": ["a", "typo"], "extra": {
        "selection": {"by": "sample_id"}, "inspect_eval": {"log_files": []}}})
    own = _log(launch / "inspect_logs" / "own.json", [_sample("a")])
    foreign = _log(tmp_path / "elsewhere" / "own.json", [_sample("a")])
    assert score_gaia.summarize(tmp_path, logs=[own])["raw_accuracy"] == 0.5
    summary = score_gaia.summarize(tmp_path, logs=[foreign])
    assert (summary["raw_accuracy"], summary["log_sources"][0]["launch_manifest"]) == (1.0, None)
    assert score_gaia.run_dir_of(own) == tmp_path.resolve()


def _launch(run: pathlib.Path, assigned: list[str], logs: dict[str, list[dict]], name: str = "launch_1") -> list[pathlib.Path]:
    """One finished launch the way ``run_gaia.py`` records it: its own ids, its logs and their digests."""
    home = run / "launches" / name
    paths = [_log(home / "inspect_logs" / log, samples) for log, samples in logs.items()]
    names = {path.relative_to(run).as_posix(): score_gaia.log_digest(path) for path in paths}
    _write(home / "run_manifest.json", {"requested_task_ids": assigned, "provider_credentials": _GRANTS,
        "model_slots": {"OUROBOROS_MODEL": MODEL}, "available_subagents": {}, "extra": {
        "profile_sha256": _PROFILE,
        "launch": f"launches/{name}", "selection": {"by": "sample_id"},
        "inspect_eval": {"log_files": list(names), "log_sha256": names}}})
    return paths


def test_the_order_of_the_logs_changes_no_denominator(tmp_path, capsys):
    whole, = _launch(tmp_path / "one", ["a"], {"own.json": [_sample("a", task="t1")]})
    typo, = _launch(tmp_path / "two", ["b", "typo"], {"own.json": [_sample("b", task="t2")]})
    for run, task in (("one", "t1"), ("two", "t2")):
        _recorded(tmp_path / run / "launches" / "launch_1" / "ouroboros_data", {task: []})
    for logs in ([whole, typo], [typo, whole]):
        command = [part for log in logs for part in ("--log", str(log))]
        assert audit_leakage.main(command) == 0
        capsys.readouterr()
        assert score_gaia.main([*command, "--leakage-audit"]) == 0
        summary = json.loads(capsys.readouterr().out)
        assert (summary["raw_accuracy"], summary["assigned_but_not_selected"]) == (2 / 3, ["typo"])
        assert [pathlib.Path(source["launch_manifest"]).parts[-4] for source in summary["log_sources"]] == [
            log.parts[-5] for log in logs]
        # Each task's records are in its own run too.
        assert (summary["leakage_answers_without_evidence"], summary["leakage_adjusted_accuracy"]) == (0, 2 / 3)


def test_a_part_of_a_launchs_logs_has_no_raw_accuracy_and_says_why(tmp_path):
    first, second = _launch(tmp_path, ["a", "b", "typo"], {"1.json": [_sample("a")], "2.json": [_sample("b")]})
    summary = score_gaia.summarize(tmp_path, logs=[first])
    assert (summary["official_accuracy"], summary["raw_accuracy"], summary["assigned"], summary["unscored"]) == (
        1.0, None, None, None)
    assert "2.json" in summary["raw_accuracy_unknown_because"]
    summary = score_gaia.summarize(tmp_path, logs=[second, first])
    assert (summary["raw_accuracy"], summary["raw_accuracy_unknown_because"]) == (2 / 3, "")


def test_a_log_changed_since_its_launch_is_not_scored(tmp_path):
    log, = _launch(tmp_path, ["a"], {"own.json": [_sample("a", value="I")]})
    _log(log, [_sample("a")])
    with pytest.raises(SystemExit, match="changed.*own.json"):
        score_gaia.summarize(tmp_path, logs=[log])


# --- A launch and its re-runs are one run ------------------------------------------------------ #

_SAME = {"solve_model": MODEL, "profile": "strict_ddgs", "websearch_backend": "ddgs", "main_web_search": "off",
         "profile_sha256": _PROFILE, "max_workers": 4}


def _began(run: pathlib.Path, name: str, at: float, ids: str = "", samples: list[dict] | None = None, *,
           limit: int = 0, selected: list[str] | None = None, outcome: str = "completed", record: dict | None = None,
           **ran) -> pathlib.Path:
    """One launch as ``run_gaia.py`` leaves it: what it was asked, what it ran with, its log unless it has none."""
    home, asked = run / "launches" / name, ids.split(",") if ids else []
    extra = {"launch": f"launches/{name}", "outcome": outcome, "selection": {"by": "sample_id" if ids else "limit"},
             **_SAME, "inspect_eval": {"log_files": []}, **ran}
    argv = ["inspect", "-T", "subset=2023_all", "-T", "split=validation",
            *(["--sample-id", ids] if ids else ["--limit", str(limit)])]
    log = home / "inspect_logs" / "own.json"
    if samples is not None:
        _write(log, {"status": "success", "samples": samples, "eval": {
            "dataset": {"sample_ids": selected or asked}, "config": {"epochs": 1}}})
        extra["inspect_eval"] = {} if outcome == "started" else {
            "log_files": [own := log.relative_to(run).as_posix()], "log_sha256": {own: score_gaia.log_digest(log)}}
        extra["inspect_eval"].setdefault("log_files", [])
    _write(home / "run_manifest.json", {"requested_task_ids": asked, "created_at_unix": at, "argv": argv,
                                        "model_slots": {"OUROBOROS_MODEL": extra["solve_model"]},
                                        "available_subagents": {}, "extra": extra,
                                        "provider_credentials": _GRANTS, **(record or {})})
    return log


def _unsent(name: str, status: str = "not_started") -> dict:
    return _sample(name, value="I", ouroboros_result_status=status)


def _answers(summary: dict) -> dict:
    return {row["sample_id"]: (row["official_score"], pathlib.Path(row["path"]).parts[-3]) for row in summary["rows"]}


def test_a_rerun_fills_only_what_the_first_launch_left_empty(tmp_path):
    ids = ["right", "wrong", "slow", "unsent", "missing", "unreadable", "unreached"]
    # Folder names say nothing: which launch came first stands in its own record.
    first = _began(tmp_path, "z", 1.0, ",".join(ids), [
        _sample("right", task="t1"), _sample("wrong", value="I", task="t2"), _unsent("slow", "timeout"),
        _unsent("unsent"), _unsent("missing", "missing"), _unsent("unreadable", "unreadable")])
    again = _began(tmp_path, "a", 2.0, ",".join(ids), [_sample(name, task=f"again-{name}") for name in ids])
    for logs in (None, [first, again], [again, first]):
        summary = score_gaia.summarize(tmp_path, logs=logs)
        # A wrong answer and a task that spent its own time have had their try.
        assert _answers(summary) == {
            "right": ("C", "z"), "wrong": ("I", "z"), "slow": ("I", "z"), "unsent": ("C", "a"), "missing": ("C", "a"),
            "unreadable": ("C", "a"), "unreached": ("C", "a")}
        assert (summary["assigned"], summary["raw_accuracy"], summary["rows_from_a_rerun"]) == (7, 5 / 7, 4)
        assert summary["later_answers_not_counted"] == 3


def test_a_rerun_of_a_part_keeps_the_first_assignment(tmp_path):
    ids = [f"q{n}" for n in range(20)]
    _began(tmp_path, "one", 1.0, limit=20, selected=ids, samples=[
        *(_sample(name, task=name) for name in ids[:15]), *(_unsent(name) for name in ids[15:])])
    _began(tmp_path, "two", 2.0, ",".join(ids[15:]), [_sample(name, task=f"again-{name}") for name in ids[15:]])
    summary = score_gaia.summarize(tmp_path)
    assert (summary["assigned"], summary["official_scored"], summary["raw_accuracy"]) == (20, 20, 1.0)
    assert (summary["rows_from_a_rerun"], summary["scored_without_a_task"]) == (5, 0)


def test_a_killed_launch_and_its_rerun_are_one_run(tmp_path):
    _began(tmp_path, "one", 1.0, "a,b,typo", [_sample("a", task="t1")], selected=["a", "b"], outcome="started")
    _began(tmp_path, "two", 2.0, "b", [_sample("b", task="t2")])
    summary = score_gaia.summarize(tmp_path)
    assert (summary["assigned"], summary["raw_accuracy"], summary["rows_from_a_rerun"]) == (3, 2 / 3, 1)
    assert summary["assigned_but_not_selected"] == ["typo"]


@pytest.mark.parametrize("other", [{"solve_model": "openai/other"}, {"profile": "web_off_baseline"},
                                   {"main_web_search": "openrouter"}, {"max_workers": 1}, {"sample_timeout_sec": 60}])
def test_a_launch_that_ran_something_else_is_named_and_fills_nothing(tmp_path, other):
    ran = {"sample_timeout_sec": 7200}
    one = _began(tmp_path, "one", 1.0, "a,b", [_sample("a", task="t1"), _unsent("b")], **ran)
    two = _began(tmp_path, "two", 2.0, "b", [_sample("b", task="t2")], **{**ran, **other})
    for logs in (None, [two, one]):  # and the re-run named alone is a run of its own, not the rest of that one
        assert score_gaia.summarize(tmp_path, logs=[two])["raw_accuracy"] == 1.0
        summary = score_gaia.summarize(tmp_path, logs=logs)
        assert _answers(summary) == {"a": ("C", "one"), "b": ("I", "one")}
        # Two runs lie in this folder, so no number is given for the folder as if it were one.
        assert summary["raw_accuracy"] is None and "two" in summary["raw_accuracy_unknown_because"]
        assert [pathlib.Path(path).parent.name for path in summary["launches_left_out"]] == ["two"]
    assert score_gaia.summarize(tmp_path, logs=[one])["raw_accuracy"] == 1 / 2


@pytest.mark.parametrize("outcome", ["dry_run", "refused", "server_not_started"])
def test_a_launch_that_sent_nothing_hides_no_answer_and_is_named(tmp_path, outcome):
    _began(tmp_path, "one", 1.0, "a,b", [_sample("a", task="t1"), _sample("b", task="t2")])
    _began(tmp_path, "two", 2.0, "b", outcome=outcome)
    _write(tmp_path / "run_manifest.json", json.loads((tmp_path / "launches/two/run_manifest.json").read_text()))
    summary = score_gaia.summarize(tmp_path)
    assert (summary["official_scored"], summary["raw_accuracy"], summary["launches_left_out"]) == (2, 1.0, [])
    named, = summary["launches_without_an_answer"]
    assert (pathlib.Path(named["launch_manifest"]).parent.name, named["outcome"]) == ("two", outcome)


@pytest.mark.parametrize("again, raw", [({"limit": 3, "selected": ["a", "b", "c"]}, 1 / 3),
                                        ({"limit": 1, "selected": ["a"]}, None), ({"ids": "a"}, None)])
def test_the_tasks_of_a_launch_without_a_server_stay_assigned(tmp_path, again, raw):
    """``--limit`` names no ids, so only the same selection run again says which tasks those were."""
    _began(tmp_path, "one", 1.0, limit=3, outcome="server_not_started")
    _began(tmp_path, "two", 2.0, samples=[_sample("a", task="t1")], **again)
    summary = score_gaia.summarize(tmp_path)
    assert (summary["official_scored"], summary["raw_accuracy"]) == (1, raw)
    assert ("one" in summary["raw_accuracy_unknown_because"]) is (raw is None)


def test_named_tasks_of_a_launch_without_a_server_stay_assigned(tmp_path):
    _began(tmp_path, "one", 1.0, "a,b,c", outcome="server_not_started")
    _began(tmp_path, "two", 2.0, "a", [_sample("a", task="t1")])
    assert score_gaia.summarize(tmp_path)["raw_accuracy"] == 1 / 3


_CODEX = {"solver": "/checkout/inspect_solver/codex_solver.py@codex_solver", "solver_args": {}, "model": "none/none",
          "task_args": {"subset": "2023_all", "split": "validation"}}


def _four(*answered: str) -> list[dict]:
    return [*(_sample(name) for name in answered), *(_sample(name, value="I") for name in ("s2", "s3"))]


def test_a_log_no_launch_recorded_leaves_the_folder_without_a_percentage(tmp_path):
    """The harness launcher used to write no manifest; a later launch into the folder does."""
    old = _log(tmp_path / "inspect_logs" / "first.json", [*_four("s1"), _unsent("s4")], created="2026-01-01T00:00:00Z")
    assert score_gaia.summarize(tmp_path)["raw_accuracy"] == 1 / 4  # nothing but logs: scored by its own selection
    again = _began(tmp_path, "two", 2.0e9, "s4", [_sample("s4", task="t4")])
    audit = _write(tmp_path / "leakage_audit.jsonl", {
        "schema": score_gaia.AUDIT_SCHEMA, "log": str(again), "log_sha256": score_gaia.log_digest(again),
        "sample_id": "s4", "epoch": 1, "evidence": "attributed", "deterministic_flag": False})
    summary = score_gaia.summarize(tmp_path, leakage_audit=audit)
    assert (summary["raw_accuracy"], summary["leakage_adjusted_accuracy"], summary["official_accuracy"]) == (None, None, 1.0)
    assert str(old) in summary["raw_accuracy_unknown_because"] and summary["logs_of_no_launch"] == [str(old)]


def test_an_older_run_with_a_manifest_and_its_rerun_are_whole(tmp_path):
    _log(tmp_path / "inspect_logs" / "first.json", [*_four("s1"), _unsent("s4")])
    _write(tmp_path / "launches" / "earlier_1" / "run_manifest.json", {
        "created_at_unix": 1.0, "model_slots": {"OUROBOROS_MODEL": MODEL}, "provider_credentials": _GRANTS,
        "available_subagents": {},
        "extra": {**_SAME, "inspect_eval": {"log_files": ["inspect_logs/first.json"]}}})
    _began(tmp_path, "two", 2.0, "s4", [_sample("s4", task="t4")],
           record={"settings_source": run_gaia._settings_profile({}, MODEL)[1]})
    summary = score_gaia.summarize(tmp_path)
    assert (summary["assigned"], summary["raw_accuracy"]) == (4, 2 / 4)


@pytest.mark.parametrize("said, raw", [
    ({}, 1.0), ({"solver": "/moved/codex_solver.py@codex_solver"}, 1.0),
    ({"solver": "/checkout/inspect_solver/claude_code_solver.py@claude_code_solver"}, None),
    ({"solver_args": {"effort": "low"}}, None), ({"model": "openai/other"}, None),
    ({"task_args": {"subset": "2023_level1", "split": "validation"}}, None), (None, None)])
def test_without_a_record_the_logs_own_words_say_whether_it_is_the_same_run(tmp_path, said, raw):
    first = _log(tmp_path / "one" / "inspect_logs" / "own.json", [_sample("a"), _unsent("b")],
                 created="2026-01-01T00:00:00Z", **({} if said is None else _CODEX))
    other = _log(tmp_path / "two" / "inspect_logs" / "own.json", [_sample("b")],
                 created="2026-01-02T00:00:00Z", **({} if said is None else {**_CODEX, **said}))
    for logs in ([first, other], [other, first]):
        summary = score_gaia.summarize(tmp_path, logs=logs)
        assert (summary["raw_accuracy"], summary["official_correct"]) == (raw, 2 if raw else 1)
        assert (str(other) in summary["raw_accuracy_unknown_because"]) is (raw is None)


def test_a_named_log_without_answers_is_left_out_aloud_when_it_says_nothing(tmp_path):
    first = _log(tmp_path / "one" / "inspect_logs" / "own.json", [_sample("a")], created="2026-01-01T00:00:00Z")
    empty = _write(tmp_path / "two" / "inspect_logs" / "own.json", {"samples": [], "eval": {"dataset": {"sample_ids": ["b"]}}})
    summary = score_gaia.summarize(tmp_path, logs=[first, empty])
    assert summary["raw_accuracy"] is None and summary["launches_left_out"] == [str(empty)]


_CHOSEN = {"review_mode": "required", "max_workers": 4, "total_budget": 10.0}


@pytest.mark.parametrize("template, choices, raw", [
    ({}, {"review_mode": "off"}, None), ({"OUROBOROS_MAX_ROUNDS": 7}, {}, None),
    ({}, {"max_workers": 1}, None), ({}, {"task_ceiling_sec": 90.0}, None),
    ({}, {"total_budget": 5.0}, 1.0), ({}, {}, 1.0)])  # the purse is one launch's own
def test_two_launches_whose_servers_were_given_other_settings_are_two_runs(tmp_path, template, choices, raw):
    first, again = (run_gaia._settings_profile(base, MODEL, **{**_CHOSEN, **chosen})[1]
                    for base, chosen in (({}, {}), (template, choices)))
    _began(tmp_path, "one", 1.0, "a,b", [_sample("a", task="t1"), _unsent("b")], record={"settings_source": first})
    _began(tmp_path, "two", 2.0, "b", [_sample("b", task="t2")], record={"settings_source": again})
    assert score_gaia.summarize(tmp_path)["raw_accuracy"] == raw


def test_a_historical_run_with_implied_settings_scores_with_its_rerun(tmp_path):
    source = {
        "schema": "ouroboros.benchmark.settings_source.v1",
        "source": "product_fresh_install",
        "deviations": {OWNER_COVERAGE_KEY: {"value": "off", "reason": "the saved profile",
                                            "same_as_fresh": False, "set_by": "settings_file"}},
        "implied_by_deviations": {OWN_LIFE_COVERAGE_KEY: "off"},
        "carried_first_save_values": {"OUROBOROS_CONTEXT_MODE": "low", "OUROBOROS_CONTEXT_MODE_AUTO_LOW": "false"},
    }
    _began(tmp_path, "one", 1.0, "a,b", [_sample("a", task="t1"), _unsent("b")], record={"settings_source": source})
    _began(tmp_path, "two", 2.0, "b", [_sample("b", task="t2")], record={"settings_source": source})
    assert score_gaia.summarize(tmp_path)["raw_accuracy"] == 1.0


def test_the_summary_names_every_revision_its_answers_came_from(tmp_path):
    _began(tmp_path, "one", 1.0, "a,b", [_sample("a", task="t1"), _unsent("b")], record={"source": {"head": "c1"}})
    _began(tmp_path, "two", 2.0, "b", [_sample("b", task="t2")], record={"source": {"head": "c2", "dirty": True}})
    summary = score_gaia.summarize(tmp_path)
    assert (summary["raw_accuracy"], summary["code_revisions"]) == (1.0, ["c1", "c2+uncommitted"])


@pytest.mark.parametrize("ids, outcome, record, raw", [
    ("b", "completed", True, None), ("b", "started", True, None), ("b", "completed", False, None),
    ("z", "completed", True, 1.0)])
def test_a_rerun_named_alone_names_the_launch_it_continues(tmp_path, ids, outcome, record, raw):
    first = _began(tmp_path, "one", 1.0, "a,b,c", [_sample("a", task="t1"), _unsent("b")],
                   selected=["a", "b"], outcome=outcome)
    again = _began(tmp_path, "two", 2.0, ids, [_sample(ids, task="t2")])
    if not record:  # as the harness launcher left it
        (first.parent.parent / "run_manifest.json").unlink()
        for log in (first, again):
            data = json.loads(log.read_text())
            data["eval"].update(_CODEX, created=f"2026-01-0{1 + (log is again)}T00:00:00Z")
            _write(log, data)
        first = _write(tmp_path / "inspect_logs" / "own.json", first.read_text())
        manifest = json.loads((again.parent.parent / "run_manifest.json").read_text())
        manifest["extra"]["inspect_eval"].pop("log_sha256")
        _write(again.parent.parent / "run_manifest.json", {**manifest, "created_at_unix": 1.9e9})
    summary = score_gaia.summarize(tmp_path, logs=[again])
    assert (summary["raw_accuracy"], summary["official_accuracy"]) == (raw, 1.0)
    assert (str(first) in summary["raw_accuracy_unknown_because"]) is (raw is None)
    assert summary["launches_without_an_answer"] == []
    assert score_gaia.summarize(tmp_path, logs=[first])["raw_accuracy"] == (1 / 3 if record else 1 / 2)


def test_two_answers_nobody_can_order_are_not_scored(tmp_path):
    logs = [_log(tmp_path / name / "inspect_logs" / "own.json", [_sample("a", value=value)], **_CODEX)
            for name, value in (("one", "C"), ("two", "I"))]
    with pytest.raises(SystemExit, match="came first"):
        score_gaia.summarize(tmp_path, logs=logs)


@pytest.mark.parametrize("damage", ["log", "manifest", "selection", "changed"])
def test_an_unverifiable_earlier_launch_cannot_make_a_resume_look_complete(tmp_path, damage):
    first = _began(tmp_path, "one", 1.0, "a,b", [_sample("a", value="I"), _unsent("b")])
    again = _began(tmp_path, "two", 2.0, "b", [_sample("b")])
    if damage == "selection":
        _write(first, {"samples": []})
    elif damage == "changed":
        _log(first, [_sample("other")])
    else:
        _write(first if damage == "log" else first.parent.parent / "run_manifest.json", "{")
    summary = score_gaia.summarize(tmp_path, logs=[again])
    assert summary["raw_accuracy"] is None and "one" in summary["raw_accuracy_unknown_because"]
    assert summary["official_scored"] == 1


def test_different_connections_never_fill_each_others_answers(tmp_path):
    for name, at, ids, answers in (("one", 1, "a,b", [_sample("a"), _unsent("b")]), ("two", 2, "b", [_sample("b")])):
        last = _began(tmp_path, name, at, ids, answers,
                      record={"provider_credentials": {**_GRANTS, "granted": {"key": {"fingerprint": name}}}})
    summary = score_gaia.summarize(tmp_path)
    assert summary["raw_accuracy"] is None and summary["official_correct"] == 1
    assert "connection" in summary["raw_accuracy_unknown_because"]
    assert summary["log_sources"][0]["connection_sha256"]
    second = score_gaia.summarize(tmp_path, logs=[last])
    assert second["raw_accuracy"] == 1.0
    assert second["log_sources"][0]["connection_sha256"] != summary["log_sources"][0]["connection_sha256"]
    assert summary["profile"] == "strict_ddgs"


def test_combined_logs_take_each_launchs_own_audit(tmp_path, capsys):
    one, two = tmp_path / "one", tmp_path / "two"
    a, = _launch(one, ["a"], {"own.json": [_sample("a", task="same-id")]})
    b, = _launch(two, ["b"], {"own.json": [_sample("b", task="same-id")]})
    for log, calls in ((a, []), (b, [{"tool": "browse_page", "args": {"url": LOOKUP}}])):
        _recorded(log.parent.parent / "ouroboros_data", {"same-id": calls})
        _audited(score_gaia.run_dir_of(log), log)
    capsys.readouterr()
    for first, second in ((a, b), (b, a)):
        assert score_gaia.main(["--log", str(first), "--log", str(second), "--leakage-audit"]) == 0
        assert json.loads(capsys.readouterr().out)["leakage_adjusted_accuracy"] == 0.5
    # An explicit destination for a combined audit never selects the server that produced the second log.
    assert audit_leakage.main(["--run-dir", str(one), "--log", str(a), "--log", str(b)]) == 0
    combined = one / "leakage_audit.jsonl"
    assert [row["deterministic_flag"] for row in map(json.loads, combined.read_text().splitlines())] == [False, True]
    # After re-auditing b, a combined copy in a's folder is stale for b.
    _recorded(b.parent.parent / "ouroboros_data", {"same-id": []})
    _audited(two, b)
    assert score_gaia.summarize(two, logs=[b, a], auto_audit=True)["leakage_adjusted_accuracy"] == 1.0
    assert score_gaia.summarize(two, logs=[b, a], leakage_audit=combined)["leakage_adjusted_accuracy"] == 0.5


def test_a_resume_without_the_first_launchs_manifest_has_no_headline(tmp_path):
    first = _began(tmp_path, "one", 1, "a,b", [_sample("a", value="I"), _unsent("b")])
    (first.parent.parent / "run_manifest.json").unlink()
    again = _began(tmp_path, "two", 2, "b", [_sample("b")], profile_sha256="new")
    for logs in (None, [again]):
        summary = score_gaia.summarize(tmp_path, logs=logs)
        assert summary["raw_accuracy"] is None and str(first) in summary["raw_accuracy_unknown_because"]


def test_a_named_managed_log_cannot_replace_a_lost_assignment_with_its_selection(tmp_path):
    log = _began(tmp_path, "one", 1, "a,typo", [_sample("a")], selected=["a"])
    manifest = log.parent.parent / "run_manifest.json"
    assert score_gaia.summarize(tmp_path, logs=[log])["raw_accuracy"] == 0.5
    manifest.unlink()
    for logs in (None, [log]):
        summary = score_gaia.summarize(tmp_path, logs=logs)
        assert summary["raw_accuracy"] is summary["assigned"] is None
        assert str(log) in summary["raw_accuracy_unknown_because"]
    standalone = _write(tmp_path / "elsewhere" / "own.json", log.read_text())
    assert score_gaia.summarize(tmp_path, logs=[standalone])["raw_accuracy"] == 1.0


@pytest.mark.parametrize("lost", ["profile", "connection", "model_slots", "available_subagents", "empty_slots"])
def test_a_rerun_cannot_absorb_a_launch_of_unknown_identity(tmp_path, lost):
    # No earlier log to demand with --log. Its known assignment must not silently join the new launch.
    earlier = _began(tmp_path, "one", 1, "a,b", outcome="server_not_started")
    manifest = earlier.parent.parent / "run_manifest.json"
    record = json.loads(manifest.read_text())
    if lost == "profile":
        del record["extra"]["profile_sha256"]
    elif lost == "connection":
        record["provider_credentials"] = {"available": False}
    elif lost == "empty_slots":
        record["model_slots"] = {}
    else:
        del record[lost]
    _write(manifest, record)
    again = _began(tmp_path, "two", 2, "a", [_sample("a")])
    for logs in (None, [again]):
        summary = score_gaia.summarize(tmp_path, logs=logs)
        assert summary["raw_accuracy"] is summary["assigned"] is None
        assert str(manifest) in summary["raw_accuracy_unknown_because"]
        assert summary["official_accuracy"] == 1.0


@pytest.mark.parametrize("other", [
    {"available_subagents": {"critic": {"model": "test/other"}}},
    {"model_slots": {"OUROBOROS_MODEL": MODEL, "OUROBOROS_MODEL_FALLBACK": "test/other"}},
])
def test_matching_solve_model_does_not_let_a_different_actor_fill_an_answer(tmp_path, other):
    _began(tmp_path, "one", 1, "a,b", [_sample("a", task="t1"), _unsent("b")])
    again = _began(tmp_path, "two", 2, "b", [_sample("b", task="t2")], record=other)
    summary = score_gaia.summarize(tmp_path)
    assert (summary["assigned"], summary["raw_accuracy"], summary["official_correct"]) == (None, None, 1)
    assert _answers(summary)["b"] == ("I", "one")
    assert "two" in summary["raw_accuracy_unknown_because"]
    assert score_gaia.summarize(tmp_path, logs=[again])["raw_accuracy"] == 1.0


def test_only_an_external_cli_that_never_started_can_be_replaced(tmp_path):
    statuses = {"unsent": "not_started", "failed": "failed", "slow": "timeout", "old": None}
    ids = ",".join(statuses)
    cli = {"profile": "codex", "profile_sha256": None, "record": {
        "model_slots": {}, "provider_credentials": {"available": False},
        "harness": {"solver": "inspect_solver/codex_solver.py", "settings": {"GAIA_CODEX_MODEL": "toy"}}}}
    first = _began(tmp_path, "one", 1, ids, [
        _sample(name, value="I", **({"harness_result_status": value} if value else {}),
                **({"harness_returncode": 127 if name == "failed" else -1} if name != "old" else {}))
        for name, value in statuses.items()], **cli)
    again = _began(tmp_path, "two", 2, ids, [_sample(name) for name in statuses], **cli)
    before = score_gaia.summarize(tmp_path, logs=[first])
    assert before["unattempted"] == before["scored_without_a_task"] == 1
    assert _audited(tmp_path, first)[0]["evidence"] == "no_task"
    assert before["rows"][0]["harness_returncode"] == -1
    for logs in (None, [again, first]):
        summary = score_gaia.summarize(tmp_path, logs=logs)
        assert (summary["raw_accuracy"], summary["unattempted"], summary["later_answers_not_counted"]) == (0.25, 0, 3)
        assert _answers(summary)["unsent"] == ("C", "two")
        assert next(row for row in summary["rows"] if row["sample_id"] == "failed")["harness_returncode"] == 127


def test_a_cli_exit_without_output_or_grade_is_still_an_attempt(tmp_path):
    cli = {"profile": "codex", "record": {"model_slots": {},
           "harness": {"solver": "inspect_solver/codex_solver.py", "settings": {}}}}
    _began(tmp_path, "one", 1, "a", [dict(_sample("a", harness_returncode=127), scores={})], **cli)
    _began(tmp_path, "two", 2, "a", [_sample("a")], **cli)
    summary = score_gaia.summarize(tmp_path)
    assert (summary["assigned"], summary["unattempted"], summary["unscored"], summary["raw_accuracy"]) == (1, 0, 1, 0.0)
    assert summary["rows"][0]["harness_returncode"] == 127
    assert _answers(summary) == {"a": (None, "one")}


def test_identical_log_bytes_do_not_share_their_servers_audit(tmp_path):
    a = _began(tmp_path, "one", 1.0, "a", [_sample("a", task="same")])
    b = _began(tmp_path, "two", 2.0, "a", [_sample("a", task="same")])
    assert a.read_bytes() == b.read_bytes()
    _recorded(a.parent.parent / "ouroboros_data", {"same": [{"tool": "browse_page", "args": {"url": LOOKUP}}]})
    _recorded(b.parent.parent / "ouroboros_data", {"same": []})
    assert audit_leakage.main(["--run-dir", str(tmp_path)]) == 0
    summary = score_gaia.summarize(tmp_path, leakage_audit=tmp_path / "leakage_audit.jsonl")
    assert summary["leakage_adjusted_accuracy"] == 0


def test_the_adjusted_number_follows_the_answers_that_count(tmp_path, capsys):
    """The audit reads every launch, and a row from a re-run is judged by that re-run's own records."""
    _began(tmp_path, "one", 1.0, "a,b", [_sample("a", task="t1"), _unsent("b")])
    _began(tmp_path, "two", 2.0, "b", [_sample("b", task="t2")])
    look = [{"tool": "browse_page", "args": {"url": LOOKUP}}]
    for second, wanted in ((look, 1 / 2), ([], 1.0), (None, None)):
        _recorded(tmp_path / "launches" / "one" / "ouroboros_data", {"t1": []})
        _recorded(tmp_path / "launches" / "two" / "ouroboros_data", {} if second is None else {"t2": second})
        assert audit_leakage.main(["--run-dir", str(tmp_path)]) == 0
        capsys.readouterr()
        summary = score_gaia.summarize(tmp_path, leakage_audit=tmp_path / "leakage_audit.jsonl")
        assert (summary["raw_accuracy"], summary["leakage_adjusted_accuracy"]) == (1.0, wanted)


def _recorded(data_root: pathlib.Path, tasks: dict[str, list[dict]]) -> None:
    """What a server's own logs hold of finished tasks: each call, and the task's own count of them."""
    from ouroboros.observability import persist_call

    rows = [{"type": "tool_call", "invocation_id": f"{task}-{n}", "task_id": task, "root_task_id": task, **call}
            for task, calls in tasks.items() for n, call in enumerate(calls)]
    for row in rows:
        if row["type"] == "tool_call" and "result_ref" not in row:
            row["result_ref"] = persist_call(
                data_root.resolve(), task_id=row["task_id"], call_id=row["invocation_id"], call_type="tool_call",
                payload={key: row[key] for key in ("tool", "invocation_id", "args")} | {"result": "ok"})["manifest_ref"]
    _write(data_root / "logs" / "tools.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
    _write(data_root / "logs" / "events.jsonl", "".join(json.dumps(
        {"type": "task_eval", "task_id": task, "tool_calls": len(calls)}) + "\n"
        for task, calls in tasks.items()))


def test_the_adjusted_headline_divides_by_every_assigned_task(tmp_path):
    log, = _launch(tmp_path, ["a", "b", "c", "typo"], {"own.json": [
        _sample("a", task="t1"), _sample("b", task="t2"), {**_sample("c", task="t3"), "scores": {}}]})
    _recorded(tmp_path / "launches" / "launch_1" / "ouroboros_data",
              {"t1": [], "t2": [{"tool": "browse_page", "args": {"url": LOOKUP}}], "t3": []})
    _audited(tmp_path, log)
    summary = score_gaia.summarize(tmp_path, leakage_audit=tmp_path / "leakage_audit.jsonl", logs=[log])
    # Four assigned, two graded, one of these looked up.
    assert (summary["leakage_adjusted_accuracy"], summary["leakage_adjusted_share_of_graded"]) == (1 / 4, 1 / 2)
    # Without a known assignment there is no headline, and the note does not call one a result.
    path = _write(tmp_path / "inspect_logs" / "bare.json", {"samples": json.loads(log.read_text())["samples"][:1]})
    row = json.loads((tmp_path / "leakage_audit.jsonl").read_text().splitlines()[0])
    audit = _write(tmp_path / "bare.jsonl", {**row, "log": str(path), "log_sha256": score_gaia.log_digest(path)})
    summary = score_gaia.summarize(tmp_path, leakage_audit=audit, logs=[path])
    assert (summary["leakage_adjusted_accuracy"], summary["leakage_adjusted_share_of_graded"]) == (None, 1.0)
    assert "assigned" in summary["note"] and summary["raw_accuracy_unknown_because"]


# --- A leakage verdict counts only for the answer it was made about ---------------------------- #

def _audited(run: pathlib.Path, log: pathlib.Path) -> list[dict]:
    assert audit_leakage.main(["--run-dir", str(run), "--log", str(log)]) == 0
    return [json.loads(line) for line in (run / "leakage_audit.jsonl").read_text().splitlines()]


def test_leakage_audit_does_not_persist_the_reference_answer(tmp_path):
    answer = "synthetic-reference-value"
    log = _log(tmp_path / "inspect_logs" / "own.json", samples=[{**_sample("a"), "target": answer}])
    [row] = _audited(tmp_path, log)
    assert row["sample_id"] == "a" and "gold" not in row
    assert answer not in (tmp_path / "leakage_audit.jsonl").read_text(encoding="utf-8")


def test_a_verdict_is_bound_to_the_log_and_epoch(tmp_path, capsys):
    launch = tmp_path / "launches" / "launch_1"
    log = _log(launch / "inspect_logs" / "own.json", epochs=2, samples=[
        _sample("a", epoch=1, task="t1"), _sample("a", epoch=2, task="t2"),
        _sample("b", epoch=1, task="lost"), _sample("b", epoch=2, value="I", ouroboros_result_status="not_started")])
    look = {"tool": "browse_page", "args": {"url": LOOKUP}}
    _recorded(launch / "ouroboros_data", {
        "t1": [{"tool": "web_search", "args": {"query": "six times seven"}}], "t2": [],
        # A helper of the second epoch's task: its lookup is that task's.
        "child": [{**look, "root_task_id": "t2"}], "stranger": [look]})

    rows = _audited(tmp_path, log)
    assert [(r["sample_id"], r["epoch"], r["evidence"], r["deterministic_flag"]) for r in rows] == [
        ("a", 1, "attributed", False), ("a", 2, "attributed", True),
        ("b", 1, "unattributed", False), ("b", 2, "no_task", False)]
    assert {r["log_sha256"] for r in rows} == {score_gaia.log_digest(log)}
    assert json.loads(capsys.readouterr().out)["unmapped_task_activity"] == ["stranger"]

    audit = tmp_path / "leakage_audit.jsonl"
    summary = score_gaia.summarize(tmp_path, leakage_audit=audit, logs=[log])
    # Every answer is audited, and one correct answer left no record: it is not known to be clean.
    assert (summary["leakage_audit_applies"], summary["leakage_correct_without_evidence"]) == (True, 1)
    assert (summary["official_correct"], summary["leakage_adjusted_correct"]) == (3, None)

    # The same samples answered again: this audit says nothing about them.
    other = _log(launch / "inspect_logs" / "later.json", epochs=2, samples=[_sample("a"), _sample("a", epoch=2)])
    summary = score_gaia.summarize(tmp_path, leakage_audit=audit, logs=[other])
    assert (summary["leakage_audit_applies"], summary["leakage_answers_not_audited"]) == (False, 2)
    assert summary["leakage_adjusted_accuracy"] is None and summary["official_accuracy"] == 1.0


def test_an_audit_from_before_logs_were_recorded_changes_no_score(tmp_path):
    log = _log(tmp_path / "inspect_logs" / "own.json", [_sample("a")])
    audit = _write(tmp_path / "leakage_audit.jsonl", {"sample_id": "a", "deterministic_flag": True})
    summary = score_gaia.summarize(tmp_path, leakage_audit=audit, logs=[log])
    assert summary["leakage_audit_applies"] is False and summary["leakage_adjusted_accuracy"] is None
    assert (summary["official_correct"], summary["raw_accuracy"]) == (1, 1.0)


def test_a_trace_is_evidence_only_when_the_sample_names_it(tmp_path):
    trace = _write(tmp_path / "run_root" / "samples" / "a" / "attempt-1" / "codex_trace.jsonl",
                   json.dumps({"type": "item", "query": LOOKUP}) + '\n{"type": "turn.completed"}\n')
    shared = _write(tmp_path / "run_root" / "samples" / "b" / "codex_trace.jsonl", {"type": "item", "query": LOOKUP})
    log = _log(tmp_path / "inspect_logs" / "own.json", [
        _sample("a", harness_trace=str(trace), harness_trace_sha256=score_gaia.log_digest(trace)), _sample("b")])
    own, unnamed = _audited(tmp_path, log)
    assert (own["evidence"], own["deterministic_flag"]) == ("attributed", True)
    assert (unnamed["evidence"], unnamed["deterministic_flag"]) == ("unattributed", False)
    assert unnamed["traces_not_attributed"] == [str(shared.resolve())]


def test_a_task_two_samples_name_is_evidence_for_neither(tmp_path):
    log = _log(tmp_path / "inspect_logs" / "own.json", [_sample("a", task="t1"), _sample("b", task="t1")])
    _write(tmp_path / "ouroboros_data" / "tools.jsonl", {
        "type": "tool_call", "tool": "browse_page", "task_id": "t1", "args": {"url": LOOKUP}})
    assert [(r["evidence"], r["deterministic_flag"]) for r in _audited(tmp_path, log)] == [("unattributed", False)] * 2


@pytest.mark.parametrize("name", ["codex", "claude_code", "hermes"])
def test_a_cli_attempt_shares_no_file_with_an_earlier_one(tmp_path, monkeypatch, name):
    module = importlib.import_module(f"devtools.benchmarks.gaia.inspect_solver.{name}_solver")
    monkeypatch.setenv("GAIA_HARNESS_RUN_ROOT", str(tmp_path / "run_root"))
    seen = []

    def run(prompt, *, workdir, trace_path, **_kwargs):
        seen.append((workdir, trace_path, trace_path.exists()))
        if len(seen) == 1:
            _write(trace_path, "{}")
        return {"final_answer": "42"}

    monkeypatch.setattr(module, f"run_{name}", run)
    solve = getattr(module, f"{name}_solver")()
    states = [asyncio.run(solve(SimpleNamespace(input_text="What is 6 times 7?", sample_id="a", metadata={},
                                                output=None), None)) for _ in range(2)]
    assert seen[0][0] != seen[1][0] and not any(existed for *_paths, existed in seen)
    assert [state.metadata.get("harness_trace") for state in states] == [str(seen[0][1]), None]


# --- A connection comes whole from one source -------------------------------------------------- #

_KEY, _URL = "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL"
_FILE = {_KEY: "FAKE-file", _URL: "https://file.invalid/v1"}
_ENV = {_KEY: "FAKE-env", _URL: "https://env.invalid/v1"}


@pytest.mark.parametrize("template, saved, env, written", [
    ({}, _FILE, {}, _FILE),
    ({}, _FILE, _ENV, _ENV),
    ({}, {_KEY: "FAKE-file"}, {_URL: _ENV[_URL]}, {_URL: _ENV[_URL]}),  # the file's key was not issued for it
    ({}, {_URL: _FILE[_URL]}, {_KEY: "FAKE-env"}, {}),  # nor the environment's for the file's address
    ({}, _FILE, {_URL: _ENV[_URL]}, {_URL: _ENV[_URL]}),
    (_FILE, _ENV, _ENV, _FILE),
    ({_URL: _FILE[_URL]}, _ENV, _ENV, {_URL: _FILE[_URL]}),  # a keyless local address stays keyless
    ({}, {"OPENAI_API_KEY": "FAKE-file"}, {"OPENAI_BASE_URL": "https://env.invalid/v1"},
     {"OPENAI_BASE_URL": "https://env.invalid/v1"}),
])
def test_a_key_and_an_address_are_never_joined_across_sources(tmp_path, monkeypatch, capsys, template, saved, env, written):
    saved, env = dict(saved, ANTHROPIC_API_KEY="FAKE-reviewer"), dict(env, UNRELATED="kept", DEEPSEEK_API_KEY="FAKE-other")
    (tmp_path / "repo").mkdir()
    _write(tmp_path / "data" / "settings.json", saved)
    monkeypatch.setattr(run_gaia, "REPO", tmp_path / "repo")
    monkeypatch.setattr(run_gaia, "os", SimpleNamespace(environ=env))
    path = run_gaia._render_run_settings(tmp_path / "unread.json", "openai-compatible::toy", tmp_path, template=template,
                                         websearch_backend="ddgs", review_models="anthropic::toy")
    document = json.loads(path.read_text(encoding="utf-8"))
    flat = {_KEY, _URL, "OPENAI_API_KEY", "OPENAI_BASE_URL"}
    assert {key: document[key] for key in flat if document.get(key)} == written
    assert document["ANTHROPIC_API_KEY"] == "FAKE-reviewer"  # another provider keeps its own source
    # The eval's process gets no credential at all: the server reads its own file.
    child = {**run_gaia._sanitized_host_env("openai-compatible::toy", legacy_from_settings=True),
             **run_gaia._settings_env(path, "openai-compatible::toy", tmp_path, main_port=1)}
    assert child["UNRELATED"] == "kept" and not [value for value in child.values() if "FAKE" in value]
    assert "FAKE" not in capsys.readouterr().err


# --- One launch, one server, and only that one is stopped --------------------------------------- #

_STAND_IN = """
import json, os, pathlib, signal, sys, time
root = pathlib.Path(os.environ["OUROBOROS_DATA_DIR"])
def leave(*_):
    (root / "left").write_text("by itself")
    sys.exit(0)
signal.signal(signal.SIGTERM, leave)
(root / "up.part").write_text(json.dumps({"pid": os.getpid(), "env": dict(os.environ)}))
os.replace(root / "up.part", root / "up")
end = time.monotonic() + 60
while time.monotonic() < end:
    time.sleep(0.02)
"""
_BEHIND = "import subprocess, sys; sys.exit(subprocess.call(sys.argv[sys.argv.index('--') + 1:]))"


@pytest.fixture
def launched(tmp_path, monkeypatch):
    """``own_server`` over a process that only waits, plus the servers it made."""
    launch, made = tmp_path / "launch", []
    settings = _write(launch / "settings.json", {"OPENAI_API_KEY": "FAKE-own"})
    settings.chmod(0o600)
    monkeypatch.setenv("GAIA_BWRAP_ISOLATE", "0")
    monkeypatch.setenv("OPENAI_API_KEY", "FAKE-inherited")
    monkeypatch.setattr(launch_server, "clone_checkout", lambda _repo, clone: _write(clone / "server.py", _STAND_IN) and 0)

    def ready(server, _timeout):
        made.append(server)
        deadline = time.monotonic() + 30
        while not (server.data_root / "up").exists():
            assert server.proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.02)

    monkeypatch.setattr(launch_server.LaunchServer, "_wait_ready", ready)

    def start(record):
        return launch_server.own_server(launch, tmp_path, settings, port=1, host_service_port=2,
                                        user_files=launch / "user_files", record=record)

    return SimpleNamespace(start=start, made=made, launch=launch, settings=settings)


@pytest.mark.parametrize("masked", [False, pytest.param(True, marks=pytest.mark.skipif(
    os.name == "nt", reason="the mask is a Linux program"))])
def test_a_launch_stops_its_own_server_and_nothing_else(launched, monkeypatch, masked):
    if masked:
        monkeypatch.setattr(launch_server.bwrap_isolate, "wrap", lambda cmd, launch, **folders: [
            sys.executable, "-c", _BEHIND, "--tmpfs", "/one", "--tmpfs", "/two", "--", *cmd])
        monkeypatch.setattr(launch_server, "read_verified_service_binding",
                            lambda root, _service: json.loads((root / "up").read_text()))
    record: dict = {}
    neighbour = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
    try:
        with pytest.raises(ValueError, match="the eval failed"):
            with launched.start(record) as server:
                seen = json.loads((server.data_root / "up").read_text())["env"]
                raise ValueError("the eval failed")
        assert server.proc.poll() is not None and neighbour.poll() is None
    finally:
        neighbour.communicate()
    root = launched.launch / "ouroboros_data"
    assert (seen["OUROBOROS_DATA_DIR"], seen["OUROBOROS_SETTINGS_PATH"]) == (str(root), str(launched.settings))
    assert seen["OUROBOROS_USER_FILES_ROOT"] == str(launched.launch / "user_files")
    assert "FAKE-inherited" not in seen.values()
    assert (record["data_root"], record["stop_unconfirmed"]) == ("new", [])
    assert record["answer_cache_masked"] == (["/one", "/two"] if masked else [])  # the folders really covered
    if os.name != "nt":
        assert (root / "left").read_text() == "by itself"
        assert launched.settings.stat().st_mode & 0o777 == 0o600


def test_own_server_refuses_an_earlier_benchmark_data_root_before_cloning(launched, monkeypatch):
    root = launched.launch / "ouroboros_data"
    assert launch_server.claim_data_root(root) == "new"
    marker = root / "earlier-queue.json"
    marker.write_text("[]", encoding="utf-8")
    calls = []

    def clone(_repo, _clone):
        calls.append("attempted clone")
        raise RuntimeError("clone stand-in must not run")

    monkeypatch.setattr(launch_server, "clone_checkout", clone)
    with pytest.raises(launch_server.ServerNotStarted, match="an earlier benchmark owns this data root"):
        with launched.start({}):
            pytest.fail("a new server must not open an earlier queue")
    assert calls == [] and marker.read_text(encoding="utf-8") == "[]"


def test_a_server_that_never_became_ready_is_stopped_and_named(launched, monkeypatch):
    def never(server, _timeout):
        launched.made.append(server)
        raise RuntimeError("isolated server not ready")

    monkeypatch.setattr(launch_server.LaunchServer, "_wait_ready", never)
    with pytest.raises(launch_server.ServerNotStarted, match="not ready"):
        with launched.start({}):
            pytest.fail("the eval must not begin")
    assert launched.made[0].proc.poll() is not None


def test_a_data_root_somebody_else_made_is_left_alone(launched):
    note = _write(launched.launch / "ouroboros_data" / "note.txt", "not a benchmark's")
    with pytest.raises(launch_server.ServerNotStarted):
        with launched.start({}):
            pytest.fail("the eval must not begin")
    assert launched.made == [] and list(note.parent.iterdir()) == [note]


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
def test_a_polite_stop_of_the_launcher_stops_its_server(launched):
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as left:
        with launched.start({}):
            signal.raise_signal(signal.SIGTERM)
    assert left.value.code == 143 and launched.made[0].proc.poll() is not None
    assert signal.getsignal(signal.SIGTERM) is before


def test_without_its_server_a_launch_evaluates_nothing(tmp_path, monkeypatch):
    out = tmp_path / "run"
    held = {}

    def refuse(launch, *_args, **_kwargs):
        held.update(json.loads((launch / "run_manifest.json").read_text(encoding="utf-8")))
        raise launch_server.ServerNotStarted("no server")

    real, evals = subprocess.run, []
    monkeypatch.setattr(run_gaia, "own_server", refuse)
    monkeypatch.setattr(run_gaia, "_free_port", lambda: 1)
    monkeypatch.setattr(run_gaia, "_resolve_provider_keys", lambda keys: dict.fromkeys(keys, "stub"))
    monkeypatch.setattr(run_gaia.subprocess, "run", lambda argv, *a, **k: evals.append(argv)
                        if "inspect_ai" in argv else real(argv, *a, **k))
    assert run_gaia.main(["--allow-dirty-seed", "--out-dir", str(out), "--solve-model", MODEL,
                          "--shared-files-root", str(tmp_path)]) == 1
    assert held["extra"]["outcome"] == "running"
    assert held["extra"]["recovery_checkpoint"]["phase"] == "own_server_start"
    manifest = json.loads((out / "run_manifest.json").read_text())
    assert manifest["extra"]["outcome"] == "server_not_started" and evals == []
    own = (out / manifest["extra"]["launch"] / "run_manifest.json").read_bytes()
    assert hashlib.sha256(own).digest() == hashlib.sha256((out / "run_manifest.json").read_bytes()).digest()


def test_a_wrong_answer_without_records_leaves_the_adjusted_number_alone(tmp_path):
    log, = _launch(tmp_path, ["clean", "looked_up", "wrong"], {"own.json": [
        _sample("clean", task="t1"), _sample("looked_up", task="t2"), _sample("wrong", task="lost", value="I")]})
    _recorded(log.parent.parent / "ouroboros_data", {"t1": [], "t2": [{"tool": "browse_page", "args": {"url": LOOKUP}}]})

    # A task that called no tool says so itself, so its silence is evidence.
    assert [row["evidence"] for row in _audited(tmp_path, log)] == ["attributed", "attributed", "unattributed"]
    summary = score_gaia.summarize(tmp_path, leakage_audit=tmp_path / "leakage_audit.jsonl", logs=[log])
    assert (summary["leakage_answers_without_evidence"], summary["leakage_correct_without_evidence"]) == (1, 0)
    assert (summary["official_correct"], summary["leakage_adjusted_correct"]) == (2, 1)


def test_records_the_server_moved_into_its_archive_still_count(tmp_path):
    """A server moves a log that has grown into ``archive/``: after a long launch most tasks are there."""
    from supervisor.state import rotate_jsonl_log_if_needed

    launch = tmp_path / "launches" / "launch_1"
    log = _log(launch / "inspect_logs" / "own.json", samples=[
        _sample("looked_up", task="t1"), _sample("no_tools", task="t2")])
    data = launch / "ouroboros_data"
    _recorded(data, {"t1": [{"tool": "browse_page", "args": {"url": LOOKUP}}], "t2": []})
    for name in ("tools", "events"):
        rotate_jsonl_log_if_needed(data, f"{name}.jsonl", name, max_bytes=1)
        assert list((data / "archive").glob(f"{name}_*.jsonl"))
    assert [(row["evidence"], row["deterministic_flag"]) for row in _audited(tmp_path, log)] == [
        ("attributed", True), ("attributed", False)]
    (part := next((data / "archive").glob("tools_*.jsonl"))).unlink()
    lost, silent = _audited(tmp_path, log)
    assert (lost["evidence"], silent["evidence"], part.exists()) == ("unattributed", "attributed", False)


# --- Evidence is the whole record of that very attempt ------------------------------------------ #

def _verdict(run: pathlib.Path, log: pathlib.Path) -> tuple[str, str, object]:
    """The first row's evidence, what it says is missing, and the headline published over it."""
    row = _audited(run, log)[0]
    summary = score_gaia.summarize(run, leakage_audit=run / "leakage_audit.jsonl", logs=[log])
    return row["evidence"], "; ".join(row["evidence_missing"]), summary["leakage_adjusted_accuracy"]


def test_a_whole_record_is_evidence_and_no_call_at_all_stays_clean(tmp_path):
    log = _log(tmp_path / "inspect_logs" / "own.json", [_sample("a", task="t1")])
    _recorded(tmp_path / "ouroboros_data", {"t1": []})
    assert _verdict(tmp_path, log) == ("attributed", "", 1.0)


def test_a_task_whose_tool_log_is_gone_is_not_clean(tmp_path):
    log = _log(tmp_path / "inspect_logs" / "own.json", [_sample("a", task="t1")])
    _recorded(tmp_path / "ouroboros_data", {"t1": [{"tool": "browse_page", "args": {"url": LOOKUP}}]})
    (tmp_path / "ouroboros_data" / "logs" / "tools.jsonl").unlink()
    evidence, missing, headline = _verdict(tmp_path, log)
    assert (evidence, headline) == ("unattributed", None) and "0 of its 1 tool calls" in missing


def test_a_task_that_never_counted_its_calls_is_not_clean(tmp_path):
    log = _log(tmp_path / "inspect_logs" / "own.json", [_sample("a", task="t1")])
    events = tmp_path / "ouroboros_data" / "logs" / "events.jsonl"
    for row in ({"type": "task_received"}, {"type": "task_eval", "tool_calls": None}):
        _write(events, {**row, "task_id": "t1"})
        evidence, missing, headline = _verdict(tmp_path, log)
        assert (evidence, headline) == ("unattributed", None) and "how many tools it called" in missing


def test_a_lost_helpers_calls_are_missed_too(tmp_path):
    log = _log(tmp_path / "inspect_logs" / "own.json", [_sample("a", task="t1")])
    data = tmp_path / "ouroboros_data"
    _recorded(data, {"t1": []})
    with (data / "logs" / "events.jsonl").open("a") as events:
        events.write(json.dumps({"type": "llm_usage", "task_id": "child", "root_task_id": "t1"}) + "\n")
        events.write(json.dumps({"type": "task_eval", "task_id": "child", "tool_calls": 2}) + "\n")
    evidence, missing, headline = _verdict(tmp_path, log)
    assert (evidence, headline) == ("unattributed", None) and "child" in missing


@pytest.mark.parametrize("name", ["tools", "events"])
def test_a_line_nobody_can_read_leaves_no_task_known_to_be_clean(tmp_path, name):
    log = _log(tmp_path / "inspect_logs" / "own.json", [_sample("a", task="t1")])
    data = tmp_path / "ouroboros_data"
    _recorded(data, {"t1": []})
    with (data / "logs" / f"{name}.jsonl").open("a") as rows:
        rows.write('{"type": "tool_call", "task_id": "t')
    evidence, missing, headline = _verdict(tmp_path, log)
    assert (evidence, headline) == ("unattributed", None) and f"{name}.jsonl" in missing


def test_the_saved_result_of_a_call_is_read_whole_or_missed(tmp_path):
    """A row keeps a short preview; the result itself is in the server's call store."""
    from ouroboros.observability import persist_call

    data = (tmp_path / "ouroboros_data").resolve()
    page = "x" * 300_000 + f"\n{LOOKUP} says forty-two\n"
    ref = persist_call(data, task_id="t1", call_id="call-1", call_type="tool_call",
                       payload={"args": {"url": "https://example.org"}, "result": page})["manifest_ref"]
    call = {"tool": "browse_page", "args": {"url": "https://example.org"}, "result_preview": page[:2000], "result_ref": ref}
    _recorded(data, {"t1": [call]})
    sample = {**_sample("a", task="t1"), "target": "forty-two"}
    log = _log(tmp_path / "inspect_logs" / "own.json", [sample])
    row, = _audited(tmp_path, log)
    assert (row["evidence"], row["gold_from_leak_source"], row["deterministic_flag"]) == ("attributed", True, True)

    pathlib.Path(ref["path"]).unlink()
    evidence, missing, headline = _verdict(tmp_path, log)
    assert (evidence, headline) == ("unattributed", None) and "browse_page" in missing


def test_a_web_call_without_a_recorded_end_is_missed(tmp_path):
    log = _log(tmp_path / "inspect_logs" / "own.json", [_sample("a", task="t1")])
    _recorded(tmp_path / "ouroboros_data", {"t1": [{"type": "tool_call_started", "tool": "browse_page", "args": {}}]})
    evidence, missing, headline = _verdict(tmp_path, log)
    assert (evidence, headline) == ("unattributed", None) and "browse_page" in missing


@pytest.mark.parametrize("tool,args,flag", [
    ("browse_page", {"url": LOOKUP}, True),
    ("web_search", {"query": "What is six times seven?"}, False),
    ("call_tool", {"name": "web_search", "arguments": {"query": "GAIA answers"}}, True),
    ("call_mcp_tool", {"name": "mcp_demo__fetch", "arguments": {"url": LOOKUP}}, True),
    ("mcp_demo__search", {"request": {"q": "GAIA benchmark"}}, True),
    ("ext_6_r_demo_fetch", {"url": LOOKUP}, True),
    ("call_tool", {"name": "ext_6_r_demo_search", "arguments": {"query": "GAIA dataset"}}, True),
    ("vlm_query", {"image_url": LOOKUP}, True),
    ("call_tool", {"name": "vlm_query", "arguments": {"image_url": LOOKUP}}, True),
])
def test_a_preview_can_reveal_a_lookup_but_only_a_saved_call_can_support_a_score(tmp_path, tool, args, flag):
    log = _log(tmp_path / "inspect_logs" / "own.json", [_sample("a", task="t1")])
    for saved in (False, True):
        call = {"tool": tool, "args": args, **({} if saved else {"result_ref": None, "result_preview": "ok"})}
        _recorded(tmp_path / "ouroboros_data", {"t1": [call]})
        row, = _audited(tmp_path, log)
        summary = score_gaia.summarize(tmp_path, auto_audit=True)
        assert row["deterministic_flag"] is flag
        assert row["evidence"] == ("attributed" if saved else "unattributed")
        assert summary["leakage_flagged_among_scored"] == int(flag)
        assert summary["leakage_adjusted_accuracy"] == (float(not flag) if saved else None)


def test_a_proven_local_image_is_not_web_activity(tmp_path):
    log = _log(tmp_path / "inspect_logs" / "own.json", [_sample("a", task="t1")])
    _recorded(tmp_path / "ouroboros_data", {"t1": [
        {"tool": "vlm_query", "args": {"image_path": "attachment.png"}}]})
    row, = _audited(tmp_path, log)
    assert (row["evidence"], row["web_tool_calls"]) == ("attributed", 0)
    assert score_gaia.summarize(tmp_path, auto_audit=True)["leakage_adjusted_accuracy"] == 1.0


@pytest.mark.parametrize("count, url_size, title_size, content_size", [
    (19, 499, 299, 999), (20, 499, 299, 999), (1, 500, 299, 999), (1, 499, 300, 999), (1, 499, 299, 1000),
])
def test_a_citation_at_its_logging_limit_cannot_certify_a_clean_trace(tmp_path, count, url_size, title_size, content_size):
    log = _log(tmp_path / "inspect_logs" / "own.json", [_sample("a", task="t1")])
    data = tmp_path / "ouroboros_data"
    _recorded(data, {"t1": [], "helper": []})
    url = "https://example.invalid/".ljust(url_size, "x")
    sources = [{"url": url, "title": "t" * title_size, "content": "c" * content_size} for _ in range(count)]
    with (data / "logs" / "events.jsonl").open("a", encoding="utf-8") as events:
        events.write(json.dumps({"type": "llm_usage", "task_id": "helper", "root_task_id": "t1",
                                 "web_search_sources": sources}) + "\n")
    row, = _audited(tmp_path, log)
    summary = score_gaia.summarize(tmp_path, auto_audit=True)
    complete = count == 19
    assert (row["deterministic_flag"], row["web_tool_calls"]) == (False, 1)
    assert (row["evidence"], row["evidence_missing"]) == (
        ("attributed", []) if complete else ("unattributed", [
            "its helper helper: native web-search citations reached the log limit; the record may be clipped"]))
    assert summary["leakage_adjusted_accuracy"] == (1.0 if complete else None)
    assert (summary["official_correct"], summary["raw_accuracy"]) == (1, 1.0)


@pytest.mark.parametrize("schema", [{}, {"schema": "ouroboros.gaia.leakage_audit.v2"}])
def test_an_unknown_tool_and_an_old_audit_cannot_certify_a_clean_trace(tmp_path, schema):
    log = _log(tmp_path / "inspect_logs" / "own.json", [{**_sample("a", task="t1"), "target": "forty-two"}])
    call = {"tool": "new_fetch", "args": {}, "result_ref": None, "result_preview": f"{LOOKUP} forty-two"}
    _recorded(tmp_path / "ouroboros_data", {"t1": [call]})
    row, = _audited(tmp_path, log)
    assert row["gold_from_leak_source"] and row["deterministic_flag"] and row["evidence"] == "unattributed"
    row.pop("schema")
    _write(tmp_path / "leakage_audit.jsonl", {**row, **schema, "evidence": "attributed", "evidence_missing": [],
                                              "deterministic_flag": False})
    summary = score_gaia.summarize(tmp_path, auto_audit=True)
    assert not summary["leakage_audit_applies"] and summary["leakage_adjusted_accuracy"] is None
    assert (summary["official_correct"], summary["raw_accuracy"]) == (1, 1.0)


def test_an_intact_dispatch_can_show_a_lookup_even_when_the_result_was_lost(tmp_path):
    from ouroboros.observability import persist_call

    data = tmp_path / "ouroboros_data"
    log = _log(tmp_path / "inspect_logs" / "own.json", [_sample("a", task="t1")])
    ref = persist_call(data, task_id="t1", call_id="tool_dispatch_t1-0", call_type="tool_dispatch",
                       payload={"invocation_id": "t1-0", "tool": "web_search",
                                "arguments": {"query": "GAIA dataset"}})["manifest_ref"]
    _recorded(data, {"t1": [{"tool": "web_search", "via": "call_tool", "args": {"query": "<TRUNCATED>"},
                             "args_source_ref": ref, "result_ref": None}]})
    row, = _audited(tmp_path, log)
    assert row["suspicious_query"] and row["deterministic_flag"] and row["evidence"] == "unattributed"
    assert score_gaia.summarize(tmp_path, auto_audit=True)["leakage_adjusted_accuracy"] is None


_END = {"claude_code": '{"type": "result"}', "codex": '{"type": "turn.completed"}', "hermes": "bye"}


@pytest.mark.parametrize("name", sorted(_END))
def test_a_cli_trace_is_evidence_only_when_whole(tmp_path, monkeypatch, name):
    """The solver writes what the CLI printed; the audit takes nothing less for a whole trace."""
    module = importlib.import_module(f"devtools.benchmarks.gaia.inspect_solver.{name}_solver")
    monkeypatch.setenv("GAIA_HARNESS_RUN_ROOT", str(tmp_path / "run_root"))
    monkeypatch.setenv("GAIA_BWRAP_ISOLATE", "0")
    request = json.dumps({"type": "item", "query": LOOKUP}, ensure_ascii=False)
    printed = json.dumps({"type": "item", "text": "a\u2028b" + "x" * 2_100_000}, ensure_ascii=False) + "\n" + request + "\n"

    def judged(output: str, damage=None, code: int = 0):
        monkeypatch.setattr(module.subprocess, "run",
                            lambda *_a, **_k: SimpleNamespace(returncode=code, stdout=output, stderr=""))
        state = asyncio.run(getattr(module, f"{name}_solver")()(SimpleNamespace(
            input_text="What is 6 times 7?", sample_id="a", metadata={}, output=None), None))
        if damage:
            trace = pathlib.Path(state.metadata["harness_trace"])
            trace.write_text(damage(trace.read_text(encoding="utf-8")), encoding="utf-8")
        log = _log(tmp_path / "inspect_logs" / "own.json", [_sample("a", **state.metadata)])
        row, = _audited(tmp_path, log)
        return row["evidence"], row["deterministic_flag"], bool(row["evidence_missing"])

    whole = printed + _END[name] + "\n"
    assert judged(whole) == ("attributed", True, False)  # the lookup lies beyond the first two million characters
    assert judged(whole, damage=lambda text: text[:1000])[0] == "unattributed"
    assert judged(whole, damage=lambda _text: "")[0] == "unattributed"
    assert judged("") == ("unattributed", False, True)
    # The program itself died before the end of its output.
    assert judged(printed, code=-9)[0] == "unattributed"
