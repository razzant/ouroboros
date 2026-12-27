#!/usr/bin/env python3
"""Summarize official GAIA inspect logs plus diagnostic lenient normalization."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import re
import sys
import unicodedata
from collections.abc import Iterable, Iterator

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.run_roots import ensure_file_output_outside_repo, latest_run_root, repo_root_from_devtools


def lenient_normalize(text: str) -> str:
    value = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", value).strip().lower()


LOG_SUFFIXES = (".json", ".eval")
LAUNCHES = "launches"  # <run>/launches/<launch>/: one folder per launch, its manifest never rewritten
LOG_FOLDER = "inspect_logs"
AUDIT_SCHEMA = "ouroboros.gaia.leakage_audit.v3"  # v2 could miss remote image calls or capped citations
# What the solver says of a sample whose files hold no readable task record. An answer Inspect scored
# for one of these is the empty string, never the model's own. ``not_started``: no task was sent;
# ``unreadable``: a record exists and cannot be read; for the others the files do not say.
NO_TASK_RESULT = frozenset({"not_started", "missing", "timeout", "unreadable"})
# A timeout may be a task that spent its own time limit, so it had its try and no re-run replaces it.
RERUN_REPLACES = NO_TASK_RESULT - {"timeout"}
ASSIGNED_NOTHING = frozenset({"dry_run", "refused"})
# With the models, helpers and the settings its server was given, what two launches must have had in common to be one run.
_RAN_WITH = ("profile", "disable_tools", "websearch_backend", "main_web_search", "main_web_search_engine", "max_turns",
             "effort", "max_workers", "sample_timeout_sec", "split", "answer_cache_isolation_requested")
_PURSE = "TOTAL_BUDGET"  # one launch's money, and a spent one is a reason to come back: no condition of the answers


def _manifest(run_dir: pathlib.Path) -> dict | None:
    """This run's manifest; ``None`` for a legacy folder without one, ``ValueError``/``OSError`` if unreadable."""
    try:
        return json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def log_digest(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect_log_files(folder: pathlib.Path) -> list[pathlib.Path]:
    try:
        return sorted(p.resolve() for p in folder.iterdir() if p.is_file() and p.suffix in LOG_SUFFIXES)
    except OSError:
        return []


def _launch(path: pathlib.Path, run_dir: pathlib.Path) -> dict:
    """The launch this manifest records: ``{manifest, record, logs, run_dir}``.

    One that was killed names no log; the ones in its own folder are still its own."""
    record = _manifest(path.parent)
    logs = {(run_dir / str(name)).resolve() for name in record["extra"]["inspect_eval"]["log_files"]}
    if not logs and path.parent != run_dir:
        logs = set(inspect_log_files(path.parent / LOG_FOLDER))
    return {"manifest": path, "record": record, "logs": logs, "run_dir": run_dir}


def _bare(log: pathlib.Path) -> dict:
    """A log no launch claims. Only a standalone log can establish its own assignment."""
    return {"manifest": None, "record": {}, "logs": {log}, "run_dir": run_dir_of(log)}


def _managed(log: pathlib.Path) -> bool:
    return log.parent.name == LOG_FOLDER and log.parent.parent.parent.name == LAUNCHES


def launch_of(run_dir: pathlib.Path, log: pathlib.Path) -> dict | None:
    """The launch that wrote ``log``, by its own manifest; ``None``: no launch of this run claims the log.

    A later launch into the same folder replaces ``<run>/run_manifest.json`` and never the manifest in a
    launch's own folder, so those are asked first."""
    for path in [*sorted((run_dir / LAUNCHES).glob("*/run_manifest.json")), run_dir / "run_manifest.json"]:
        try:
            launch = _launch(path, run_dir)
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if log in launch["logs"]:
            return launch
    return None


def run_launches(run_dir: pathlib.Path) -> list[dict]:
    """Every launch into this folder, those without a log too; without any manifest, the only log it holds.

    One record that cannot be read stops the count: the launch behind it would vanish unseen."""
    run_dir = run_dir.resolve()
    current, paths = run_dir / "run_manifest.json", sorted((run_dir / LAUNCHES).glob("*/run_manifest.json"))
    try:
        record = _manifest(run_dir)
        own = str(((record or {}).get("extra") or {}).get("launch") or "")
        if record is not None and run_dir / own / "run_manifest.json" not in paths:  # else a copy of one of them
            paths.append(current)
        launches = []
        for current in paths:
            launches.append(_launch(current, run_dir))
    except (OSError, ValueError, AttributeError) as exc:
        raise SystemExit(f"cannot read a GAIA run manifest at {current}") from exc
    except (KeyError, TypeError) as exc:
        raise SystemExit(f"the GAIA manifest at {current} does not identify its Inspect logs") from exc
    if paths:
        return launches
    found = inspect_log_files(run_dir / LOG_FOLDER)
    if len(found) > 1:
        raise SystemExit("several Inspect logs and no manifest that names this run's own; pass the ones to score "
                         f"with --log: {', '.join(p.name for p in found)}")
    return [_bare(log) for log in found]


def run_logs(run_dir: pathlib.Path) -> list[pathlib.Path]:
    """The Inspect logs of every launch into this folder."""
    return sorted({log for launch in run_launches(run_dir) for log in launch["logs"]})


def _extra(launch: dict, key: str) -> object:
    return (launch["record"].get("extra") or {}).get(key)


def _began(launch: dict, read: dict[pathlib.Path, dict]) -> float | None:
    """When this launch started, by its own record, else by its logs'; ``None`` when neither says."""
    try:
        return float(launch["record"]["created_at_unix"])
    except (KeyError, TypeError, ValueError):
        pass
    times = []
    for path in launch["logs"] & read.keys():
        try:
            created = str(read[path]["eval"]["created"]).replace("Z", "+00:00")
            times.append(datetime.datetime.fromisoformat(created).timestamp())
        except (KeyError, TypeError, ValueError):
            continue
    return min(times, default=None)


def _given(launch: dict) -> dict:
    """The settings its server was given, by name and value; empty in a manifest from before they were recorded."""
    source = launch["record"].get("settings_source") or {}
    chosen = {key: entry.get("value") for key, entry in (source.get("deviations") or {}).items()}
    given = {**(source.get("carried_first_save_values") or {}), **(source.get("implied_by_deviations") or {}), **chosen}
    return {key: value for key, value in given.items() if key != _PURSE}


def _said(launch: dict, read: dict[pathlib.Path, dict]) -> set[str]:
    """What the launch's logs themselves say was run: the solver (wherever its checkout lay), model and task arguments."""
    specs = [read[path]["eval"] for path in launch["logs"] & read.keys() if isinstance(read[path].get("eval"), dict)]
    said = [[str(spec.get("solver") or "").replace("\\", "/").rsplit("/", 1)[-1],
             *(spec.get(key) or None for key in ("solver_args", "model", "task_args"))] for spec in specs]
    return {json.dumps(words, sort_keys=True) for words in said if any(words)}


def _connection_digest(launch: dict) -> str | None:
    """The server's actual grants, including named connections, distinct from what the profile asked for."""
    keys = launch["record"].get("provider_credentials") or {}
    if (keys.get("available") is not True or not isinstance(keys.get("granted"), dict)
            or not isinstance(keys.get("granted_connections"), list)):
        return None
    grants = [keys.get(key) for key in ("granted", "granted_connections", "runtime_granted")]
    return hashlib.sha256(json.dumps(grants, sort_keys=True).encode()).hexdigest()


def _one_run(first: dict, other: dict, read: dict[pathlib.Path, dict]) -> bool | None:
    """Whether both launches measured the same thing. Only standalone logs can substitute Inspect's own
    description for launch records. Missing identity is a gap, including between two old servers."""
    if first is other:
        return True
    if not (first["record"] and other["record"]):
        if first["record"] or other["record"] or any(map(_managed, first["logs"] | other["logs"])):
            return None
        ours, theirs = _said(first, read), _said(other, read)
        return ours == theirs if ours and theirs else None

    # Outside CLIs record their solver and settings instead of starting an Ouroboros server.
    harnesses = [launch["record"].get("harness") or {} for launch in (first, other)]
    if all(h.get("solver") for h in harnesses) and harnesses[0]["solver"] != harnesses[1]["solver"]:
        return False
    outside = all(h.get("solver") and isinstance(h.get("settings"), dict) for h in harnesses)
    if not outside:
        profile, again_profile = (_extra(launch, "profile_sha256") for launch in (first, other))
        connection, again_connection = map(_connection_digest, (first, other))
        if not (profile and again_profile and connection and again_connection):
            return None
        if profile != again_profile or connection != again_connection:
            return False

    ran, again = (launch["record"].get("extra") or {} for launch in (first, other))
    same = harnesses[0] == harnesses[1] and all(ran.get(key) == again.get(key) for key in (*_RAN_WITH, "solve_model"))
    if _given(first) and _given(other):
        same = same and _given(first) == _given(other)
    if not same or outside:
        return same
    actors = [(launch["record"].get("model_slots"), launch["record"].get("available_subagents"))
              for launch in (first, other)]
    # A real server has at least a Main slot. An explicitly empty helper roster is valid;
    # a missing one is not known to be empty, even if the solve model and profile agree.
    if any(not isinstance(slots, dict) or not slots or not isinstance(helpers, dict) for slots, helpers in actors):
        return None
    return actors[0] == actors[1]


def _unclaimed(run_dir: pathlib.Path, launches: list[dict]) -> list[pathlib.Path]:
    """Logs no launch names, including those whose launch lost its manifest."""
    folders = [run_dir / LOG_FOLDER, *(run_dir / LAUNCHES).glob(f"*/{LOG_FOLDER}")]
    claimed = {log for launch in launches for log in launch["logs"]}
    return sorted(log for folder in folders for log in inspect_log_files(folder) if log not in claimed)


def _continued(named: list[dict], read: dict[pathlib.Path, dict]) -> Iterator[dict]:
    """The earlier launches of the same run that had some of the named ones' tasks before and were not named."""
    for run_dir in {launch["run_dir"] for launch in named}:
        later = [item for item in named if item["run_dir"] == run_dir]
        if not any(item["manifest"] for item in later):
            continue  # a standalone log selected by hand, with no launch history
        beside = run_launches(run_dir)
        for launch in [*beside, *map(_bare, _unclaimed(run_dir, beside))]:
            if launch["logs"] & read.keys() or _extra(launch, "outcome") in ASSIGNED_NOTHING:
                continue
            if launch["manifest"] and all(item["manifest"] and _one_run(launch, item, read) is False for item in later):
                continue
            own = {**read, **{path: read_log(path) for path in launch["logs"]}}
            for path in launch["logs"]:
                if (digest := _recorded_digest(launch, path)) and digest != log_digest(path):
                    raise SystemExit(f"earlier Inspect log changed since launch: {path}")
            tasks, began = _assignment(launch, own), _began(launch, own)
            for item in later:
                at = _began(item, read)
                if at is None and not any(map(_managed, item["logs"])):
                    continue  # a legacy log with no launch time
                if at is not None and began is not None and began > at:
                    continue
                if tasks is not None and not tasks & (_assignment(item, read) or set()):
                    continue
                same = _one_run(launch, item, own)
                if same is None:
                    raise SystemExit(f"cannot compare the profile and connection of {_name(launch)} with {_name(item)}")
                if same:
                    yield launch
                    break


def _asked(launch: dict) -> dict:
    """The selection a launch asked Inspect for, from the command it recorded."""
    argv = [str(part) for part in launch["record"].get("argv") or []]
    flags = dict(zip(argv, argv[1:]))
    return {"tasks": sorted(part for part in argv if part.startswith(("subset=", "split="))),
            "limit": int(flags.get("--limit") or 0), "epochs": int(flags.get("--epochs") or 1)}


def _assignment(launch: dict, read: dict[pathlib.Path, dict]) -> set[tuple[str, int]] | None:
    """The samples and epochs this launch was to answer; ``None`` when neither it nor its logs name them.

    An id the launch named itself (``--sample-id``) and Inspect did not select was never tried: it stays."""
    own = [read[path] for path in launch["logs"] if path in read]
    selected = [_planned_samples(data) for data in own]
    selection = (_extra(launch, "selection") or {}).get("by")
    by_id = selection == "sample_id"
    if any(map(_managed, launch["logs"])) and (
            selection not in ("sample_id", "limit") or (by_id and not launch["record"].get("requested_task_ids"))):
        return None
    if None in selected or not (own or by_id):
        return None
    epochs = max(map(_epochs, own), default=_asked(launch)["epochs"])
    named = launch["record"].get("requested_task_ids") or [] if by_id else []
    return set().union(*selected, _pairs(map(str, named), epochs))


def _recorded_digest(launch: dict | None, log: pathlib.Path) -> str:
    try:
        recorded, home = launch["record"]["extra"]["inspect_eval"]["log_sha256"], launch["run_dir"]
        return next((str(value) for name, value in recorded.items() if (home / name).resolve() == log), "")
    except (KeyError, TypeError, AttributeError):
        return ""  # a launch from before digests were recorded, or one that did not finish


def run_dir_of(log: pathlib.Path) -> pathlib.Path:
    """The run a log lies in: ``<run>/launches/<launch>/inspect_logs/x`` or the earlier ``<run>/inspect_logs/x``."""
    parents = log.resolve().parents
    return parents[3] if len(parents) > 3 and _managed(log) else parents[min(1, len(parents) - 1)]


def selected_sample_ids(data: dict) -> list[str] | None:
    """The dataset ids Inspect recorded as this eval's selection; ``None`` when the log names none."""
    spec = data.get("eval") if isinstance(data.get("eval"), dict) else {}
    dataset = spec.get("dataset") if isinstance(spec.get("dataset"), dict) else {}
    ids = dataset.get("sample_ids")
    return [str(i) for i in ids] if isinstance(ids, list) else None


def _epochs(data: dict) -> int:
    config = data["eval"].get("config") if isinstance(data["eval"].get("config"), dict) else {}
    return int(config.get("epochs") or 1)


def _pairs(ids: Iterable[str], epochs: int) -> set[tuple[str, int]]:
    return {(name, epoch) for name in ids for epoch in range(1, epochs + 1)}


def _planned_samples(data: dict) -> set[tuple[str, int]] | None:
    """The answers this eval was to score, by its own log: every selected sample in every epoch."""
    ids = selected_sample_ids(data)
    if ids is None:
        return None
    epochs = _epochs(data)
    selected = set(ids)
    seen = set()
    if len(ids) != len(selected) or epochs < 1:
        raise SystemExit("ambiguous Inspect selection")
    for sample in data.get("samples") or []:
        key = (str(sample.get("id")), int(sample.get("epoch") or 1))
        if key in seen or key[0] not in selected or not 1 <= key[1] <= epochs:
            raise SystemExit("duplicate or unassigned sample/epoch in Inspect log")
        seen.add(key)
    return _pairs(ids, epochs)


def read_log(path: pathlib.Path) -> dict:
    """One Inspect log as its JSON object. An unreadable one stops the count: a score that silently
    skipped it would have a different denominator."""
    try:
        if path.suffix == ".eval":
            from inspect_ai.log import read_eval_log

            data = read_eval_log(str(path)).model_dump(mode="json")
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - every failure to read is the same refusal
        raise SystemExit(f"cannot read the Inspect log {path}: {type(exc).__name__}") from exc
    if not isinstance(data, dict):
        raise SystemExit(f"cannot read the Inspect log {path}: not an object")
    return data


def _rows_from_inspect_json(data: dict, path: pathlib.Path) -> list[dict]:
    samples = data.get("samples")
    if not isinstance(samples, list):
        return []
    rows = []
    for sample in samples:
        if not isinstance(sample, dict):
            continue
        output = sample.get("output")
        if isinstance(output, dict):
            answer = output.get("completion") or output.get("text") or output.get("answer")
        else:
            answer = output
        metadata = sample.get("metadata") if isinstance(sample.get("metadata"), dict) else {}
        returncode = metadata.get("harness_returncode")
        task = metadata.get("ouroboros_task") if isinstance(metadata.get("ouroboros_task"), dict) else {}
        score = None
        scores = sample.get("scores")
        if isinstance(scores, dict) and scores:
            first = next(iter(scores.values()))
            if isinstance(first, dict):
                score = first.get("value", first.get("score", first.get("correct")))
            else:
                score = first
        rows.append({
            "path": str(path),
            "sample_id": str(sample.get("id")) if sample.get("id") is not None else "",
            "epoch": int(sample.get("epoch") or 1),
            # Where the answer came from: the attempt's own result file and the task it names.
            "result_json": metadata.get("ouroboros_result_json"),
            "task_id": task.get("task_id"),
            "raw_answer": answer,
            "local_normalized": lenient_normalize(str(answer or "")),
            "official_score": score,
            # One of ``NO_TASK_RESULT``: an "incorrect" here is not the model's answer.
            "result_status": metadata.get("ouroboros_result_status", metadata.get("harness_result_status")),
            **({"harness_returncode": returncode} if type(returncode) is int else {}),
            # The task record's own word: "" none, a code, or "unknown" where no record says.
            "provider_failure": task.get("provider_failure", "unknown"),
        })
    return rows


def _rows_from_eval_logs(logs: dict[pathlib.Path, dict]) -> list[dict]:
    return [row for path, data in logs.items() for row in _rows_from_inspect_json(data, path)]


def _leakage_verdicts(audit_path: pathlib.Path, digests: dict[str, str]) -> dict[tuple[str, str, int], dict]:
    """Rows for these exact logs. Identical Inspect bytes can refer to different servers' evidence.

    A row that names no log (an audit from before logs were recorded) speaks of no answer."""
    verdicts: dict[tuple[str, str, int], dict] = {}
    try:
        lines = audit_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return verdicts
    for line in lines:
        try:
            row = json.loads(line)
            if row["schema"] != AUDIT_SCHEMA:
                continue
            log, digest = row["log"], row["log_sha256"]
            if digests.get(log) == digest and type(row["deterministic_flag"]) is bool:
                verdicts[(log, str(row["sample_id"]), int(row["epoch"]))] = row
        except (ValueError, KeyError, TypeError):
            continue
    return verdicts


def _leakage_adjustment(audit_paths: list[pathlib.Path], scored: list[tuple[dict, bool]], digests: dict[str, str],
                        assigned: int | None) -> dict:
    """The adjusted numbers, or ``None`` for each while a counted answer is not known to be clean.

    The audit has to cover every scored answer, and every correct one needs evidence. A wrong answer
    adds nothing to the adjusted number, whatever its records say."""
    verdicts = {}
    for path in audit_paths:
        for identity, verdict in _leakage_verdicts(path, digests).items():
            # A combined audit may hold an older copy. The log's own run takes
            # precedence in either order. An explicit audit is the only path.
            if identity not in verdicts or run_dir_of(pathlib.Path(identity[0])) == path.parent:
                verdicts[identity] = verdict
    found = [(verdicts.get((row["path"], row["sample_id"], row["epoch"])), value) for row, value in scored]
    covered = sum(verdict is not None for verdict, _value in found)
    # Audited, but no record could be tied to this very attempt: neither clean nor flagged.
    lost = [value for verdict, value in found if verdict is not None and verdict.get("evidence") != "attributed"
            and (value or verdict.get("evidence") != "no_task")]
    out: dict = {
        "leakage_audit_path": str(audit_paths[0]) if len(audit_paths) == 1 else None,
        "leakage_audit_paths": list(map(str, audit_paths)),
        "leakage_audit_applies": bool(found) and covered == len(found),
        "leakage_answers_not_audited": len(found) - covered,
        "leakage_answers_without_evidence": len(lost), "leakage_correct_without_evidence": sum(lost),
        "leakage_flagged_among_scored": None, "leakage_adjusted_correct": None,
        "leakage_adjusted_accuracy": None, "leakage_adjusted_share_of_graded": None,
    }
    if out["leakage_audit_applies"]:
        flagged = [bool(verdict.get("deterministic_flag")) for verdict, _value in found]
        out["leakage_flagged_among_scored"] = sum(flagged)
        if out["leakage_correct_without_evidence"]:
            return out
        correct = sum(value and not flag for (_verdict, value), flag in zip(found, flagged))
        out.update(leakage_adjusted_correct=correct,
                   leakage_adjusted_accuracy=correct / assigned if assigned else None,
                   leakage_adjusted_share_of_graded=correct / len(found))
    return out


def official_score_value(score: object) -> bool | None:
    if isinstance(score, bool):
        return score
    if isinstance(score, (int, float)):
        return bool(score)
    if isinstance(score, str):
        value = score.strip().lower()
        if value in {"c", "correct", "true", "1"}:
            return True
        if value in {"i", "incorrect", "false", "0"}:
            return False
    return None


def _had_its_try(row: dict) -> bool:
    """Whether this row is an answer or a spent attempt, so that no re-run may replace it."""
    if "harness_returncode" in row:
        return row.get("result_status") != "not_started"
    if row.get("result_status") is None:  # nothing came back at all: no answer, no score, no word of a task
        return row.get("official_score") is not None or bool(row.get("raw_answer"))
    return row["result_status"] not in RERUN_REPLACES


def _rows_that_count(rows: list[dict], order: dict[str, tuple[int, float | None]]) -> tuple[list[dict], int]:
    """``(one row per sample and epoch, how many later answers that leaves out)``: the first one that had
    its try, else the first."""
    tries: dict[object, list[dict]] = {}
    for number, row in enumerate(sorted(rows, key=lambda row: order.get(row["path"], (0, None))[0])):
        key = (row.get("sample_id"), row.get("epoch") or 1) if row.get("sample_id") else number
        tries.setdefault(key, []).append(row)
    left_out = 0
    for key, found in tries.items():
        began = [order.get(row["path"], (0, None))[1] for row in found]
        if len(found) > 1 and (None in began or len(set(began)) < len(began)):
            raise SystemExit(f"cannot tell which answer to {key[0]} came first: {', '.join(row['path'] for row in found)}")
        place = next((n for n, row in enumerate(found) if _had_its_try(row)), 0)
        left_out += sum(_had_its_try(row) for row in found[place + 1:])
        found[:] = [found[place]]
    return [row for found in tries.values() for row in found], left_out


def _name(launch: dict) -> str:
    return str(launch["manifest"] or min(launch["logs"]))


def _unknown_assignment(counted: list[dict], assignments: list[set | None], left_out: list[dict],
                        unclaimed: list[pathlib.Path], read: dict[pathlib.Path, dict]) -> str:
    """Why these launches have no denominator; empty when they have one."""
    if unclaimed:
        return f"no launch manifest records the assignment of these logs: {', '.join(map(str, unclaimed))}"
    if left_out:
        return ("not known to be the same run (model, settings, profile, connection or web mode differ or are unknown); "
                f"score each run by its own --log: {', '.join(map(_name, left_out))}")
    # A launch assigned its tasks to all its logs together, so a part of them has no denominator.
    absent = sorted(str(log) for launch in counted for log in launch["logs"] - read.keys())
    if absent:
        return f"not every log of a launch is scored; add with --log: {', '.join(absent)}"
    known = [_asked(launch) for launch, assigned in zip(counted, assignments) if assigned is not None]
    for launch, assigned in zip(counted, assignments):
        if assigned is None and launch["logs"]:
            return f"the launch assignment or Inspect selection is missing: {_name(launch)}"
        asked = _asked(launch)  # a launch without a log: the same selection run again says which ids it took
        if assigned is None and not (asked["limit"] and any(
                asked["tasks"] == other["tasks"] and asked["limit"] <= other["limit"]
                and asked["epochs"] <= other["epochs"] for other in known)):
            return f"no log names the tasks of this launch, and no launch ran its selection again: {launch['manifest']}"
    return "" if any(assignments) else "no launch here assigned a task"


def summarize(run_dir: pathlib.Path, leakage_audit: pathlib.Path | None = None,
              logs: list[pathlib.Path] | None = None, *, auto_audit: bool = False) -> dict:
    """The score of one run: a launch and its re-runs, over everything they were assigned, each answer once.

    ``logs`` names what to score; without it every launch into ``run_dir`` is asked for."""
    run_dir = run_dir.resolve()
    if logs:
        paths = [path.resolve() for path in logs]
        if len(set(paths)) != len(paths):
            raise SystemExit("duplicate Inspect log")
        # The logs may come from several runs: each is asked for in its own, then in the one named here.
        found = [launch_of(run_dir_of(path), path) or launch_of(run_dir, path) or _bare(path) for path in paths]
        unclaimed = [path for path, launch in zip(paths, found) if _managed(path) and not launch["manifest"]]
        launches = list({_name(launch): launch for launch in found}.values())
    else:
        launches = run_launches(run_dir)
        paths = sorted({log for launch in launches for log in launch["logs"]})
        unclaimed = _unclaimed(run_dir, launches)
    read = {path: read_log(path) for path in paths}
    digests = {str(path): log_digest(path) for path in paths}
    source = {path: launch for launch in launches for path in launch["logs"] & read.keys()}
    recorded = {path: _recorded_digest(source[path], path) for path in paths}
    changed = [str(path) for path in paths if recorded[path] and recorded[path] != digests[str(path)]]
    if changed:
        raise SystemExit(f"not the log its launch recorded, it was changed since: {', '.join(changed)}")
    history_gap = ""
    if logs:
        try:
            launches += list(_continued(launches, read))
        except SystemExit as exc:
            history_gap = f"cannot verify this run's earlier assignments: {exc}"
    # Which launch came first stands in the launches' own records, never in the order they are named here.
    began = {id(launch): _began(launch, read) for launch in launches}
    launches.sort(key=lambda launch: (began[id(launch)] or 0.0, _name(launch)))
    answered_any = [launch for launch in launches
                    if any(read[path].get("samples") for path in launch["logs"] & read.keys())]
    first = next((launch for launch in answered_any or launches if _extra(launch, "outcome") not in ASSIGNED_NOTHING), None)
    left_out, counted = [], []
    for launch in launches:
        if _extra(launch, "outcome") not in ASSIGNED_NOTHING:
            (counted if _one_run(first, launch, read) else left_out).append(launch)
    order = {str(path): (place, began[id(launch)]) for place, launch in enumerate(counted) for path in launch["logs"]}
    own = {path: data for path, data in read.items() if str(path) in order}
    assignments = [_assignment(launch, own) for launch in counted]
    unknown = history_gap or _unknown_assignment(counted, assignments, left_out, unclaimed, read)
    selections = [_planned_samples(data) for data in own.values()]
    rows, later_answers = _rows_that_count(_rows_from_eval_logs(own), order)
    chosen = set().union(*selections) if selections and None not in selections else None
    selected = None if chosen is None else len(chosen)
    pairs = set() if unknown else set().union(*filter(None, assignments))
    assigned = None if unknown else len(pairs)
    never_selected = pairs - (chosen or set())
    # Filled in by a later launch, for a sample an earlier one with a log of its own was to answer.
    rerun = sum(any((row.get("sample_id"), row.get("epoch")) in (assignments[place] or ())
                    for place in range(order.get(row["path"], (0, None))[0]) if counted[place]["logs"]) for row in rows)
    sources = [launch["record"].get("source") or {} for launch in counted if launch in answered_any]
    provider: dict[str, int] = {}
    for row in rows:
        code = str(row.get("provider_failure") or "")
        if code and code != "unknown":
            provider[code] = provider.get(code, 0) + 1
    scored_rows = [(row, official_score_value(row.get("official_score"))) for row in rows]
    scored_rows = [(row, value) for row, value in scored_rows if value is not None]
    correct = sum(1 for _row, value in scored_rows if value)
    statuses: dict[str, int] = {}
    for row in rows:
        status = str(row.get("result_status") or "unrecorded")
        statuses[status] = statuses.get(status, 0) + 1
    answered = [value for row, value in scored_rows if row.get("result_status") == "read"]
    summary = {
        "run_dir": str(run_dir),
        "profile": _extra(first, "profile") if first else None,
        "logs": [str(path) for path in own],
        # A missing manifest leaves only Inspect's selection. It suffices for standalone logs.
        "log_sources": [{
            "log": str(path), "sha256": digests[str(path)],
            "launch_manifest": str(source[path]["manifest"]) if source[path]["manifest"] else None,
            "connection_sha256": _connection_digest(source[path]),
            "unchanged_since_launch": True if recorded[path] else "unknown",  # a changed one is refused above
        } for path in own],
        # The commits the counted launches ran from; more than one is told here and empties no number.
        "code_revisions": list(dict.fromkeys(f"{source.get('head') or 'unknown'}{'+uncommitted' if source.get('dirty') else ''}"
                                             for source in sources)),
        # Launches that put other models, settings, another profile or web mode to work: another run, never added here.
        "launches_left_out": [*map(_name, left_out)],
        "logs_of_no_launch": [*map(str, unclaimed)],  # lying in this folder, named by no launch's record: not counted
        "launches_without_an_answer": [
            {"launch_manifest": str(launch["manifest"]), "outcome": _extra(launch, "outcome") or "unknown"}
            for launch in launches if launch["manifest"] and launch not in answered_any and not launch["logs"] - read.keys()],
        "rows": rows,
        "official_scored": len(scored_rows),
        "official_correct": correct,
        # Over scored answers only. The counts beside it say how many that leaves out.
        "official_accuracy": (correct / len(scored_rows)) if scored_rows else None,
        "selected_by_inspect": selected,
        "assigned": assigned,
        "assigned_but_not_selected": sorted({name for name, _epoch in never_selected}),
        "raw_accuracy": correct / assigned if assigned else None,
        "raw_accuracy_unknown_because": unknown,
        # The first answer to a sample and epoch stands. A re-run fills in only what an earlier launch never
        # reached or left without a task result (``RERUN_REPLACES``); any other answer it gives is not counted.
        "rows_from_a_rerun": rerun,
        "later_answers_not_counted": later_answers,
        "unscored": None if assigned is None else assigned - len(scored_rows),
        "unattempted": len(never_selected) + sum(1 for row in rows if row.get("result_status") == "not_started"),
        # Samples by what the solver found of their task: ``read`` is a real task record, ``unrecorded`` a log
        # that does not say. Inspect scores the empty answers of the others too, so they are kept apart.
        "task_results": statuses,
        "scored_with_task_result": len(answered),
        "incorrect_with_task_result": answered.count(False),
        "scored_without_task_result": sum(
            1 for row, _value in scored_rows if row.get("result_status") in NO_TASK_RESULT),
        # What task records say about the model service, beside the score and never subtracted from it.
        "provider_failures": provider,
        "provider_record_unknown": sum(1 for row in rows if row.get("result_status") != "not_started"
                                       and row.get("provider_failure") == "unknown"),
        "scored_without_a_task": sum(1 for row, _value in scored_rows if row.get("result_status") == "not_started"),
        "note": "official_score is authoritative; local_normalized is diagnostic only",
    }
    # Leakage-adjusted headline (pre-registered rule, applied identically to every
    # harness): a STRONG-flagged sample counts as INCORRECT even if it scored
    # correct, because the answer was obtained by looking up the published key
    # rather than solved. The official inspect score is never mutated — this is a
    # second, disclosed number reported alongside it (raw + adjusted + flag count).
    # An audit of another log, epoch or attempt says nothing about these answers, so it changes nothing.
    if leakage_audit is not None or auto_audit:
        audit_paths = [leakage_audit] if leakage_audit is not None else list(dict.fromkeys(
            folder / "leakage_audit.jsonl" for folder in [run_dir, *(source[path]["run_dir"] for path in own)]))
        summary.update(_leakage_adjustment(audit_paths, scored_rows, digests, assigned))
        summary["note"] = (
            "official_score is authoritative; local_normalized is diagnostic. "
            "leakage_adjusted_accuracy zeroes STRONG-flagged samples (pre-registered "
            "anti-lookup rule) and divides by every assigned task; report raw + adjusted + flag count together."
            if summary["leakage_adjusted_accuracy"] is not None else
            "official_score is authoritative; there is no count of assigned tasks (raw_accuracy_unknown_because), "
            "so no leakage_adjusted_accuracy, only its share of the graded answers."
            if summary["leakage_adjusted_share_of_graded"] is not None else
            "official_score is authoritative; a correct answer lacks a complete trace, so there is no adjusted number."
            if summary["leakage_audit_applies"] else
            "official_score is authoritative; the leakage audit does not cover these answers, so there is no "
            "adjusted number: run audit_leakage.py on the same log."
        )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize GAIA official scorer outputs.")
    parser.add_argument("--run-dir", default="", help="GAIA run root; defaults to the run that holds --log, "
                                                      "else to the latest under bench_runs/gaia")
    parser.add_argument("--output", default="", help="optional summary JSON path")
    parser.add_argument(
        "--leakage-audit", default="", nargs="?", const="__auto__",
        help="also report leakage_adjusted_accuracy from a leakage_audit.jsonl "
             "(bare flag => leakage_audit.jsonl under the run directory and each log's own run)",
    )
    parser.add_argument("--log", action="append", default=[],
                        help="Inspect log to score (repeatable, in any order); default: every launch into the run folder")
    args = parser.parse_args(argv)
    logs = [pathlib.Path(log).expanduser().resolve() for log in args.log]
    if args.run_dir:
        run_dir = pathlib.Path(args.run_dir).expanduser()
    else:
        run_dir = run_dir_of(logs[0]) if logs else latest_run_root("gaia")
    if run_dir is None:
        raise SystemExit("no GAIA run directory found")
    run_dir = run_dir.resolve(strict=False)
    auto = args.leakage_audit == "__auto__"
    leakage_audit = pathlib.Path(args.leakage_audit).expanduser() if args.leakage_audit and not auto else None
    summary = summarize(run_dir, leakage_audit=leakage_audit, logs=logs, auto_audit=auto)
    text = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        ensure_file_output_outside_repo(pathlib.Path(args.output).expanduser(), repo_root_from_devtools()).write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
