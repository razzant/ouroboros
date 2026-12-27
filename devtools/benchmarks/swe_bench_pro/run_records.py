"""Which answers belong to a SWE-Pro run folder, and how many tasks it was asked to run.

A run folder holds answers made one way. Small records keep that true across restarts:

* ``run_configuration.json``: what every answer here was made with (model, settings, withheld
  tools, checkout). Written before the first assignment.
* ``<task>/attempt.json``: which task and base commit an attempt solved, and the digest of the
  patch it left. ``<task>/patch_capture.json`` is the container's own note that it finished
  writing that patch.
* ``ledger.jsonl``: one row per task the folder was ever asked to run, answered or not. It is the
  denominator of the score.

A captured patch is reused only when these agree with the run asking for it. Otherwise the run is
refused before it spends anything, and the files stay as they were.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import tempfile
import uuid
from collections import Counter
from typing import Any, Callable, Iterable, Mapping

from devtools.benchmarks.common.manifests import write_json
from devtools.benchmarks.common.result_index import task_result_row

CONFIGURATION, ATTEMPT, CAPTURE, LEDGER = (
    "run_configuration.json", "attempt.json", "patch_capture.json", "ledger.jsonl")
_ATTEMPT_ID = re.compile(r"[0-9a-f]{32}")
_CHANGED = "patch_changed_since_capture"
_NO_PATCH = "no_patch"  # the agent worked and left nothing: an answer, kept like a patch
RESET_PENDING = ".reset_pending"
RESTORE_PENDING = ".restore_pending"
_CAPTURE_FILES = ("predictions.jsonl", "predictions.jsonl.ledger.jsonl",
                  "predictions.jsonl.errors.jsonl", "predictions.jsonl.run_manifest.json")
_PROJECTIONS = (*_CAPTURE_FILES, LEDGER, CONFIGURATION, RESTORE_PENDING, "timeline.jsonl", "done_idx",
                "timeline_all.jsonl", "auto_summary.json", "auto_run_manifest.json", "_lastgood")
TRANSIENT_API_ERRORS = 3  # from here on, an empty patch says more about the provider than the agent


class ResultsFromAnotherRun(RuntimeError):
    """The folder holds an answer this run did not make, or cannot show that it made."""

    def __init__(self, reason: str, **where: Any) -> None:
        super().__init__(f"{reason} {json.dumps(where, ensure_ascii=False)}" if where else reason)
        self.refusal = {"stage": "resume_identity", "reason": reason, **where}


def task_folder(run_dir: pathlib.Path, instance_id: str) -> pathlib.Path:
    return pathlib.Path(run_dir) / instance_id.replace("/", "_")


def norm(instance_id: str) -> str:
    """One task identity across CSV, ledger and grader; preserve the spelling at file boundaries."""
    return instance_id.removeprefix("instance_")


def duplicate_assignments(ids: Iterable[str]) -> list[str]:
    return sorted(iid for iid, count in Counter(map(norm, ids)).items() if count > 1)


def _read(path: pathlib.Path) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


# --------------------------------------------------------------------------- #
# One folder, one configuration
# --------------------------------------------------------------------------- #

def run_configuration(args: Any, settings: Mapping[str, Any], source: Mapping[str, Any]) -> dict[str, Any]:
    """Everything that shapes an answer. The run's money cap and the container's memory limit stay
    out: raising either continues the same run."""
    return {
        "schema": "ouroboros.swe_bench_pro.run_configuration.v1",
        "model_label": args.model_name,
        "solve_model": args.solve_model,
        "settings": {key: value for key, value in sorted(settings.items()) if key != "TOTAL_BUDGET"},
        "withheld_tools": sorted({name.strip() for name in args.disable_tools.split(",") if name.strip()}),
        "memory_mode": args.memory_mode or "empty",
        "workspace": os.environ.get("OBO_SOLVE_WORKSPACE_ROOT", "/app"),
        "solve_timeout_sec": args.solve_timeout,
        "evolution": bool(args.self_improve),
        "pretask_evolution": bool(args.pretask_evolution),
        **({"pretask_evolution_wait_max": args.pretask_evolution_wait_max,
            "solve_step_budget": max(0, args.solve_step_budget)} if args.pretask_evolution else {}),
        "source_commit": str(source.get("head") or "unknown"),
        "source_edits_sha256": str(source.get("tracked_diff_sha256") or ""),
    }


def check_configuration(run_dir: pathlib.Path, configuration: Mapping[str, Any]) -> bool:
    """Refuse a folder whose answers were made another way, naming what differs."""
    def flat(record: Mapping[str, Any]) -> dict[str, Any]:
        settings = record.get("settings") if isinstance(record.get("settings"), Mapping) else {}
        return {**{key: value for key, value in record.items() if key != "settings"},
                **{f"settings.{key}": value for key, value in settings.items()}}

    path = pathlib.Path(run_dir) / CONFIGURATION
    if not path.exists():
        return False
    if (recorded := _read(path)) is None:
        raise ResultsFromAnotherRun("unreadable_run_configuration")
    before, now = flat(recorded), flat(configuration)
    if fields := sorted(key for key in before.keys() | now.keys() if before.get(key) != now.get(key)):
        raise ResultsFromAnotherRun("another_configuration", fields=fields)
    return True


def _digest(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# One attempt, one patch
# --------------------------------------------------------------------------- #

def patch_text(task_dir: pathlib.Path) -> str:
    """The captured file as it is submitted: its own line endings, undecodable bytes replaced."""
    try:
        return (task_dir / "patch.diff").read_bytes().decode("utf-8", "replace")
    except OSError:
        return ""


def patch_digest(text: str) -> dict[str, Any]:
    """What names one patch in the attempt, the ledger and the grader's own record."""
    data = text.encode("utf-8", "replace")
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def captured_patch(task_dir: pathlib.Path, record: Mapping[str, Any]) -> tuple[str, str]:
    """``(patch, problem)`` left by an attempt. Only its own container can say that the capture
    finished: one killed halfway leaves a file that looks like a patch and is half of one."""
    note = _read(task_dir / CAPTURE) or {}
    if not record.get("attempt_id") or note.get("attempt_id") != record["attempt_id"]:
        return "", "patch_capture_incomplete"
    try:
        text = (task_dir / "patch.diff").read_bytes().decode("utf-8", "replace")
    except OSError:
        return "", "patch_capture_incomplete"
    if {key: note.get(key) for key in ("sha256", "bytes")} != patch_digest(text):
        return "", _CHANGED
    return (text if text.strip() else ""), ""


def begin_attempt(task_dir: pathlib.Path, instance_id: str, base_commit: str,
                  configuration: Mapping[str, Any]) -> dict[str, Any]:
    """Give a new attempt a folder of its own: what the last one left moves to ``attempt_<its id>/``.

    A file that cannot be moved stops the run here, before a solve it could be mistaken for."""
    task_dir.mkdir(parents=True, exist_ok=True)
    archive_attempt(task_dir)
    record = {"schema": "ouroboros.swe_bench_pro.attempt.v1", "attempt_id": uuid.uuid4().hex,
              "instance_id": instance_id, "base_commit": base_commit,
              "model_label": configuration["model_label"], "configuration_sha256": _digest(configuration),
              "finished": False, "patch": None}
    write_json(task_dir / ATTEMPT, record)
    return record


def archive_attempt(task_dir: pathlib.Path) -> None:
    left = [path for path in task_dir.iterdir() if not path.name.startswith("attempt_")]
    if left:
        last = str((_read(task_dir / ATTEMPT) or {}).get("attempt_id") or "")
        label = last if _ATTEMPT_ID.fullmatch(last) else "unrecorded"
        aside = pathlib.Path(tempfile.mkdtemp(prefix=f"attempt_{label}-", dir=task_dir))
        for path in left:
            shutil.move(str(path), str(aside / path.name))


def attempt_id(task_dir: pathlib.Path) -> str:
    """The id of the attempt that owns this folder now; the container writes it beside its patch."""
    return str((_read(task_dir / ATTEMPT) or {}).get("attempt_id") or "")


def finish_attempt(task_dir: pathlib.Path) -> dict[str, Any]:
    """Bind the captured patch to the attempt that made it. A finished attempt keeps its record."""
    record = _read(task_dir / ATTEMPT) or {}
    if not record.get("finished"):
        text, problem = captured_patch(task_dir, record)
        record = {**record, "finished": True, "patch": patch_digest(text) if text else None, "problem": problem}
        write_json(task_dir / ATTEMPT, record)
    return record


def _answer(task_dir: pathlib.Path, record: Mapping[str, Any], instance_id: str) -> str:
    """The patch a recorded attempt answers with, ``""`` when it left none; raises when the file is another one."""
    if record.get("finished"):
        text = patch_text(task_dir)
        changed = record["patch"] != patch_digest(text) if record.get("patch") else (
            bool(text.strip()) and not record.get("problem"))
        text = text if record.get("patch") else ""
    else:  # the driver stopped before it could bind the patch; the container's note still can
        text, problem = captured_patch(task_dir, record)
        changed = problem == _CHANGED
    if changed:
        raise ResultsFromAnotherRun(_CHANGED, instance_id=instance_id)
    return text


def reusable_attempt(task_dir: pathlib.Path, instance_id: str, base_commit: str,
                     configuration: Mapping[str, Any], *, expected_attempt: str | None = None,
                     empty_result: Callable[[str], Mapping[str, Any]] | None = None) -> bool:
    """Whether this run may take over an interrupted capture, including a completed empty answer."""
    if not (task_dir / CAPTURE).exists() and not patch_text(task_dir).strip():
        return False
    if (record := _read(task_dir / ATTEMPT)) is None:
        raise ResultsFromAnotherRun("unrecorded_patch", instance_id=instance_id)
    if (record.get("instance_id"), record.get("base_commit")) != (instance_id, base_commit):
        raise ResultsFromAnotherRun("patch_for_another_task", instance_id=instance_id)
    if record.get("configuration_sha256") != _digest(configuration):
        raise ResultsFromAnotherRun("patch_from_another_configuration", instance_id=instance_id)
    if not expected_attempt or record.get("attempt_id") != expected_attempt:
        raise ResultsFromAnotherRun("unbound_resumable_attempt", instance_id=instance_id)
    text, problem = captured_patch(task_dir, record)
    if problem == _CHANGED:
        raise ResultsFromAnotherRun(_CHANGED, instance_id=instance_id)
    if problem:
        return False
    return bool(text) or (empty_result is not None
                          and _outcome(empty_result(instance_id), {}) == ("empty_patch", _NO_PATCH))


# --------------------------------------------------------------------------- #
# Every assigned task
# --------------------------------------------------------------------------- #

def read_ledger(path: pathlib.Path) -> dict[str, dict[str, Any]] | None:
    """``{instance_id: row}``; ``None`` when there is no such ledger. A damaged one raises ``ValueError``."""
    try:
        rows = read_rows(path)
    except FileNotFoundError:
        return None
    if not all(isinstance(row, dict) and row.get("instance_id") for row in rows):
        raise ValueError(f"{pathlib.Path(path).name} is not a task ledger")
    indexed = {str(row["instance_id"]): row for row in rows}
    if duplicate_assignments(str(row["instance_id"]) for row in rows):
        raise ValueError(f"{pathlib.Path(path).name} contains duplicate assignments")
    return indexed


def read_rows(path: pathlib.Path) -> list[Any]:
    """The rows of a JSONL file. Only a newline ends a row: a patch may hold other line separators."""
    return [json.loads(line) for line in pathlib.Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def write_rows(path: pathlib.Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Replace a JSONL file whole: a reader never sees half of it."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    os.replace(tmp, path)


def unanswered_row(instance_id: str, reason: str = "not_run", *, status: str = "not_attempted") -> dict[str, Any]:
    return task_result_row(benchmark="swe_bench_pro", instance_id=instance_id, status=status,
                           reason_code=reason, official_eval_status="not_run")


def _outcome(result: Mapping[str, Any], attempt: Mapping[str, Any]) -> tuple[str, str]:
    """``(status, reason)`` of one solve. ``failed`` says nothing about the agent, so the task is solved
    again when the run is; ``empty_patch`` means the agent worked on it and left nothing to grade."""
    if result.get("secret_opt_in_required"):
        return "failed", "container_secret_opt_in_required"
    if result.get("infra_suspect"):
        return "failed", str(result.get("infra_reason") or "infra_suspect")
    if attempt.get("patch"):
        return "completed", "patch_generated"
    if int(result.get("n_events") or 0) < 2:
        return "failed", "agent_never_ran"
    if (result.get("task") or {}).get("provider_failure") not in (None, "", "unknown"):
        return "empty_patch", "provider_failure"
    if result.get("oom") or result.get("timed_out"):
        return "empty_patch", "oom" if result.get("oom") else "host_timeout"
    if attempt.get("problem"):
        return "failed", str(attempt["problem"])
    return "empty_patch", ("provider_errors" if int(result.get("api_errors") or 0) >= TRANSIENT_API_ERRORS
                           else _NO_PATCH)


def genuine_no_patch(row: Mapping[str, Any]) -> bool:
    """Same decision for an autonomous shard and a direct resume, including provider cutoffs."""
    return row.get("status") == "empty_patch" and row.get("reason_code") == _NO_PATCH


def status_counts(rows: Mapping[str, Mapping[str, Any]]) -> dict[str, int]:
    """How the assigned tasks stand, for a manifest that outlives the driver."""
    return dict(sorted(Counter(str(row.get("status") or "unknown") for row in rows.values()).items()))


def verified_answer(run_dir: pathlib.Path, instance_id: str, row: Mapping[str, Any],
                    configuration: Mapping[str, Any], configuration_sha256: str,
                    base_commit: str | None = None) -> str:
    """The answer this task, run configuration and ledger all name: a patch, or ``""`` for a recorded no-patch."""
    folder = task_folder(run_dir, instance_id)
    details = row.get("details") or {}
    attempt = _read(folder / ATTEMPT) or {}
    if (not attempt.get("base_commit")
            or (base_commit is not None and attempt.get("base_commit") != base_commit)
            or attempt.get("instance_id") != instance_id
            or attempt.get("configuration_sha256") != configuration_sha256
            or attempt.get("model_label") != configuration.get("model_label")
            or not _ATTEMPT_ID.fullmatch(str(attempt.get("attempt_id") or ""))
            or attempt.get("attempt_id") != details.get("attempt_id")
            or not attempt.get("finished")):
        raise ResultsFromAnotherRun("unbound_completed_attempt", instance_id=instance_id)
    text = _answer(folder, attempt, instance_id)
    if bool(text) != (row.get("status") == "completed") or details.get("patch") != (patch_digest(text) if text else None):
        raise ResultsFromAnotherRun(_CHANGED, instance_id=instance_id)
    return text


def recorded_predictions(run_dir: pathlib.Path, assigned: Mapping[str, Mapping[str, Any]],
                         *, model_name: str | None = None) -> list[dict[str, str]]:
    """Build from the ledger and captured attempts, never by relabelling loose patch files."""
    config = _read(run_dir / CONFIGURATION) or {}
    actual = config.get("model_label")
    if not actual or (model_name is not None and model_name != actual):
        raise ResultsFromAnotherRun("missing_or_different_recorded_model")
    digest = _digest(config)
    return [{"instance_id": iid, "model_name_or_path": actual,
             "model_patch": verified_answer(run_dir, iid, row, config, digest)}
            for iid, row in assigned.items() if row.get("status") == "completed"]


class RunFolder:
    """The records one invocation keeps current. Ledger and predictions describe the whole folder,
    so a restart, or a driver that runs one task per process, never publishes fewer answers than it holds."""

    def __init__(self, path: pathlib.Path, configuration: Mapping[str, Any]) -> None:
        self.path, self.configuration = pathlib.Path(path), configuration
        self.rows: dict[str, dict[str, Any]] = {}
        self.predictions: dict[str, dict[str, str]] = {}
        self._bound = False

    def _check_binding(self) -> bool:
        if (self.path / RESET_PENDING).exists():
            raise ResultsFromAnotherRun("volume_reset_pending")
        if (self.path / RESTORE_PENDING).exists():
            raise ResultsFromAnotherRun("volume_restore_pending")
        bound = check_configuration(self.path, self.configuration)
        if not bound and (self.path / LEDGER).exists():
            raise ResultsFromAnotherRun("unbound_run_configuration")
        return bound

    def _bind(self) -> None:
        if not self._bound:
            if not self._check_binding():
                write_json(self.path / CONFIGURATION, self.configuration)
            self._bound = True

    def open(self, base_commits: Mapping[str, str], *,
             empty_result: Callable[[str], Mapping[str, Any]] | None = None) -> set[str]:
        """The tasks whose recorded answer this run takes over. Reads only; raises on an answer that is not its own.

        A genuine no-patch is an answer too: solving it again would keep the better of two tries.
        """
        self._bound = self._check_binding()
        self.rows = read_ledger(self.path / LEDGER) or {}
        self._check_assignments(base_commits)
        self.predictions.clear()
        resumed = set()
        digest = _digest(self.configuration)
        for instance_id, row in self.rows.items():
            if row.get("status") != "completed" and not genuine_no_patch(row):
                continue
            text = verified_answer(self.path, instance_id, row, self.configuration, digest, base_commits.get(instance_id))
            if text:
                self._predict(instance_id, text)
            if instance_id in base_commits:
                resumed.add(instance_id)
        for instance_id in base_commits.keys() - resumed:
            row = self.rows.get(instance_id) or {}
            if row.get("status") in {"failed", "empty_patch"} and row.get("reason_code") != "attempt_unfinished":
                continue  # a settled provider cut or failed solve is eligible for a new attempt
            expected = ((row.get("details") or {}).get("attempt_id")
                        if row.get("reason_code") == "attempt_unfinished" else None)
            if reusable_attempt(task_folder(self.path, instance_id), instance_id, base_commits[instance_id],
                                self.configuration, expected_attempt=expected, empty_result=empty_result):
                resumed.add(instance_id)
        return resumed

    def reset(self, instance_ids: Iterable[str], *, reset_volumes: bool = False) -> None:
        """Put the old cohort and its evidence aside before publishing any new assignment."""
        check_configuration(self.path, self.configuration)
        previous = read_ledger(self.path / LEDGER) or {}
        if reset_volumes:
            # An interruption may have removed only one volume. A normal resume cannot adopt it.
            (self.path / RESET_PENDING).touch()
        folders = [task_folder(self.path, iid) for iid in dict.fromkeys((*previous, *instance_ids))]
        keep = [p for p in dict.fromkeys((*(self.path / name for name in _PROJECTIONS), *folders)) if p.exists()]
        if keep:
            aside = pathlib.Path(tempfile.mkdtemp(prefix="reset_results-", dir=self.path))
            for path in keep:
                path.rename(aside / path.name)
        self.rows.clear()
        self.predictions.clear()
        self._bound = False

    def _check_assignments(self, ids: Iterable[str]) -> None:
        ids = tuple(ids)
        if twice := duplicate_assignments(ids):
            raise ResultsFromAnotherRun("duplicate_assignments", instance_id=twice[0])
        previous = {norm(iid): iid for iid in self.rows}
        for iid in ids:
            if (original := previous.get(norm(iid), iid)) != iid:
                raise ResultsFromAnotherRun("assignment_id_alias", instance_id=iid, recorded_id=original)

    def assign(self, instance_ids: Iterable[str], missing: Iterable[str] = ()) -> None:
        """Count every task now asked of the folder; one already there keeps its row.

        Totals written before the folder had a ledger move to a folder of their own, unread."""
        instance_ids = tuple(instance_ids)
        self._check_assignments(instance_ids)
        self._bind()
        ledger_path = self.path / LEDGER
        new_ledger = not ledger_path.exists()
        if new_ledger:
            older = [path for name in (*_CAPTURE_FILES, "timeline.jsonl") if (path := self.path / name).exists()]
            aside = pathlib.Path(tempfile.mkdtemp(prefix="unrecorded_results-", dir=self.path)) if older else self.path
            for path in older:
                shutil.move(str(path), str(aside / path.name))
        absent = set(missing)
        changed = new_ledger
        for instance_id in instance_ids:
            row = self.rows.get(instance_id)
            reason = "missing_from_dataset" if instance_id in absent else "not_run"
            if row is None or (instance_id in absent and row.get("status") == "not_attempted"
                               and row.get("reason_code") != reason):
                self.rows[instance_id] = unanswered_row(instance_id, reason)
                changed = True
        if changed:
            self.write()
        else:
            predictions_path = self.path / "predictions.jsonl"
            if (not predictions_path.exists()
                    or predictions_path.stat().st_mtime_ns < ledger_path.stat().st_mtime_ns):
                self._write_predictions(predictions_path)  # repair an interrupted projection write

    def begin(self, instance_id: str, base_commit: str) -> None:
        self._bind()
        folder = task_folder(self.path, instance_id)
        attempt = begin_attempt(folder, instance_id, base_commit, self.configuration)
        self.predictions.pop(instance_id, None)
        self.rows[instance_id] = {
            **unanswered_row(instance_id, "attempt_unfinished", status="failed"),
            "details": {"attempt_id": attempt["attempt_id"],
                        "earlier_attempts": sum(1 for p in folder.glob("attempt_*") if p.is_dir())}}
        self.write()

    def finish(self, instance_id: str, result: Mapping[str, Any]) -> None:
        """Record one solve. Earlier attempts stay counted: a retried task is not a first try."""
        folder = task_folder(self.path, instance_id)
        attempt = finish_attempt(folder)
        status, reason = _outcome(result, attempt)
        self.rows[instance_id] = task_result_row(
            benchmark="swe_bench_pro", instance_id=instance_id, status=status, reason_code=reason,
            prediction_written=status == "completed",
            official_eval_status="pending" if status == "completed" else "not_run",
            runtime_result=result.get("task_result"),
            details={"attempt_id": attempt.get("attempt_id") or "", "patch": attempt["patch"],
                     "model_name_or_path": attempt.get("model_label"),
                     "earlier_attempts": sum(1 for path in folder.glob("attempt_*") if path.is_dir()),
                     "task_receipt": result.get("task") or {"available": False}})
        if status == "completed":
            self._predict(instance_id, patch_text(folder))
        self.write()

    def _predict(self, instance_id: str, patch: str) -> None:
        self.predictions[instance_id] = {"instance_id": instance_id, "model_patch": patch,
                                         "model_name_or_path": self.configuration["model_label"]}

    def write(self) -> None:
        write_rows(self.path / LEDGER, self.rows.values())
        self._write_predictions(self.path / "predictions.jsonl")

    def _write_predictions(self, path: pathlib.Path) -> None:
        write_rows(path, (self.predictions[iid] for iid in self.rows if iid in self.predictions))


# --------------------------------------------------------------------------- #
# The score over all of them
# --------------------------------------------------------------------------- #

def raw_score(assigned: Mapping[str, Mapping[str, Any]] | None, verdicts: Mapping[str, str],
              submitted: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Solved tasks over every assigned one, with everything that is not a solve counted by name.

    ``assigned`` is the ledger, ``submitted`` the graded patches' digests. Without a ledger, or with
    one that does not describe these patches, the denominator is unknown and no headline is given:
    passes over submitted patches are a different number. Provider outcomes are independent of verdicts."""
    passed = {iid for iid, verdict in verdicts.items() if verdict == "pass"}
    ungraded = sum(1 for verdict in verdicts.values() if verdict == "ungraded")

    def pct(part: int, whole: int) -> float:
        return round(100.0 * part / whole, 2) if whole else 0.0

    def recorded(iid: str) -> Any:
        return (((assigned or {}).get(iid) or {}).get("details") or {}).get("patch") or {}

    score: dict[str, Any] = {
        "submitted": len(verdicts), "pass": len(passed), "fail": len(verdicts) - len(passed) - ungraded,
        "ungraded": ungraded,
        "pass_over_submitted_pct": pct(len(passed), len(verdicts)) if len(verdicts) > ungraded else None,
        "assigned": None, "solved": None, "raw_assigned_pct": None, "headline_raw_pass_at_1_pct": None}
    submitted = submitted or {}
    gap = ("no_task_ledger" if assigned is None
           else "submitted_task_not_in_the_ledger" if set(verdicts) - set(assigned)
           else "submitted_patch_digest_missing" if set(submitted) != set(verdicts) or
           any(not recorded(iid).get("sha256") or not sha for iid, sha in submitted.items())
           else "submitted_patch_is_not_the_recorded_one"
           if any(recorded(iid).get("sha256") != sha for iid, sha in submitted.items())
           else "")
    if gap:
        return {**score, "denominator": "unknown", "denominator_gap": gap}
    failures = {iid: ((row.get("details") or {}).get("task_receipt") or {}).get("provider_failure", "unknown")
                for iid, row in assigned.items()}
    cut_short = {iid for iid, failure in failures.items() if failure not in (None, "", "unknown")}
    unsubmitted = [row for iid, row in assigned.items() if iid not in verdicts]
    left = Counter(str(row.get("status") or "") for row in unsubmitted)
    earlier = [(row.get("details") or {}).get("earlier_attempts") for row in assigned.values()
               if row.get("status") != "not_attempted"]
    unknown_retries = sum(type(count) is not int or count < 0 for count in earlier)
    retried = None if unknown_retries else sum(count > 0 for count in earlier)
    # An evaluator outage cannot establish 0%. With no submissions, a recorded empty
    # solve (or an empty prepared-workspace capture) is a measured non-solve.
    measured = len(verdicts) > ungraded or (not verdicts and any(
        genuine_no_patch(row) or (row.get("status"), row.get("reason_code")) == ("empty_patch", "empty_patch")
        for row in unsubmitted))
    assigned_pct = pct(len(passed), len(assigned)) if measured else None
    return {
        **score, "denominator": "assigned_tasks", "assigned": len(assigned), "solved": len(passed),
        "raw_assigned_pct": assigned_pct, "retried": retried,
        "retry_history_unknown": unknown_retries,
        "headline_raw_pass_at_1_pct": assigned_pct if retried == 0 else None,
        "not_run": left["not_attempted"], "infrastructure_failed": left["failed"], "no_patch": left["empty_patch"],
        "patch_not_submitted": left["completed"],
        "unsubmitted_reasons": dict(sorted(Counter(str(row.get("reason_code") or "unknown") for row in unsubmitted).items())),
        "ended_by_provider_failure": len(cut_short),
        "passed_after_provider_failure": len(passed & cut_short),
        "provider_outcome_unknown": sum(1 for failure in failures.values() if failure in (None, "unknown"))}


__all__ = [
    "ATTEMPT", "CAPTURE", "CONFIGURATION", "LEDGER", "TRANSIENT_API_ERRORS", "ResultsFromAnotherRun", "RunFolder", "attempt_id",
    "begin_attempt", "captured_patch", "check_configuration", "finish_attempt", "patch_digest", "patch_text",
    "raw_score", "read_ledger", "read_rows", "recorded_predictions", "reusable_attempt", "run_configuration",
    "status_counts", "task_folder", "unanswered_row", "write_rows",
]
