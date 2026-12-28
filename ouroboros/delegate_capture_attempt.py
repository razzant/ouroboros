"""Eligibility of mechanical collection, separate from the custody it still owes.

The receipt lives on RunCustody. A terminal revision, binding or observed named-source
change earns work; a clock does not. Transient failures may try once in a new body/child
generation. Readers disclose debt without requesting another attempt.

``collection_attempt`` binds inputs and outcomes, output included. Output retries
need changed terminal facts, an explicit wait or a new body after transient failure;
capture retries need new facts, explicit recapture or a new body/child after
transient failure. Permissions and reclaimed/over-cap output need changed input
or explicit retry. Ticks visit only runs owing work and decode no summaries;
plain retained reads request no retry. Money retries stay local to collection.
The local copy of the run's remote facts (``fact_snapshot``) of the observation an attempt was
made for joins that attempt as it stands: an address earns no retry. It rides the row that publishes the answer
(``apply_output_spilled``), so no refusal of a later write can drop it from an answer already published, or
alone (``record_fact_snapshot``) when that pass publishes nothing.
"""
from __future__ import annotations

import copy
import errno
import logging
import uuid

log = logging.getLogger(__name__)
POLICY = "immutable-named-evidence-v1"
GENERATION = uuid.uuid4().hex


def failure_retry(exc, *, first_directory_entry=None):
    """Retry typed read failures; permission repairs need new input or an explicit attempt."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable, DAEMON_BUSY_CODES
    from ouroboros.gateways.claudexor_observation import is_observation_hole
    from ouroboros.skill_loader import SkillPayloadUnreadable

    if isinstance(exc, SkillPayloadUnreadable):
        exc = exc.err  # why the file or the folder of the skill did not open
    if isinstance(exc, ClaudexorUnavailable):
        if exc.status_code in (410, 413):
            return "changed_input"  # Reclaimed/over-cap bytes cannot heal with another generation.
        if exc.status_code == 503 and is_observation_hole(exc):
            return "transient"  # A typed stopping daemon did not answer the read, even without retryable.
        if first_directory_entry is not None and not exc.status_code:
            if exc.code == "run_store_mismatch":
                return "transient"  # Before GET; the next pass must still prove the same store.
            if exc.store_refusal_route is not None and first_directory_entry.window_started_at is not None:
                from ouroboros.execution_domain import engine_key

                if (first_directory_entry.daemon_store_id and engine_key(first_directory_entry) == (
                        exc.store_refusal_route, first_directory_entry.daemon_store_id)):
                    return "transient"  # The bound resolver got as far as proving the recorded route, not its store.
        problem = getattr(exc, "problem", {})
        retryable = problem.get("retryable") if isinstance(problem, dict) else None
        if retryable is None:
            retryable = exc.observation_timeout or exc.code in DAEMON_BUSY_CODES
    elif isinstance(exc, OSError):
        retryable = (getattr(exc, "winerror", None) in (32, 33) or not (
            isinstance(exc, PermissionError) or exc.errno in (errno.EACCES, errno.EPERM)))
    else:
        retryable = False
    return "transient" if retryable else "changed_input"


def output_owed(entry):
    """The final output still owes work. Earlier-answer debt lives in the published output itself."""
    return (not entry.output_source or not entry.output_complete
            or entry.output_terminal_sha != entry.terminal_source.get("sha256"))


def apply_output_spilled(custody, row):
    """One OUTPUT_SPILLED row onto its run (``delegate_custody._apply``, live and replayed alike): the retained
    output it names and the terminal observation that output materializes, which ``output_owed`` reads back. The
    folder of the run's remote facts that this very read mirrored (``fact_snapshot``) joins the attempt as it
    stands in the same row, for the observation the row itself names: a snapshot naming another one, or a row
    naming none, keeps nothing, and a row without a snapshot keeps what the attempt holds. A receipt holding only
    that folder is no attempt made: it still earns its one (``collection_due``). The answer keeps that folder too
    (``pin_answer_folder``); an answer of another observation starts with its own folder unknown."""
    if not (row.get("staged") and str(row.get("artifact") or "")):
        return
    custody.output_artifact = str(row.get("artifact") or "")
    custody.output_source = dict(row["source"]) if isinstance(row.get("source"), dict) else {}
    # Strict: a row that does not POSITIVELY claim full content replays as
    # incomplete. An absent flag must never bless a preview as the result.
    custody.output_complete = row.get("full_content") is True
    sha = str(row.get("sha256") or "")
    if custody.output_consumed and sha and custody.output_sha and sha != custody.output_sha:
        # Different content re-staged at the same path: the old acknowledgement
        # named other bytes and does not transfer to content never read.
        custody.output_consumed = False
    custody.output_sha = sha
    terminal = str(row.get("terminal_sha") or custody.output_terminal_sha)
    if terminal != custody.output_terminal_sha:  # another observation's answer: its own folder is not known yet
        custody.output_run_dir = ""
    custody.output_terminal_sha = terminal
    # Bound to the row's own observation, never to one an earlier row left on the run.
    snapshot, observed = row.get("fact_snapshot"), row.get("terminal_sha")
    if observed and isinstance(snapshot, dict) and snapshot.get("terminal_sha") == observed:
        custody.collection_attempt = {**copy.deepcopy(custody.collection_attempt), "fact_snapshot": dict(snapshot)}
    pin_answer_folder(custody)  # the answer's own folder: its row's, or one its attempt already holds


def pin_answer_folder(custody):
    """Keep on the retained answer (``output_run_dir``) the folder its own observation's facts were mirrored into,
    once the run's attempt holds it (its OUTPUT_SPILLED row, or the attempt recording it later), so a later
    observation's attempt replacing that one never takes it away; another observation's folder is never kept."""
    snapshot, sha = custody.collection_attempt.get("fact_snapshot"), custody.output_terminal_sha
    folder = (snapshot.get("run_dir") if sha and isinstance(snapshot, dict)
              and snapshot.get("terminal_sha") == sha else "")
    if isinstance(folder, str) and folder:
        custody.output_run_dir = folder


def capture_required(entry):
    from ouroboros.delegate_directory import is_in_place_run

    return (entry.mode != "plan" and not entry.patch_disposed and not entry.superseded_by
            and not is_in_place_run(entry)  # its edits are already in place: nothing to capture
            and not (entry.engine_ref or {}).get("workspace")  # nor a declared remote workspace's (``remote_workspace``)
            and bool(entry.execution_root or entry.resource_ref.get("workspace_kind") == "directory"))


def named_required(entry):
    return (capture_required(entry) and bool(entry.snapshot_id and entry.execution_root)
            and entry.authority_source != "skill_payload"
            and entry.resource_ref.get("workspace_kind") != "directory")


def legacy_cap(entry):
    """A named-evidence receipt made under the retired 64 MiB budget: its gapped files are
    still only in the copy, so it earns one whole retention before the copy may go."""
    return bool((entry.named_evidence.get("inputs") or {}).get("limit_bytes"))


def inputs(entry):
    """Only addressed facts: never stat a snapshot or decode a summary to decide a tick."""
    return {**({"named_legacy_cap": True} if legacy_cap(entry) else {}),
            **{key: copy.deepcopy(getattr(entry, key)) for key in (
        "run_id", "invocation_id", "snapshot_id", "capture_id", "continuation_of", "superseded_by",
        "execution_root", "baseline_sha", "authority_source", "resource_ref", "mode")},
        "terminal_sha": entry.terminal_source.get("sha256"), "policy": POLICY,
        "named_source": copy.deepcopy(entry.named_evidence.get("inputs") or {}),
        "named_status": entry.named_evidence.get("status"),
        "capture_job": {key: entry.capture_job.get(key) for key in ("id", "state")},
        "output_sha": entry.output_sha, "output_complete": entry.output_complete,
        "output_terminal_sha": entry.output_terminal_sha, "patch_captured": entry.patch_captured,
        "patch_disposed": entry.patch_disposed, "ledger_recorded": entry.ledger_recorded, "settled": entry.settled}


def collection_due(entry, *, generation=GENERATION, recapture=False):
    """One rule for scheduling and collection. Missing/malformed outcomes earn one attempt."""
    if entry is None or entry.review_owned or not entry.terminal_source:
        return False
    attempt = entry.collection_attempt
    return (recapture or not isinstance(attempt, dict) or not attempt.get("inputs")
            or attempt["inputs"] != inputs(entry)
            or (attempt.get("retry") == "transient" and attempt.get("generation") != generation))


def answer_unread(entry) -> bool:
    """Whether the collector will read an ended ordinary run's answer from its engine again: the output is still owed, and
    no attempt was made for this very final, or the output's own read failed for a passing reason. Even a short final may
    have an earlier part only that read returns. An attempt that never got to the output, its saved final gone, is no
    reason to wait. A reviewer's run and a deep self-review are ``delegate_registration_policy.review_use``'s to say."""
    if entry.review_owned or entry.source == "deep_self_review":
        return False
    if not entry.terminal_source:
        return entry.terminal_read_owed is True
    if not output_owed(entry):
        return False
    attempt = entry.collection_attempt
    read = attempt.get("output") or {}
    return (collection_due(entry, generation=attempt.get("generation"))
            or read.get("retry") == "transient" and read.get("terminal_sha") == entry.terminal_source.get("sha256"))


def record_attempt(root, entry, *, terminal_sha=None, generation=GENERATION, retry="", errors=(), output=None,
                   fact_snapshot=None):
    from ouroboros import delegate_custody as custody

    outcome = {"inputs": inputs(entry), "generation": generation, "retry": retry, "errors": list(errors)}
    if terminal_sha is not None:  # This pass's read, even if another final arrived before its effects were saved.
        outcome["inputs"]["terminal_sha"] = terminal_sha
    output = entry.collection_attempt.get("output") if output is None else output
    if output:
        outcome["output"] = output
    # An unrelated follow-up capture can update this receipt without discarding the snapshot of the same observation.
    for snapshot in (fact_snapshot, entry.collection_attempt.get("fact_snapshot")):
        if isinstance(snapshot, dict) and snapshot.get("terminal_sha") == outcome["inputs"]["terminal_sha"]:
            outcome["fact_snapshot"] = snapshot
            break
    if entry.collection_attempt == outcome:
        return True
    return custody.emit(root, custody.COLLECTION_ATTEMPTED,
                        {"run_id": entry.run_id, "task_id": entry.task_id, "outcome": outcome})


def record_fact_snapshot(root, entry, fact_snapshot):
    """The local copy of a run's remote facts, read in a pass that makes no attempt of its own (an earlier answer's),
    joins the attempt already made when both are of the very terminal observation: that attempt's inputs, generation,
    retry, errors and output stay as they are, so the address spends no retry. One snapshot is written once."""
    from ouroboros import delegate_custody as custody

    attempt, sha = entry.collection_attempt, entry.terminal_source.get("sha256")
    if (not sha or not isinstance(fact_snapshot, dict) or fact_snapshot.get("terminal_sha") != sha
            or not isinstance(attempt, dict) or (attempt.get("inputs") or {}).get("terminal_sha") != sha
            or attempt.get("fact_snapshot") == fact_snapshot):
        return False
    outcome = {**copy.deepcopy(attempt), "fact_snapshot": fact_snapshot}
    return custody.emit(root, custody.COLLECTION_ATTEMPTED,
                        {"run_id": entry.run_id, "task_id": entry.task_id, "outcome": outcome})


def refresh_after_absence(root, entry) -> None:
    """A run closed as absent is never collected, so its closure brings up to date the capture that an ended helper owes
    for the folder the run wrote in place. Best effort, outside the closure's decision lock: the capture takes its own
    task custody, and what it cannot do now the parent's apply still does."""
    from ouroboros.delegate_directory import is_in_place_run
    from ouroboros.headless import refresh_in_place_native_capture

    if not is_in_place_run(entry):
        return
    try:
        refresh_in_place_native_capture(root, entry)
    except Exception:
        log.warning("The capture owed after absent run %s was not refreshed", entry.run_id, exc_info=True)
