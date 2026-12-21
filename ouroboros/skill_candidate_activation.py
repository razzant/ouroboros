"""Activate a reviewed replacement of an installed skill: the explicit step after its candidate review.

``skill_update(mode='activate')`` names the staged package and the ``review_reference`` its candidate review
returned. ``skill_candidate`` captures the package again into a private stage on the payload's filesystem and proves
that the settled independent verdict binds both layouts and byte digests, and the installation; nothing is
reviewed or bought here. Inside the lifecycle lane the recorded verdict meets the actual gate: a source that reviews
each skill keeps blockers off, while advisory enforcement and Cyber Pro run over them with the verdict projected as
it is and an event naming the decision. The deterministic preflight and the PluginAPI admission run again on the
stage, and the pair is compared again just before the extension unloads. The installed folder is then renamed aside
(its inode, its dependency environment and every grant bound to that installation stay intact). Publication follows
only after the displaced base and the staged layout and bytes are verified again, after unload.

Before the first rename a host journal (``state/skill_activations/<name>.json``, outside the state directory handed
to the skill) takes custody of the stage and records both folder identities, the lifecycle state bytes and the switch.
A native no-replace rename is required for every move in the swap and its rollback: an interrupted mkdir fallback
would leave an empty destination indistinguishable from a later writer's folder.
A failure, startup or authorized activation retry uses that journal to return the previous folder by identity. State
changed by a landing is restored before putting the older folder back; state on a still-installed folder is left alone.
The same reference can then land again at no review cost. Later installations, removals and owner's switches stand,
and landed files that are no longer exactly the reviewed release are kept in
``.rollback``. Only a finished activation ends the replaced installation's grant receipt and waiting allow, and keeps
its folder as ``.previous``. The original source record and its valid marketplace identity stay; the dependency
installer uses only specs covered by the candidate. Self-authored status does not transfer to arbitrary local files.
The owner's Off stands, and missing grants leave the new files installed and waiting.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import pathlib
import re
import shutil
import stat
import uuid
from types import SimpleNamespace
from typing import Any, Dict, Optional, Tuple

from ouroboros.skill_install_record import SkillInstallError
from ouroboros.utils import append_jsonl, atomic_write_json, read_json_dict, utc_now_iso

log = logging.getLogger(__name__)

_SCHEMA_VERSION = 2
_ID = re.compile(r"[0-9a-f]{12}")
_MARKETPLACE_NOTES = {"clawhub": ".clawhub.json", "ouroboroshub": ".ouroboroshub.json"}
_OWN_SWITCH_ACTORS = frozenset({"turn_on_when_ready", "load_error_revert"})  # what this activation itself may write
_AFTER = {
    "restored": "the installed version was returned.",
    "superseded": "the installation changed since (another folder or none stands there); nothing was put back and "
                  "the earlier copy stays in .rollback.",
    "previous_missing": "the earlier copy is not where the journal names it; the files were left as found.",
    "failed": "returning the installed version failed; the journal and both copies were kept for recovery.",
}


def journal_path(drive_root: Any, name: str) -> pathlib.Path:
    from ouroboros.skill_install_record import activation_journal_path

    return activation_journal_path(pathlib.Path(drive_root), name)


def activate_candidate(ctx: Any, drive_root: Any, name: str, candidate: Any, review_reference: Any, *,
                       digest: str = "", local_digest: str = "", reason: str = "", cyber: Optional[bool] = None,
                       repo_path: Optional[str] = None) -> Dict[str, Any]:
    """Inside the skill lifecycle lane: check authority for a prior recovery, then land the reviewed replacement.
    A failed landing returns the previous installation when proven. ``cyber=False`` caps the task below Cyber Pro."""
    from ouroboros.skill_candidate import (
        bind_candidate_source, prepare_candidate, require_candidate_write, reviewed_candidate, validate_candidate_target_name,
    )

    source = bind_candidate_source(ctx, candidate)
    validate_candidate_target_name(name)
    recovered = ""
    if pending := _pending_journal(drive_root, name):
        target, aside, stage = (pathlib.Path(pending[key]) for key in ("target", "aside", "staged"))
        destination = aside.with_name(f"{name}.previous" if pending["phase"] == "done"
                                      else f"{name}.rejected-{pending['id']}")
        require_candidate_write(ctx, name, target, recovering_missing=_identity(target) is None,
                                recovery_paths=(aside, stage, destination))
        recovered = _settle(drive_root, name, pending)
    if repo_path is None:
        from ouroboros.config import get_skills_repo_path

        repo_path = get_skills_repo_path()
    with prepare_candidate(ctx, name, candidate, activating=True, _source_binding=source,
                           ordinary_only=cyber is False) as prepared:
        record = reviewed_candidate(ctx, prepared, review_reference)
        _check_pins(prepared, digest, local_digest)
        _refuse_unsettled_work(prepared)
        decision = _decide(prepared, record, cyber=cyber)
        _recheck_floor(ctx, prepared)
        from ouroboros.extension_registry_state import live_skill_replacement_guard
        from ouroboros.skill_install_record import activation_setup

        with live_skill_replacement_guard(prepared.drive, name) as refusal:
            _check_live_refusal(refusal)
            journal, was_live, was_enabled = _land(prepared, record)
            with activation_setup(prepared.drive, name):
                result = _finish(ctx, prepared, record, decision, journal, was_live, was_enabled,
                                 reason=reason, repo_path=repo_path)
    return {**result, **({"recovered": recovered} if recovered else {})}


# --- before anything changes ---------------------------------------------------------------------------------------

def _check_pins(p: Any, digest: str, local_digest: str) -> None:
    if digest and digest != p.skill.content_hash:
        raise SkillInstallError("digest_mismatch", "The staged files are not the digest you named; nothing changed.",
                                expected=digest, actual=p.skill.content_hash)
    if local_digest and local_digest != p.base_hash:
        raise SkillInstallError("local_digest_mismatch", "The installed files are not the local_digest you named; "
                                "nothing changed.", expected=local_digest, actual=p.base_hash)


def _refuse_unsettled_work(p: Any) -> None:
    """A kept update or a live review of the installed skill settles first: both own that installation's state."""
    from ouroboros.skill_install_record import read_install_record, update_backup_path
    from ouroboros.skill_review_runner import _running_job_interrupt_reason, mark_stale_review_job_interrupted, read_review_job

    name = p.installed.name
    if update_backup_path(p.drive, name).exists() or (read_install_record(p.drive, name) or {}).get("pending_update"):
        raise SkillInstallError("update_pending", f"An update of {name} still waits for its review and settles first; "
                                "nothing changed.")
    job = read_review_job(p.drive, name)
    if job.get("status") == "running":
        if _running_job_interrupt_reason(job):
            mark_stale_review_job_interrupted(p.drive, name)
            current = read_review_job(p.drive, name)
            if current.get("job_id") == job.get("job_id") and current.get("status") not in (None, "", "running"):
                return  # a late answer to that job now keeps its verdict in the ledger only
        raise SkillInstallError("review_running", f"A review of the installed {name} is running or its end could not "
                                "be verified; activate after it ends. Nothing changed.")


def _decide(p: Any, record: Dict[str, Any], *, cyber: Optional[bool]) -> Dict[str, Any]:
    """The gate the installed name would apply to these bytes under this verdict, decided before any change: no
    verdict of its own, no PASS demanded where the gate runs over blockers, the recorded verdict kept as it is."""
    from ouroboros.skill_acceptance import admitted_acceptance, load_acceptance_facts
    from ouroboros.skill_review_status import runs_over, skill_review_gate
    from ouroboros.tools.review_change import review_result
    from ouroboros.tools.review_skill import outcome_status

    result = review_result(record, reused=True)
    status, findings, error = outcome_status(result)
    if status not in {"clean", "warnings", "blockers"}:
        raise SkillInstallError("review_pending", error or "The review formed no verdict; nothing changed.")
    acceptance = admitted_acceptance(load_acceptance_facts(p.drive, p.installed.name), p.skill.manifest)
    gate = skill_review_gate(status, findings=findings, current_hash=p.skill.content_hash, acceptance=acceptance,
                             ordinary_only=cyber is False)
    if not gate["executable_review"]:
        raise SkillInstallError(str(gate["blocking_reason"]), f"{gate['summary']} The installed version stays.",
                                review_status=status, record_id=str(record.get("record_id") or ""))
    return {"status": status, "aggregate": str(result.get("aggregate") or ""), "gate": gate,
            "runs_over": runs_over(gate)}


def _recheck_floor(ctx: Any, p: Any) -> None:
    """The deterministic floor and the PluginAPI admission of this host, again, on the staged bytes."""
    from ouroboros.skill_review import _admission_gate, _run_deterministic_preflight

    failed = _run_deterministic_preflight(ctx, p.drive, p.skill, p.skill.content_hash, persist=False, staged=True)
    if failed is not None:
        raise SkillInstallError("preflight_failed", "The deterministic preflight does not pass for the staged files "
                                "now; nothing changed.", detail=str(failed.error or "")[:500])
    refused = _admission_gate(p.skill, p.drive, p.skill.content_hash, False)
    if refused is not None:
        raise SkillInstallError("plugin_api_admission", f"{refused.error} Nothing changed.")


def _installed_identity(p: Any, target: pathlib.Path) -> list:
    """Prove the current base's release, layout and installation just before committing to unload."""
    from ouroboros.skill_candidate import _installed_layout
    from ouroboros.skill_grant_follow import installation_token
    from ouroboros.skill_loader import load_skill

    name = p.installed.name
    identity = _identity(target)
    if not _is_directory_identity(identity):
        raise SkillInstallError("candidate_installed_changed", f"The installed {name} is no longer there.")
    installed = load_skill(target, p.drive)
    if (installed is None or installed.load_error or installed.content_hash != p.base_hash
            or installation_token(p.drive, name, target) != p.installation
            or _installed_layout(p.drive, target, p.bucket) != p.base_layout or _identity(target) != identity):
        raise SkillInstallError("candidate_installed_changed", f"The installed {name} or its installation changed "
                                "after review; nothing changed.")
    return identity


def _plain_note(folder: pathlib.Path, filename: str) -> Optional[bytes]:
    """A regular host note from this folder only. Absence is not inferred from unreadable bytes or a link."""
    from ouroboros.confined_files import confined_directory
    from ouroboros.marketplace.fetcher import _MAX_PER_FILE_BYTES
    from ouroboros.skill_candidate import _file_revision

    try:
        (folder / filename).lstat()
    except FileNotFoundError:
        return None
    with confined_directory(folder.parent, (folder.name,)) as directory:
        source, info = directory.open_for_read(filename)
        with source:
            if info.st_nlink != 1 or info.st_size > _MAX_PER_FILE_BYTES:
                raise ValueError("installation note is linked or too large")
            data = source.read(_MAX_PER_FILE_BYTES + 1)
            if len(data) != info.st_size or _file_revision(os.fstat(source.fileno())) != _file_revision(info):
                raise ValueError("installation note changed while being read")
            return data


def _stage_install_origin(p: Any, target: pathlib.Path, stage: pathlib.Path) -> Tuple[Optional[bytes], str]:
    """Carry the installed marketplace identity, never a note from the proposed package. With a durable source
    record, the carried note supplies no dependency declaration; a legacy Hub may still need its original declaration
    for conversion and can carry it only when it already matches the reviewed replacement."""
    from ouroboros.skill_install_record import read_install_record

    filename = _MARKETPLACE_NOTES.get(p.bucket)
    if not filename:
        return None, ""
    original = _plain_note(target, filename)
    if original is None:
        return None, ""
    note = json.loads(original)
    record = read_install_record(p.drive, p.installed.name) or {}
    slug = note.get("slug") if isinstance(note, dict) else None
    if (not isinstance(slug, str) or not slug or note.get("source") != p.bucket
            or (p.bucket == "clawhub" and note.get("sanitized_name") != p.installed.name)
            or (record.get("entry") and record["entry"] != slug)):
        raise ValueError("the installed marketplace note does not identify this source copy")
    if p.bucket == "clawhub" or record:
        note.pop("install_specs", None)
    if p.bucket == "clawhub":
        note["local_replacement_digest"] = p.skill.content_hash  # an explicit local landing is not a partial download
    written = (json.dumps(note, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    with (stage / filename).open("xb") as file:
        file.write(written)
    return original, hashlib.sha256(written).hexdigest()


def _matches_reviewed_files(path: pathlib.Path, journal: Dict[str, Any], *, extras: frozenset = frozenset()) -> bool:
    """Payload bytes in the original bucket, plus the reviewed layout and only separately proven host additions."""
    from ouroboros.skill_candidate import matches_candidate_layout
    from ouroboros.skill_source_catalog import tree_release_digest

    bucket = pathlib.Path(journal["target"]).parent.name
    try:
        if digest := journal.get("origin_note"):
            note = _plain_note(path, _MARKETPLACE_NOTES[bucket])
            if note is None or hashlib.sha256(note).hexdigest() != digest:
                return False
            extras = extras | {_MARKETPLACE_NOTES[bucket]}
        return (matches_candidate_layout(path, journal.get("layout"), recovery_caches=frozenset(),
                                         recovery_root_entries=extras)
                and tree_release_digest(path, bucket=bucket) == journal["candidate_hash"])
    except (OSError, KeyError, ValueError, RuntimeError):
        return False


def _check_specs(p: Any, skill: Any) -> None:
    from ouroboros.skill_dependencies import auto_install_specs_for_skill, normalize_declared_dependency_specs
    from ouroboros.skill_identity import manifest_declaration

    reviewed, _, _ = normalize_declared_dependency_specs(manifest_declaration(p.skill.manifest))
    if auto_install_specs_for_skill(p.drive, skill) != reviewed:
        raise SkillInstallError("candidate_dependencies_mismatch", "The installed source's effective dependencies "
                                "differ from the reviewed declaration.")


def _check_live_refusal(refusal: str) -> None:
    if refusal:
        reason = {
            "live_call_active": "A live call is using this skill; retry after it ends.",
            "skill_in_use": "This skill has running work; retry after it ends.",
        }.get(refusal, "This process could not coordinate access to this skill; retry when available.")
        raise SkillInstallError(refusal, reason)


# --- the landing ------------------------------------------------------------------------------------------------------

def _land(p: Any, record: Dict[str, Any]) -> Tuple[Dict[str, Any], bool, bool]:
    """Journal, unload, then two renames: the installed folder aside, the stage into its place."""
    from ouroboros.extension_loader import is_extension_live, unload_extension
    from ouroboros.extension_registry_state import _lifecycle_lock_for, realtime_load_refusal
    from ouroboros.marketplace.install import snapshot_lifecycle_state
    from ouroboros.platform_file_rename import rename_exclusive
    from ouroboros.skill_candidate import _installed_layout
    from ouroboros.skill_loader import load_enabled
    from ouroboros.skill_source_catalog import tree_release_digest

    name = p.installed.name
    target, stage = pathlib.Path(p.installed.skill_dir), pathlib.Path(p.skill.skill_dir)
    key = uuid.uuid4().hex[:12]
    aside = target.parent / ".rollback" / f"{name}.activation-{key}"
    with _lifecycle_lock_for(name):
        _check_live_refusal(realtime_load_refusal(name))
        staged = _identity(stage)
        if not _is_directory_identity(staged):
            raise SkillInstallError("candidate_changed", "The private candidate folder is no longer there.")
        was_live = bool(is_extension_live(name, p.drive))
        was_enabled = load_enabled(p.drive, name)
        try:
            prior_note, note_digest = _stage_install_origin(p, target, stage)
            state = snapshot_lifecycle_state(p.drive, name, strict=True)
            switch = _switch_path(p.drive, name)
            journal = {
                "schema_version": _SCHEMA_VERSION, "id": key, "skill": name, "phase": "landing",
                "record_id": str(record.get("record_id") or ""), "base_hash": p.base_hash,
                "candidate_hash": p.skill.content_hash, "layout": p.layout, "installation": p.installation,
                "extension": bool(p.installed.manifest.is_extension() or p.skill.manifest.is_extension()),
                "target": str(target), "aside": str(aside), "staged": str(stage),
                "staged_identity": staged, "origin_note": note_digest,
                "lifecycle": {file: _b64(blob) for file, blob in state.items()},
                "switch": _b64(switch.read_bytes() if switch.is_file() else None),
                "started_at": utc_now_iso(),
            }
            _check_stage(p, stage, journal)
            previous = journal["previous_identity"] = _installed_identity(p, target)
            aside.parent.mkdir(exist_ok=True)
            if aside.parent.resolve() != aside.parent or not _is_directory_identity(_identity(aside.parent)):
                raise OSError("the rollback directory is not an ordinary folder in the installed bucket")
            _write_journal(p.drive, name, journal)
        except (OSError, ValueError) as exc:
            raise SkillInstallError("activation_unprepared", f"The way back to the installed {name} could not be "
                                    f"recorded ({exc}); nothing changed.") from exc
        p.handoff_stage()
        displaced = False
        try:
            unload_extension(name)
            rename_exclusive(target, aside)
            displaced = True
            moved = _identity(aside)
            if moved != previous:
                if _is_directory_identity(moved):
                    # Our completed rename moved a newer folder. Record it as the object to put back, without
                    # authorizing projection or treating it as the reviewed base.
                    journal["displaced_identity"] = moved
                    _write_journal(p.drive, name, journal)
                raise SkillInstallError("candidate_installed_changed", "The folder changed while unloading.")
            _check_stage(p, stage, journal)
            marker = _MARKETPLACE_NOTES.get(p.bucket)
            if (_installed_layout(p.drive, aside, p.bucket) != p.base_layout
                    or tree_release_digest(aside, bucket=p.bucket) != p.base_hash or _identity(aside) != previous
                    or (marker and _plain_note(aside, marker) != prior_note)):
                raise SkillInstallError("candidate_installed_changed", "The installed files changed while unloading.")
            rename_exclusive(stage, target)
        except (OSError, RuntimeError, ValueError) as exc:
            _raise_returned(p.drive, name, journal, f"its reviewed files could not be put in place ({exc})",
                            reconcile=was_live or journal["extension"], cause=exc, gap_owned=displaced)
    return journal, was_live, was_enabled


def _check_stage(p: Any, stage: pathlib.Path, journal: Dict[str, Any]) -> None:
    if (_identity(stage) != journal["staged_identity"] or not _matches_reviewed_files(stage, journal)
            or _identity(stage) != journal["staged_identity"]):
        raise SkillInstallError("candidate_changed", "The private copy's layout or content no longer matches the review.")
    _check_specs(p, p.skill)


def _finish(ctx: Any, p: Any, record: Dict[str, Any], decision: Dict[str, Any], journal: Dict[str, Any],
            was_live: bool, was_enabled: bool, *, reason: str, repo_path: Optional[str]) -> Dict[str, Any]:
    """Project the verdict, build the dependencies, turn on and reconcile as the owner's switch allows (a worker asks
    the server to follow, also when an extension gave way to another type). Any failure before the journal says
    ``done`` returns the previous installation; missing grants are not a failure, and nothing after ``done`` turns
    the finished activation into a failed one."""
    from ouroboros.skill_dependencies import ensure_skill_dependencies
    from ouroboros.skill_lifecycle_actions import _reload_accepted, reconcile_turn_on_when_ready
    from ouroboros.skill_loader import find_skill

    name = p.installed.name
    try:
        landed = find_skill(p.drive, name, repo_path=repo_path)
        if (landed is None or landed.load_error or landed.content_hash != journal["candidate_hash"]
                or _identity(landed.skill_dir) != journal["staged_identity"]):
            raise RuntimeError("the files in place are not the reviewed copy")
        _check_specs(p, landed)
        _project(ctx, p.drive, landed, record)
        landed = find_skill(p.drive, name, repo_path=repo_path)  # including the verdict just projected for these files
        if (landed is None or landed.load_error or landed.content_hash != journal["candidate_hash"]
                or _identity(landed.skill_dir) != journal["staged_identity"]):
            raise SkillInstallError("candidate_changed", "The landed files changed before setup.")
        _check_specs(p, landed)
        deps_status, deps_error = ensure_skill_dependencies(p.drive, landed)
        if deps_status not in {"installed", "not_required"}:
            raise RuntimeError(f"its packages are {deps_status}" + (f": {deps_error}" if deps_error else ""))
        turn_on = reconcile_turn_on_when_ready(p.drive, name, repo_path=repo_path,
                                               reason="reviewed replacement activated")["action"]
        facts = {} if turn_on == "load_error" else _reload_accepted(
            p.drive, landed, repo_path, replaced_extension=p.installed.manifest.is_extension())
        if turn_on == "load_error" or facts.get("load_error"):
            words = str(facts.get("load_error") or "load error").splitlines()[0][:300]
            raise RuntimeError(f"it could not start: {words}")
        changed_peers = _changed_conflict_peers(p, landed, was_enabled=was_enabled, repo_path=repo_path)
        done = {**journal, "phase": "done", **({"conflict_peers": changed_peers} if changed_peers else {})}
        _write_journal(p.drive, name, done)
    except Exception as exc:
        _raise_returned(p.drive, name, journal, f"it was not activated: {exc}",
                        reconcile=was_live or journal["extension"], cause=exc)
    ended, kept = _complete(p.drive, name, done, reconcile_facts=facts)
    return _report(ctx, p, record, decision, deps_status, turn_on, facts, ended=ended, kept=kept, reason=reason,
                   repo_path=repo_path, identity=journal["staged_identity"])


def _changed_conflict_peers(p: Any, landed: Any, *, was_enabled: bool, repo_path: Optional[str]) -> list[str]:
    """Select actual enabled extensions whose symmetric conflict with the replaced name changed."""
    from ouroboros.skill_conflicts import enabled_skill_conflicts
    from ouroboros.skill_loader import _skill_location_inventory, discover_skill_identity, load_enabled
    from ouroboros.skill_peer_inventory import discover_conflict_peers

    name, drive = landed.name, p.drive
    enabled = load_enabled(drive, name)
    if enabled == was_enabled and (not enabled or set(p.installed.conflicts) == set(landed.conflicts)):
        return []  # no change in either direction is possible, even with a peer's declaration
    locations = _skill_location_inventory(drive, repo_path=repo_path)
    peers = list(discover_conflict_peers(drive, name, repo_path=repo_path, locations=locations))
    before = set(enabled_skill_conflicts(p.installed, peers, drive_root=drive)) if was_enabled else set()
    after = set(enabled_skill_conflicts(landed, peers, drive_root=drive)) if enabled else set()
    return [peer for peer in sorted(before ^ after) if any(
        skill.enabled and skill.manifest.is_extension()
        for skill in discover_skill_identity(drive, peer, repo_path=repo_path, locations=locations))]


def _request_conflict_peers(drive: pathlib.Path, names: list[str]) -> Dict[str, str]:
    """Use the server's ordinary pickup and Live deferral, including when activation runs on the server."""
    from ouroboros.extension_reconcile_queue import request_extension_reconcile

    results = {}
    for peer in names:
        try:
            request_extension_reconcile(drive, peer, reason="reviewed replacement changed a skill conflict",
                                        source="skill_candidate_activation")
        except Exception:
            log.warning("Could not request conflict reconciliation for extension %s", peer, exc_info=True)
            results[peer] = "request_failed"
        else:
            results[peer] = "requested"
    return results


def _project(ctx: Any, drive: Any, landed: Any, record: Dict[str, Any]) -> None:
    """The recorded verdict into ``review.json`` for the landed bytes, with the grants that follow from it (the
    owner's auto-grant setting); the same projection a settled review gets."""
    from ouroboros.review_ledger import ledger_root
    from ouroboros.skill_review import _outcome_from_result, _persist_projection, skill_review_usage_root
    from ouroboros.tools.review_change import review_result

    delivery = ((record.get("brief") or {}).get("skill") or {}).get("delivery") or {}
    outcome = _outcome_from_result(landed, SimpleNamespace(tree_sha=landed.content_hash, delivery=delivery),
                                   review_result(record, reused=True), rebuttal_sha="",
                                   usage_root=skill_review_usage_root(ctx, drive), custody_root=ledger_root(ctx))
    _persist_projection(ctx, landed, pathlib.Path(drive), outcome)
    review = landed.review
    if (review.content_hash != landed.content_hash or review.record_id != outcome.record_id
            or review.status != outcome.status):
        raise RuntimeError(outcome.error or "its review record could not be projected")


def _report(ctx: Any, p: Any, record: Dict[str, Any], decision: Dict[str, Any], deps_status: str, turn_on: str,
            facts: Dict[str, Any], *, ended: bool, kept: str, reason: str, repo_path: Optional[str],
            identity: list) -> Dict[str, Any]:
    """What is true after the landing: the switch, the grants, whether the server was asked to follow, what runs.
    Never raises: the activation is finished whatever this reading finds."""
    name, drive = p.installed.name, p.drive
    server = str(facts.get("extension_server_reconcile") or "")
    enabled, state, modified = False, "installed_state_unread", None
    blockers, source = [], ""
    try:
        from ouroboros.extension_liveness import runtime_state_for_loaded_skill
        from ouroboros.review_overrides import note_skill_over_review
        from ouroboros.skill_install_record import read_install_record
        from ouroboros.skill_loader import _skill_location_inventory, discover_skill_identity
        from ouroboros.skill_peer_inventory import discover_conflict_peers
        from ouroboros.skill_readiness import skill_readiness_for_execution

        locations = _skill_location_inventory(drive, repo_path=repo_path)
        current = next(iter(discover_skill_identity(drive, name, repo_path=repo_path, locations=locations)), None)
        if (current is not None and current.content_hash == p.skill.content_hash
                and _identity(current.skill_dir) == identity):
            enabled, source = current.enabled, current.source
            peers = list(discover_conflict_peers(drive, name, repo_path=repo_path, locations=locations))
            readiness = skill_readiness_for_execution(drive, current, skills=peers)
            blockers = readiness.blockers
            if enabled:
                note_skill_over_review(ctx, name, readiness.review_gate, "candidate_activate")
            runtime = (runtime_state_for_loaded_skill(current, drive, skills=peers)
                       if readiness.ready and current.manifest.is_extension() else {})
            live = (runtime.get("live_loaded") and runtime.get("desired_live") if current.manifest.is_extension()
                    else not current.manifest.is_script() or not current.entry_gap)
            state = ("installed_disabled" if not enabled
                     else "installed_awaiting_grants" if readiness.grant_status.get("blocked")
                     else "installed_blocked" if not readiness.ready
                     else "server_reconciliation_failed" if server == "request_failed"
                     else "server_reconciliation_requested" if server == "requested"
                     else "active" if live else "installed_not_live")
        else:
            state = "installation_changed"
        base = str((read_install_record(drive, name) or {}).get("base_digest") or "")
        modified = (current.content_hash != base) if source and base else None
    except Exception:
        log.warning("The state of the activated %s could not be read", name, exc_info=True)
    out = {
        "ok": True, "mode": "activate", "skill": name, "activation": state, "enabled": enabled,
        "record_id": str(record.get("record_id") or ""), "base_hash": p.base_hash,
        "candidate_hash": p.skill.content_hash, "review_status": decision["status"],
        "aggregate": decision["aggregate"], "gate": str(decision["gate"].get("blocking_reason") or ""),
        "runs_over": decision["runs_over"], "deps_status": deps_status, "turn_on": turn_on,
        "previous_kept": kept, "old_grant_ended": ended, "readiness_blockers": blockers,
        **({"source": source, "previous_source": p.installed.source} if source else {}),
        **({"modified": modified} if modified is not None else {}),
        **{key: value for key, value in facts.items() if key.startswith("extension_") and value},
        "message": (f"The reviewed replacement of {name} was installed ({state}). "
                    + (" These local replacement files have External provenance. "
                       if p.installed.is_self_authored and source == "external" else "")
                    + (f"The previous copy is kept at {kept}." if kept else "The previous copy was not found.")
                    + (" The server could not be asked to reconcile some conflicting extensions."
                       if "request_failed" in facts.get("extension_peer_reconcile", {}).values() else "")
                    + ("" if ended else " The earlier installation's grant receipt could not be ended yet; the "
                       "next activation or restart finishes it.")),
    }
    _event(drive, "skill_candidate_activated", skill=name, record_id=out["record_id"], base_hash=p.base_hash,
           candidate_hash=p.skill.content_hash, review_status=out["review_status"], aggregate=out["aggregate"],
           gate=out["gate"], runs_over=out["runs_over"], activation=state, reason=str(reason or ""),
           task_id=str(getattr(ctx, "task_id", "") or ""))
    if out["runs_over"]:
        log.warning("%s was activated over %s (record %s, verdict %s): %s", name, out["runs_over"], out["record_id"],
                    out["aggregate"], reason or "no reason given")
    return out


def _complete(drive: Any, name: str, journal: Dict[str, Any], *,
              reconcile_facts: Optional[Dict[str, Any]] = None) -> Tuple[bool, str]:
    """After a finished landing, while its copy is still the installation at the target: the standard end of the
    replaced installation's receipt and waiting allow (``end_receipt``, keeping every decision of the copy in place)
    and the earlier folder kept as ``.previous``; a later installation there keeps both. The journal goes once the
    end is durable. Returns whether it is, and where the earlier copy is now (verified by identity, "" if not
    found). Never raises; safe to repeat."""
    from ouroboros.skill_grant_follow import end_receipt
    from ouroboros.skill_install_record import keep_previous_payload

    target, aside, previous = pathlib.Path(journal["target"]), pathlib.Path(journal["aside"]), journal["previous_identity"]
    ended = False
    try:
        ours = _identity(target) == journal["staged_identity"] and not _other_installation(drive, name, target)
        if ours and (peers := journal.get("conflict_peers")):
            requests = _request_conflict_peers(pathlib.Path(drive), peers)
            if reconcile_facts is not None:
                reconcile_facts["extension_peer_reconcile"] = requests
        ended = not ours or end_receipt(pathlib.Path(drive), name, restored_payload=target)
        if ours and _identity(aside) == previous:
            keep_previous_payload(aside, name)
    except Exception:
        log.warning("Finishing the activation of %s did not complete; its journal stays", name, exc_info=True)
    kept = next((str(path) for path in (aside.with_name(f"{name}.previous"), aside) if _identity(path) == previous), "")
    if ended:
        _retire_journal(drive, name, journal)
    else:
        log.error("The grant receipt of the installation %s replaced was not ended; its journal stays", name)
    return bool(ended), kept


# --- the way back ------------------------------------------------------------------------------------------------------

def _other_installation(drive: Any, name: str, target: pathlib.Path, *, repo_path: Optional[str] = None) -> bool:
    """Lifecycle state belongs to the name across buckets, not just to the target path."""
    from ouroboros.skill_loader import _skill_location_conflict_error

    return bool(_skill_location_conflict_error(pathlib.Path(drive), name=name, location=target.parent.name,
                                               target_dir=target, repo_path=repo_path))


def owns_activation_gap(drive: pathlib.Path, name: str, *, repo_path: Optional[str] = None) -> bool:
    """Prove a missing name belongs to this interrupted swap without opening any payload for execution."""
    journal = _read_journal(drive, name)
    if not journal or journal["phase"] != "landing":
        return False
    target, aside, stage = (pathlib.Path(journal[key]) for key in ("target", "aside", "staged"))
    previous = journal.get("displaced_identity", journal["previous_identity"])
    rejected = aside.with_name(f"{name}.rejected-{journal['id']}")
    try:
        return (_identity(target) is None and _identity(aside) == previous
                and journal["staged_identity"] in (_identity(stage), _identity(rejected))
                and not _other_installation(drive, name, target, repo_path=repo_path))
    except (OSError, RuntimeError, ValueError):
        return False


def _raise_returned(drive: Any, name: str, journal: Dict[str, Any], what: str, *, reconcile: bool,
                    cause: BaseException, gap_owned: bool = False) -> None:
    outcome, rejected = _restore(drive, name, journal, reconcile=reconcile, gap_owned=gap_owned)
    kept = f" A copy that could not be shown to match the reviewed release is kept at {rejected}." if rejected else ""
    code = cause.code if isinstance(cause, SkillInstallError) else "activation_failed"
    raise SkillInstallError(code if outcome == "restored" else "restore_failed",
                            f"{name}: {what}; {_AFTER[outcome]}{kept}", restored=outcome == "restored",
                            record_id=str(journal.get("record_id") or "")) from cause


def _restore(drive: Any, name: str, journal: Dict[str, Any], *, reconcile: bool = True,
             gap_owned: bool = False) -> Tuple[str, str]:
    """Restore the previous folder by identity. Undo landed state before exposing that folder, so a subsequent
    Grant or review of the previous version can never be replayed over. The stage or rejected inode distinguishes
    a rename gap from a later removal. A different installation stands, including in another bucket. ``failed``
    keeps custody for a retry; the second value names a changed copy left in place."""
    from ouroboros.extension_loader import unload_extension
    from ouroboros.extension_registry_state import _lifecycle_lock_for
    from ouroboros.marketplace.install import restore_lifecycle_state
    from ouroboros.platform_file_rename import rename_exclusive
    from ouroboros.skill_uninstall_state import reconcile_after_aborted_change

    target, aside, stage = (pathlib.Path(journal[key]) for key in ("target", "aside", "staged"))
    previous, landed = journal.get("displaced_identity", journal["previous_identity"]), journal["staged_identity"]
    rejected = aside.with_name(f"{name}.rejected-{journal['id']}")
    try:
        with _lifecycle_lock_for(name):
            current, outcome = _identity(target), "restored"
            ours = current == landed or (current is None and (gap_owned or landed in (_identity(stage), _identity(rejected))))
            if _other_installation(drive, name, target) or (current != previous and not ours):
                outcome = "superseded"
            elif current != previous and _identity(aside) != previous:
                outcome = "previous_missing"
            elif current != previous:
                unload_extension(name)
                if current == landed:
                    rename_exclusive(target, rejected)
                if _identity(rejected) == landed:  # projection could only have started after this copy landed
                    if errors := restore_lifecycle_state(pathlib.Path(drive), name, {
                            file: _unb64(text) for file, text in journal["lifecycle"].items()}):
                        raise OSError("; ".join(errors))
                    _restore_switch(_switch_path(drive, name), _unb64(journal["switch"]))
                rename_exclusive(aside, target)
    except OSError:
        log.exception("The previous %s was not returned; its journal stays at %s", name, journal_path(drive, name))
        return "failed", ""
    kept = ""
    if outcome == "previous_missing":
        return outcome, ""  # keep the journal and both derived copies for recovery
    for leftover in (rejected, stage):  # the unchanged reviewed copy is ours; anything else is kept
        try:
            if _identity(leftover) != landed:
                continue
            if _matches_reviewed_files(leftover, journal, extras=_rollback_caches(leftover, target)):
                shutil.rmtree(leftover)
                continue
        except OSError:
            log.warning("The rollback copy at %s was not removed", leftover, exc_info=True)
        kept = str(leftover)
    if outcome != "restored":
        log.error("An interrupted activation of %s left %s; nothing at the target was replaced (earlier copy: %s)",
                  name, outcome, aside)
    if kept:
        log.warning("The rollback copy of %s could not be shown disposable and is kept at %s", name, kept)
    _retire_journal(drive, name, journal)
    if outcome == "restored" and reconcile:
        reconcile_after_aborted_change(pathlib.Path(drive), name, retry_load_error=True)
    _event(drive, "skill_candidate_activation_rolled_back", skill=name, record_id=str(journal.get("record_id") or ""),
           candidate_hash=str(journal.get("candidate_hash") or ""), outcome=outcome, kept=kept)
    return outcome, kept


def _rollback_caches(copy: pathlib.Path, live: pathlib.Path) -> frozenset:
    """Accept the host npm link in a rejected installation even when its absolute name now points to the old
    installation. Compare its recorded spelling and the real directories inside this copy; never follow the link."""
    from ouroboros.marketplace.isolated_deps import ENV_DIRNAME

    names = set()
    if _is_directory_identity(_identity(copy / ENV_DIRNAME)):
        names.add(ENV_DIRNAME)
    link, suffix = copy / "node_modules", pathlib.Path(ENV_DIRNAME) / "node" / "node_modules"
    if (link.is_symlink() and ENV_DIRNAME in names and _is_directory_identity(_identity(copy / suffix.parent))
            and _is_directory_identity(_identity(copy / suffix))):
        raw = os.readlink(link)
        if os.name == "nt":  # the OS may return an absolute symlink's extended-length spelling
            raw = raw.removeprefix("\\\\?\\")
        if pathlib.Path(raw) in (suffix, live / suffix):
            names.add(link.name)
    return frozenset(names)


def _restore_switch(path: pathlib.Path, saved: Optional[bytes]) -> None:
    """The switch returns to what it was only while its last writer is this activation's own turn-on (or that
    turn-on's load-error revert); anyone else's choice since stands."""
    try:
        now = path.read_bytes()
    except FileNotFoundError:
        return
    if now == saved or (read_json_dict(path) or {}).get("actor") not in _OWN_SWITCH_ACTORS:
        return
    if saved is None:
        path.unlink()
    else:
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
        tmp.write_bytes(saved)
        os.replace(tmp, path)


def settle_interrupted_activation(drive_root: Any, name: str) -> str:
    """Host restart, inside the lane: settle an activation using its verified journal alone."""
    journal = _pending_journal(drive_root, name)
    return _settle(drive_root, name, journal) if journal else ""


def _pending_journal(drive_root: Any, name: str) -> Optional[Dict[str, Any]]:
    path = journal_path(drive_root, name)
    if not path.exists() and not path.is_symlink():
        return None
    journal = _read_journal(drive_root, name)
    if journal is None:
        raise SkillInstallError("restore_failed", f"The journal of an interrupted activation of {name} is not one this "
                                f"host wrote; it was kept at {path} and nothing was changed.")
    return journal


def _settle(drive_root: Any, name: str, journal: Dict[str, Any]) -> str:
    """Settle the exact journal just read, after the caller's authorization if it is a tool operation."""
    if journal["phase"] == "done":
        if not _complete(drive_root, name, journal)[0]:
            raise SkillInstallError("activation_unsettled", f"The finished activation of {name} could not end the "
                                    "replaced installation's grant receipt yet; its journal stays. Nothing changed.")
        outcome = "finished"
    else:
        from ouroboros.extension_registry_state import live_skill_replacement_guard, realtime_load_refusal

        with live_skill_replacement_guard(drive_root, name) as refusal:
            _check_live_refusal(refusal or realtime_load_refusal(name))
            outcome, _ = _restore(drive_root, name, journal)
        if outcome in {"failed", "previous_missing"}:
            raise SkillInstallError("restore_failed", f"The previous {name} could not be returned after an "
                                    "interrupted activation; the journal and both copies were kept.")
    return {"restored": "restored_previous"}.get(outcome, outcome)


def settle_activations_at_startup(drive_root: Any) -> list[str]:
    """At startup, in the lane: settle every journal a restart left (before kept updates settle)."""
    from ouroboros.contracts.skill_payload_policy import skill_activation_journal_dir
    from ouroboros.skill_lifecycle_queue import LifecycleJobOptions, run_lifecycle_job_blocking

    drive = pathlib.Path(drive_root)
    restored = []
    for path in sorted(skill_activation_journal_dir(drive).glob("*.json")):
        name = path.stem
        try:
            outcome = run_lifecycle_job_blocking(
                kind="update_settle", target=name, source="skills", options=LifecycleJobOptions(drive_root=drive),
                runner=lambda name=name: settle_interrupted_activation(drive_root, name))
            if outcome == "restored_previous":
                restored.append(name)
        except Exception:
            log.warning("The interrupted activation of %s was not settled; its journal stays at %s", name, path,
                        exc_info=True)
    return restored


# --- the journal ------------------------------------------------------------------------------------------------------

def _identity(path: Any) -> Optional[list]:
    """A directory's ``[st_dev, st_ino]`` (``None``: absent); anything else never matches a recorded folder."""
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None
    is_link = getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    return [info.st_dev, info.st_ino] if stat.S_ISDIR(info.st_mode) and not is_link else ["not_a_directory"]


def _is_directory_identity(identity: Any) -> bool:
    return (isinstance(identity, list) and len(identity) == 2 and all(type(item) is int for item in identity)
            and identity[1] != 0)


def _switch_path(drive: Any, name: str) -> pathlib.Path:
    from ouroboros.contracts.skill_payload_policy import skill_state_dir_path

    return skill_state_dir_path(pathlib.Path(drive), name) / "enabled.json"


def _b64(blob: Optional[bytes]) -> Optional[str]:
    return None if blob is None else base64.b64encode(blob).decode("ascii")


def _unb64(text: Optional[str]) -> Optional[bytes]:
    return None if text is None else base64.b64decode(text)


def _write_journal(drive: Any, name: str, journal: Dict[str, Any]) -> None:
    path = journal_path(drive, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, journal, fsync=True)


def _retire_journal(drive: Any, name: str, journal: Dict[str, Any]) -> None:
    stage = pathlib.Path(journal["staged"])
    for folder in (stage.parent, stage.parent.parent):
        try:
            folder.rmdir()  # remove only the empty containers of this journal's stage
        except OSError:
            break
    try:
        journal_path(drive, name).unlink(missing_ok=True)
    except OSError:
        log.error("The finished activation journal of %s could not be removed", name, exc_info=True)


def _read_journal(drive_root: Any, name: str) -> Optional[Dict[str, Any]]:
    """The journal of ``name`` exactly as an activation writes it, naming only the folders it uses; else ``None``."""
    from ouroboros.contracts.skill_manifest import canonical_skill_name
    from ouroboros.contracts.skill_payload_policy import SKILL_PAYLOAD_BUCKETS
    from ouroboros.marketplace.install import LIFECYCLE_SNAPSHOT_FILENAMES
    from ouroboros.skill_identity import is_release_digest

    try:
        drive = pathlib.Path(drive_root).resolve()
        path = journal_path(drive, name)
        if path.resolve() != path:
            return None
        data = read_json_dict(path)
        skill, key = str(data["skill"]), str(data["id"])
        target, aside, stage = (pathlib.Path(data[field]) for field in ("target", "aside", "staged"))
        bucket = target.parent.name
        texts = [*data["lifecycle"].values(), data["switch"]]
        origin = data.get("origin_note", "")
        peers = data.get("conflict_peers", [])
        return data if (
            data["schema_version"] in {1, _SCHEMA_VERSION} and skill == name == canonical_skill_name(name)
            and _ID.fullmatch(key) and data["phase"] in {"landing", "done"} and bucket in SKILL_PAYLOAD_BUCKETS
            and target == drive / "skills" / bucket / skill
            and aside == target.parent / ".rollback" / f"{skill}.activation-{key}"
            and stage.name == skill and stage.parent.name == bucket
            and stage.parent.parent.name.startswith("skill-candidate-")
            and stage.parent.parent.parent == drive / "state"
            and all(folder.resolve() == folder for folder in (target, aside, stage))
            and isinstance(data["extension"], bool) and isinstance(data["candidate_hash"], str)
            and all(_is_directory_identity(data[field]) for field in ("previous_identity", "staged_identity"))
            and ("displaced_identity" not in data or _is_directory_identity(data["displaced_identity"]))
            and (origin == "" or (bucket in _MARKETPLACE_NOTES and is_release_digest(origin)))
            and isinstance(peers, list) and (not peers or data["phase"] == "done")
            and all(isinstance(peer, str) and peer not in {name, "_unnamed"}
                    and peer == canonical_skill_name(peer) for peer in peers)
            and set(data["lifecycle"]) <= set(LIFECYCLE_SNAPSHOT_FILENAMES)
            and all(text is None or isinstance(text, str) for text in texts)
        ) else None
    except (KeyError, TypeError, ValueError, AttributeError, OSError, RuntimeError):
        return None


def _event(drive: Any, kind: str, **fields: Any) -> None:
    """The durable trace beside the projected verdict (best effort, as every skill lifecycle event)."""
    try:
        append_jsonl(pathlib.Path(drive) / "logs" / "events.jsonl", {"ts": utc_now_iso(), "type": kind, **fields})
    except Exception:
        log.debug("Failed to append %s", kind, exc_info=True)


__all__ = ["activate_candidate", "journal_path", "owns_activation_gap", "settle_activations_at_startup",
           "settle_interrupted_activation"]
