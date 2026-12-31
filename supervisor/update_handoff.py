"""Read-only evidence for an interrupted managed Update rollback.

Reader contract only; this revision does not activate the boot writer.
Under the Update lock, boot must call require_origin() before saving the
pre-import observation. The previous commit identifies the writer.
Only the initiating executor can supply a launch_binding. Earlier writers
with durable progress must have linked the same attempt. Before links,
two profiles can match the same Update. Their observations are diagnostic only.
After protecting local work the boot owner calls prepare(), then writes and
rereads the handoff before the first checkout effect. The offline command
verifies the stopped installation, index and files before calling verify().
None of these readings authorizes a resolver, a Git retry or a restart.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from ouroboros import install_identity, launch_roots, store_switch as switch, utils
from ouroboros.git_observation import local_git_objects, read_target_files
from ouroboros.git_selection import read_git_marker
from ouroboros.installation_stop import confirm_absent
from supervisor import git_ops, git_ops_updates, offline_installation as offline


_DOOR = "boot_smoke_rollback"
_PHASE = "rollback_handoff"
_EXISTING = "boot_with_existing_stores"
_NEEDS = {"facts", "money", "handles", "threads", "dialogue"}
_INTENT_FIELDS = {"door", "attempt_id", "target_sha", "target_ref", "reason", "requested_at"}
_SWITCH_FIELDS = ("attempt_id", "requested_at", "pre_update_sha", "pre_update_branch",
                  "target_sha", "merge_commit", "stash_sha")
# The resolver can be re-enqueued and commit after the first observation.
# Its original root, the two pins and the local work belong to the attempt.
_START_FIELDS = ("attempt_id", "requested_at", "target_ref", "update_channel", "base_sha", "strategy",
                 "pre_update_dirty_count", "owner_chat_id", "local_snapshot", "stash_sha",
                 "local_work_carrier", "stash_rescue_path", "launch_binding", "progress_linked",
                 "keep_branch", "rescue_path")
_ASSISTED = ("materializing_assisted", "assisted_resolution", "committing_assisted")
_CLEANUP = {
    "finalize_intent_cleanup_failed", "finalize_marker_cleanup_failed", "diverged_marker_cleanup_failed",
    "replace_abandon_intent_cleanup_failed", "replace_abandon_tx_cleanup_failed", "stash_recovery_marker_cleanup_failed",
    "stash_marker_cleanup_failed", "rollback_restart_pending",
}
_OID = r"[0-9a-f]{40}(?:[0-9a-f]{24})?"
_RESOLVER = r"update_assisted_merge_[0-9a-f]{8}"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value) -> str:
    return hashlib.sha256(offline.encoded(value)).hexdigest()


def rollback_switch_attempt(tx: dict) -> str:
    """Address of the actual export. Keep the switch owner's separators and absent fields as nulls."""
    try:
        raw = json.dumps([tx.get(key) for key in _SWITCH_FIELDS], sort_keys=True, allow_nan=False).encode()
    except (AttributeError, TypeError, RecursionError) as exc:
        raise ValueError("Invalid rollback attempt.") from exc
    return "rollback" + hashlib.sha256(raw).hexdigest()


@contextmanager
def _reading():
    with local_git_objects():
        try:
            yield
        except KeyError as exc:
            raise ValueError(f"Missing rollback evidence field {exc}.") from exc
        except (TypeError, AttributeError, RuntimeError, OverflowError, subprocess.SubprocessError) as exc:
            raise ValueError(f"Cannot verify rollback evidence: {exc}") from exc


def _time(value):
    _require(_text(value), "Missing time in rollback evidence.")
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    _require(stamp.tzinfo is not None, "Missing time zone in rollback evidence.")
    return stamp


def _text(value):
    return isinstance(value, str) and bool(value.strip())


def _count(value):
    return type(value) is int and value >= 0


def _version(row, key="_schema_version", *, optional=False):
    if not optional or key in row:
        _require(type(row.get(key)) is int and row[key] == 1, f"Unsupported rollback record {key}.")


def _transaction(tx, phase):
    """Interpret the writer's phase before it is replaced by the inert handoff."""
    _version(tx, optional=tx["phase"] != _PHASE)
    if phase == "gate_blocked":
        reason = tx.get("gate_blocked_reason")
        _require(_text(reason) and reason not in _CLEANUP, "No outstanding rollback at this Update gate.")
        phase = tx.get("gate_blocked_from_phase")
    _require(phase in ("pending_boot_smoke", "applying_replace", *_ASSISTED)
             and tx.get("gate_blocked_from_phase") != "rolling_back",
             "An interrupted rollback or unknown Update phase cannot authorize another checkout.")
    base, target = tx["pre_update_sha"], tx["target_sha"]
    _require(re.fullmatch(_OID, base) and re.fullmatch(_OID, target) and len(base) == len(target)
             and _text(tx["pre_update_branch"]) and tx.get("base_sha", base) == base
             and _count(tx.get("boot_attempts", 0)) and _count(tx.get("resolution_attempts", 0))
             and tx.get("rollback_attempted", False) is False and isinstance(tx.get("postcommit_resume", {}), dict)
             and not ({"stash_restore", "stash_restored", "rollback_handoff", "rollback_outcome"} & tx.keys()),
             "Cannot identify an open Update and its local work.")
    assisted, replace = "task_id" in tx, tx.get("strategy") == "replace"
    commit, smoke = tx.get("merge_commit"), tx.get("pre_restart_smoke")
    if phase in _ASSISTED:
        _require(assisted and tx.get("pre_restart_smoke", "pending") == "pending"
                 and ("merge_commit" not in tx or phase == "committing_assisted"),
                 "Unexpected resolver phase, commit or smoke result.")
    else:
        _require("merge_commit" in tx and smoke in ("pending", "passed"), "Missing Update commit or smoke state.")
    if replace:
        dirty = tx["pre_update_dirty_count"]
        _require(not assisted and commit == target and _count(dirty) and "stash_sha" not in tx
                 and (phase != "applying_replace" or smoke == "pending")
                 and (base != target or dirty > 0 and smoke == "passed"), "Cannot identify the replacement target.")
    else:
        _require("strategy" not in tx and phase != "applying_replace" and base != target
                 and (assisted or tx.get("rollback_attempted") is False), "Unknown Update strategy.")
        if "merge_commit" in tx:
            _require(re.fullmatch(_OID, commit) and len(commit) == len(base) and commit != base, "Invalid commit.")
    if not assisted or "attempt_id" in tx:
        _require(re.fullmatch(r"[0-9a-f]{12}", tx["attempt_id"]), "Invalid Update attempt ID.")
        if not replace:
            # The automatic 7.0 marker has neither a base alias nor a request time.
            _require(isinstance(tx["stash_sha"], str) and (
                "base_sha" in tx and _text(tx.get("requested_at")) or
                not ({"base_sha", "requested_at", "local_work_carrier"} & tx.keys())), "Incomplete Update attempt.")
    else:
        _require("stash_sha" not in tx and "local_work_carrier" not in tx, "Unexpected legacy resolver stash.")
    stash = tx.get("stash_sha", "")
    carrier = "stash" if stash else "none"
    _require((not stash or re.fullmatch(_OID, stash) and len(stash) == len(base))
             and tx.get("local_work_carrier", carrier) == carrier
             and tx.get("stash_restore_status", "") in (("", "preserved") if stash else ("", "not_needed")),
             "Local changes are not in a verifiable rollback state.")
    if assisted:
        snapshot = tx["local_snapshot"]
        _require(re.fullmatch(_RESOLVER, tx["task_id"])
                 and re.fullmatch(_RESOLVER, tx.get("original_root_task_id", tx["task_id"]))
                 and tx["base_sha"] == base and _text(tx["requested_at"])
                 and (snapshot == base or ("attempt_id" in tx and not stash and snapshot == "")
                      or ("attempt_id" not in tx and re.fullmatch(_OID, snapshot) and len(snapshot) == len(base))),
                 "Cannot identify the assisted merge.")
    return phase


def _git(*args):
    code, value, error = git_ops.git_capture(["git", "--git-dir=.git", "--no-replace-objects", *args],
                                              timeout=30, require_settled=True)
    _require(not code and not error, error or f"Git could not verify {args[0]} (exit {code}).")
    return value


def _clean_base():
    return not _git("-c", "core.fsmonitor=false", "status", "--porcelain", "--untracked-files=all")


def _checkout(repo, tx, restored=None, *, observing=False, reason=None):
    """Read the branch now. At offline completion also check the saved pre-rollback lineage."""
    phase = restored["phase"] if restored is not None else tx["phase"]
    stage = _transaction(tx, phase)
    base, target, branch = tx["pre_update_sha"], tx["target_sha"], tx["pre_update_branch"]
    managed_path, _ = offline.managed_checkout(repo, branch)
    git = repo / ".git"
    for name in ("info/grafts", "CHERRY_PICK_HEAD", "REVERT_HEAD", "sequencer", "rebase-apply", "rebase-merge",
                 "BISECT_START", "MERGE_AUTOSTASH"):
        confirm_absent(git / name)
    for sha in dict.fromkeys((base, target, tx.get("merge_commit", target))):
        switch.read_target_files(repo, sha, ())  # exact local commits and Git's checkout binding
    head = offline.branch_head(repo, branch, _git)
    marker = git / "MERGE_HEAD"
    merge = read_git_marker(marker, 128).decode("ascii") if offline.present(marker) else None
    if restored is not None:
        _require(head == base and merge is None, "The rollback has not reached its base or a merge is open.")
        head, merge = restored["head"], restored["merge_head"]
    source = {"phase": phase, "head": head, "merge_head": merge, "managed_repo_dir": managed_path}
    commit = tx.get("merge_commit")
    if saved := tx.get("postcommit_resume"):
        # The Update owner decides Stop. A retained commit still owes its gates.
        tree = saved["post_fingerprint"]["binding"]["tree_sha"]
        _require(phase == "committing_assisted" and commit and "pre_restart_smoke" not in tx
                 and tx.get("resolver_submitted_id", tx["task_id"]) == tx["task_id"]
                 and (observing or reason == "assisted_resolution_orphaned")
                 and _text(saved["commit_message"]) and isinstance(saved["review_context"], dict)
                 and isinstance(saved["pre_fingerprint"], dict) and re.fullmatch(_OID, tree)
                 and tree == _git("rev-parse", "--verify", commit + "^{tree}"), "Unverified resolver rollback.")
    if head == base and "task_id" in tx:
        _require(stage in _ASSISTED and merge == target and not commit, "Cannot verify the unresolved Update merge.")
        return source
    _require(merge is None, "An Update merge is still open.")
    if head == base:
        # Only a completed dirty Replace can land at its own base. Otherwise a
        # clean base proves what is there now, never whether a reset ran.
        _require((phase == "pending_boot_smoke" if commit == base else tx["pre_restart_smoke"] == "pending")
                 and (observing or restored is not None or _clean_base()),
                 "The Update does not have a clean base.")
    elif head != commit:
        _require(stage == "committing_assisted" and not commit, "HEAD does not match the recorded Update.")
        switch.read_target_files(repo, head, ())  # Git committed before the resolver could record its gates.
        commit = head
    if commit == target:
        _require("task_id" not in tx, "The resolver did not produce a two-parent merge.")
        if tx.get("strategy") != "replace":
            _git("merge-base", "--is-ancestor", base, target)
    else:
        _require(_git("rev-list", "-1", "--parents", commit, "--").split() == [commit, base, target],
                 "The Update merge does not have both recorded parents in order.")
    return source


def _no_current_store(drive):
    path = drive / launch_roots.CURRENT_STORE_REL
    marks = offline.record(path.with_name("migrations.json"), optional=True)
    _require((marks or {}).get(switch.GENERATION_KEY) is None, "The facts store is still stamped as current.")
    _require(not offline.present(path), "The facts store is still present.")


def _writer(repo, base):
    """Read the initiating commit, even after checkout. A partial protocol is not an older one."""
    control, progress = "ouroboros/gateway/control.py", "ouroboros/gateway/update_progress.py"
    init, install = "supervisor/state_initialization.py", "ouroboros/install_identity.py"
    files = read_target_files(repo, base, (control, progress, init, install))
    writer, record = files[control], files[progress]
    _require(writer, "Cannot identify the Update writer at the previous commit.")
    if b"UPDATE_LAUNCH_BINDING" in writer:
        declarations = [line for line in writer.splitlines() if line.startswith(b"UPDATE_LAUNCH_BINDING")]
        _require(declarations == [b"UPDATE_LAUNCH_BINDING = 1"], "Unknown Update launch binding protocol.")
        return "bound"
    _require(b"launch_binding" not in writer and b"progress_linked" not in writer
             and b"write_update_tx(" in writer and b"pre_update_sha" in writer, "Unknown Update writer.")
    if b"update_progress.link(" in writer:
        _require(files[install] and record and b'STATE_KEY = "managed_update_attempt"' in record.splitlines()
                 and b"def link(" in record and b"tx_attempt_id" in record and b"state[STATE_KEY] =" in record,
                 "Cannot confirm the previous Update link writer.")
        return "linked"
    memory_only = (record and b"def begin()" in record and b"update_progress.begin()" in writer
                   and b"managed_update_attempt" not in record and b"tx_attempt_id" not in record
                   and b"def link(" not in record)
    _require(files[install] is None and (memory_only or record is None and b"update_progress" not in writer)
             and (files[init] is None or b"def prepare_adoption(" in files[init]),
             "Cannot establish a profile format before durable Update progress.")
    return "initialized" if files[init] else "legacy"


def _update_link(primary, tx, *, required):
    """An unconfirmed write can leave the previous display, begin alone, or a later save by _finish."""
    if "managed_update_attempt" not in primary:
        _require(not required, "The saved Update link is missing. Check the original profile after state recovery.")
        return None
    linked = primary["managed_update_attempt"]
    _require(isinstance(linked, dict) and re.fullmatch("[0-9a-f]{32}", linked.get("operation_id", ""))
             and _text(linked.get("generation")) and re.fullmatch(_OID, linked.get("base_sha", ""))
             and re.fullmatch(_OID, linked.get("target_sha", "")) and len(linked["base_sha"]) == len(linked["target_sha"])
             and linked.get("outcome") in ("", "failed", "not_applied", "applied", "rolled_back", "unknown")
             and ("tx_attempt_id" not in linked or re.fullmatch("[0-9a-f]{12}", linked["tx_attempt_id"])),
             "Invalid Update progress record.")
    started = _time(linked["started_at"])
    requested = _time(tx["requested_at"]) if "requested_at" in tx else None
    _require(requested is None or started <= requested, "Update progress started after its transaction.")
    if linked.get("tx_attempt_id") != tx["attempt_id"]:
        _require(not required and requested is not None, "Cannot confirm the saved Update link for this attempt.")
        if started < requested:
            return None
        _require("tx_attempt_id" not in linked, "Conflicting Update attempt at the same time.")
    _require(linked["base_sha"] == tx["pre_update_sha"] and linked["target_sha"] == tx["target_sha"],
             "The Update attempt records different commits.")
    if "tx_attempt_id" not in linked:
        return None
    if "keep_branch" in tx:
        _require(linked.get("keep_branch", "") == tx["keep_branch"], "Conflicting Replace recovery branch.")
    return linked


def _identity_state(root, *, optional_install=False):
    identity, primary, raw, witness = offline.identity_inputs(root, optional_install=optional_install)
    if identity is not None:
        origins = identity.get("copied_from", [])
        _require(isinstance(identity.get("root"), str) and install_identity._same_root(identity["root"], root)
                 and re.fullmatch("[0-9a-f]{32}", identity["id"])
                 and isinstance(origins, list) and all(map(_text, origins)), "Cannot verify the current profile.")
        _time(identity["created_at"])
    _version(primary, optional=True)
    return identity, primary, raw, witness


def _binding(paths, identity, primary, tx):
    _require(re.fullmatch("[0-9a-f]{12}", tx["attempt_id"]) and
             re.fullmatch("[0-9a-f]{32}", primary["initialization_id"]), "Invalid Update or profile ID.")
    return {**paths, "install_id": identity["id"], "initialization_id": primary["initialization_id"],
            "attempt_id": tx["attempt_id"]}


def launch_binding(root, repo_dir, tx: dict) -> dict:
    """For the initiating writer only, before begin, stopping work or arming any intent."""
    with _reading():
        root, repo, paths = offline.bound_paths(root, repo_dir)
        confirm_absent(repo / ".git" / git_ops_updates.UPDATE_TX_MARKER_NAME)
        _require(tx.keys() == {"attempt_id"}, "Expected only a new Update attempt ID.")
        identity, primary, raw, witness = _identity_state(root)
        _require(witness is not None, "The initiating profile is not initialized.")
        now = utils.utc_now_iso()
        _require(_time(identity["created_at"]) <= _time(now), "The installation record postdates this Update.")
        _legacy_source(primary, raw, witness, {}, now, False)
        return _binding(paths, identity, primary, tx)


def _local_work(root, tx, bound):
    """Check the original rescue addresses even when the progress display has gone away."""
    replace = tx.get("strategy") == "replace"
    if replace:
        _require("stash_rescue_path" not in tx, "Unexpected stash on a Replace record.")
        if not bound:
            return  # Older writers did not put these addresses in the transaction.
        branch = tx["keep_branch"]
        _require(isinstance(branch, str) and _count(tx["pre_update_dirty_count"]), "Invalid Replace record.")
        # No extra local commits means no branch. Uncommitted edits still need the rescue copy.
        if branch:
            _require(_git("show-ref", "--verify", "--hash", "refs/heads/" + branch) == tx["pre_update_sha"],
                     "Cannot verify the preserved Replace branch.")
        if not tx["pre_update_dirty_count"] and tx["rescue_path"] == "":
            return
        reason = "ui_update_replace"
    elif "rescue_path" in tx:
        # A clean merge also saves a rescue at the last check before staging.
        _require(bound and "keep_branch" not in tx and "stash_rescue_path" not in tx and not tx.get("stash_sha"),
                 "Unexpected merge rescue addresses.")
        reason = "ui_update_assisted_merge" if "task_id" in tx else "ui_update_apply_merge"
    else:
        _require("keep_branch" not in tx, "Unexpected Replace branch.")
        needs_rescue = bound and (tx.get("stash_sha") or tx["phase"] == "stashing_local_work")
        if not needs_rescue and "stash_rescue_path" not in tx:
            return
        reason = "managed_update_pre_stash:" + tx["attempt_id"]
    name = tx["rescue_path" if "rescue_path" in tx else "stash_rescue_path"]
    path = offline.profile_path(root, name)
    _require((root / "archive" / "rescue") in path.parents,
             "The Update rescue does not belong to this profile.")
    offline.directory(path)
    meta = offline.record(path / "rescue_meta.json")
    _require(meta.get("path") == name and meta.get("target_branch") == tx["pre_update_branch"]
             and meta.get("reason") == reason, "Wrong Update rescue metadata.")


def require_origin(root, repo_dir, tx: dict) -> None:
    """Check the same profile on admission and cleanup. A switch still needs its saved observation."""
    with _reading():
        root, repo, paths = offline.bound_paths(root, repo_dir)
        _require(_digest(_marker(repo)) == _digest(tx), "The saved Update record changed.")
        profile, previous = _profile(root, paths, tx)
        if previous:
            # Cleanup can change phase and retire the intent. Its profile, pins,
            # original resolver and recovery addresses must still match.
            check = dict(previous)
            digest = check.pop("binding_sha256")
            _require(digest == _observation_digest(tx, check) and _digest(check) == _digest({**check, **profile}),
                     "The saved Update origin no longer matches.")


def _original_owner(primary, tx, previous):
    """An early Update has no link. Preserve known bindings through legacy adoption, not blank slots."""
    from supervisor.state import control_value

    keys = ("owner_id", "owner_chat_id", "owner_external_id", "owner_external_chat_id")
    values = {}
    for key in keys:
        known, value = control_value(primary, key)
        if known and value not in (None, "", 0):
            values[key] = value
    chat = tx.get("owner_chat_id")
    if chat and "owner_chat_id" in values:
        _require(type(chat) is int and str(chat) == str(values["owner_chat_id"]), "Conflicting Update owner chat.")
    # No raw owner identifiers in the checkout. Missing or unconfirmed values cannot replace observed ones.
    return {k: _digest(values[k]) for k in (previous["owner_bindings"] if previous else values)}


def _profile(root, paths, tx, source=None, *, observing=False):
    previous = tx.get("rollback_observation", {})
    _require(isinstance(previous, dict) and (previous or "rollback_observation" not in tx),
             "The original boot observation is invalid.")
    base, target = tx["pre_update_sha"], tx["target_sha"]
    _require(re.fullmatch(_OID, base) and re.fullmatch(_OID, target) and len(base) == len(target)
             and tx.get("base_sha", base) == base and _text(tx["pre_update_branch"]), "Invalid Update pins.")
    writer = _writer(Path(paths["repo"]), base)
    bound, early = writer == "bound", writer in ("legacy", "initialized")
    if early:
        # Admission, cleanup and both sides of a handoff need independent
        # evidence, even when an older observation omitted diagnostic_only.
        _require(observing, "This Update writer did not record the initiating profile.")
        _require(not previous or previous.get("diagnostic_only") is True, "Invalid diagnostic observation.")
    elif previous:
        _require("diagnostic_only" not in previous and previous["install_id"] is not None
                 and previous["legacy_source_sha256"] is None, "Invalid observation for a linked or bound Update.")
    identity, primary, raw, witness = _identity_state(root, optional_install=early)
    if bound:
        if source is not None:  # require_origin also runs during schema-2 stash cleanup.
            _version(tx)
        binding = _binding(paths, identity, primary, tx)
        _require(isinstance(tx.get("launch_binding"), dict) and tx["launch_binding"].keys() == binding.keys(),
                 "Missing or incomplete Update launch binding.")
        _require(tx["launch_binding"] == binding, "This Update did not start on this checkout and profile.")
        _require(type(tx.get("progress_linked")) is bool, "Missing or invalid Update link confirmation.")
        _time(tx["requested_at"])
    else:
        _require(not ({"launch_binding", "progress_linked", "keep_branch", "rescue_path"} & tx.keys()),
                 "The Update fields do not match the previous writer.")
    _local_work(root, tx, bound)
    if early:
        _require("managed_update_attempt" not in primary, "Unexpected saved progress for this Update writer.")
        linked = None
    else:
        _require(witness is not None and re.fullmatch("[0-9a-f]{12}", tx["attempt_id"]),
                 "Cannot identify this Update's initiating profile.")
        linked = _update_link(primary, tx, required=not bound or tx["progress_linked"])
        # A completed attempt can still identify its profile for marker cleanup.
        cleanup = (tx["phase"] in ("marker_cleanup_retry", "stashing_local_work") or "stash_restore" in tx
                   or tx.get("stash_restored") is True or tx.get("gate_blocked_reason") in _CLEANUP)
        if linked and (source is not None or not cleanup):
            _require(linked["outcome"] in ("", "failed") and (previous or linked.get("concluded_by") != "boot"),
                     "The profile records a settled Update.")

    sha = primary.get("current_sha")
    if early or sha is not None or primary.get("current_branch") is not None:
        # Smart Apply changes Git without advancing the last boot's checkout projection.
        head = source["head"] if source else tx.get("merge_commit", base)
        _require(_text(sha) and len(sha) == len(base) and re.fullmatch(_OID, sha)
                 and (not early or sha == base or sha == head and (previous or tx.get("strategy") == "replace"))
                 and primary.get("current_branch") == tx["pre_update_branch"],
                 "The primary state does not identify this checkout.")

    started = linked["started_at"] if linked else tx.get("requested_at")
    if identity and identity.get("copied_from") and not bound:
        # A move before this linked request is history. A move during it cannot transfer its authority.
        _require(linked and _time(identity["created_at"]) < _time(started),
                 "A copied profile needs its own launch binding or a later Update link.")
    legacy = _legacy_source(primary, raw, witness, previous, started, observing)
    late_install = bool(previous) and previous["install_id"] is None
    if identity and late_install:
        _require(_time(identity["created_at"]) >= _time(previous["observed_at"]),
                 "The installation record predates its confirmed absence.")
    elif identity and not early:
        _require(_time(identity["created_at"]) <= _time(started), "The Update predates this installation.")
    profile = {**paths, "branch": tx["pre_update_branch"], "pre_update_sha": base, "target_sha": target,
               "install_id": None if late_install or not identity else identity["id"],
               "initialization_id": None if legacy else primary.get("initialization_id"),
               "initialization_sha256": None if legacy else _digest(witness),
               "legacy_source_sha256": legacy, "operation_id": linked["operation_id"] if linked else None,
               "operation_started_at": linked["started_at"] if linked else None,
               "operation_generation": linked["generation"] if linked else None}
    if early:
        profile["owner_bindings"] = _original_owner(primary, tx, previous)
        _require((writer == "legacy") == bool(legacy), "The profile initialization does not match the previous writer.")
        _require(_text(primary.get("session_id")) and _text(primary.get("created_at")),
                 "Cannot identify the original profile state.")
        if legacy:
            # Only completion permits Restart to rotate the session.
            complete = witness and witness["phase"] == "complete"
            profile["legacy_identity_sha256"] = (previous["legacy_identity_sha256"] if complete
                                                 else _digest(primary["session_id"]))
        profile["state_created_at"] = primary["created_at"]
        if not previous or previous["origin"] == _EXISTING:
            _existing_stores(root, previous, sha, tx, profile)
        profile["origin"] = _EXISTING if "store_identity_sha256" in profile else "boot_before_import"
        profile["diagnostic_only"] = True
        _return_readers(root, Path(paths["repo"]), base, profile, inline=False)
    else:
        profile["origin"] = "boot_bound_update" if bound else "boot_linked_update"
        if bound and previous and not tx["progress_linked"] and (not linked or previous["operation_id"] is None):
            # Neither losing an unconfirmed write nor _finish catching up rewrites what boot saw.
            for key in ("operation_id", "operation_started_at", "operation_generation"):
                profile[key] = previous[key]
    return profile, previous


def _store_stamp(identity):
    """Only persisted proofs cross interpreters. Windows CPython before 3.12
    reported the low 32 bits of the volume serial. Keep local checks exact."""
    return (identity[0] & 0xFFFFFFFF, *identity[1:]) if os.name == "nt" else identity


def _existing_stores(root, previous, current, tx, profile):
    """No databases, or the original facts and usage pair. Never open SQLite under another owner's locks."""
    base = tx["pre_update_sha"]
    facts = root / launch_roots.CURRENT_STORE_REL
    paths = (facts, root / switch.usage_store.STORE_REL, root / launch_roots.DIALOGUE_STORE_REL)
    marks = offline.record(facts.with_name("migrations.json"), optional=True) or {}
    files = offline.store_identities(paths)
    if not files and not previous:
        _require(switch.GENERATION_KEY not in marks and "observed_state_sha" not in marks,
                 "The profile has already recorded an import.")
        return
    _version(tx)
    generation = marks.get(switch.GENERATION_KEY)
    _require(profile["initialization_id"] and "attempt_id" in tx and files.keys() >= set(paths[:2])
             and type(generation) is int and generation == switch.store.GENERATION,
             "Cannot verify existing Update stores or their generation.")
    _require((previous or paths[-1] not in files and marks.get("observed_state_sha", base) == base)
             and (current == base or paths[-1] in files), "Cannot date the two original stores.")
    profile["dialogue_absent_at_boot"] = True
    profile["store_identity_sha256"] = _digest([generation, [_store_stamp(files[path]) for path in paths[:2]]])


def _return_readers(root, repo, target, observation, *, inline):
    readers = switch.target_readers(root, repo, target, restore=True)
    needs = readers.needs
    _require(readers.sha == target and readers.reset_refusal is None and type(readers.bindings_out) is bool
             and type(readers.legacy_reader) is bool and needs.keys() == _NEEDS
             and all(type(value) is bool for value in needs.values()), "Unknown target readers or pending Reset.")
    wake = switch.lacks_wake_chain_reader(repo, target)
    _require(type(wake) is bool, "Cannot verify the wake transition reader.")
    kind = switch.container_target_kind(switch.target_file_bytes(repo, target, "ouroboros/task_source_store.py"))
    if observation.get("dialogue_absent_at_boot"):
        _require(not needs["facts"] and not needs["money"] and needs["dialogue"] and needs["threads"],
                 "The previous version does not match the observed facts and usage stores.")
    elif observation.get("origin") == "boot_before_import":
        _require(needs["facts"] and needs["money"] and needs["dialogue"] and needs["threads"],
                 "The previous version does not match the observed storeless profile.")
    if inline:
        _require(not any(needs.values()) and not readers.bindings_out and not readers.legacy_reader
                 and not wake and kind == switch.task_source_export.CURRENT, "This target needs an export receipt.")
    return readers, wake, kind


def _legacy_source(primary, raw, witness, previous, started, observing):
    """Follow prepare_adoption across its two writes without adopting anything here."""
    generation = primary.get("initialization_id")
    if witness is None:
        _require("initialization_id" not in primary, "Cannot identify the original legacy state.")
        return hashlib.sha256(raw).hexdigest()
    _version(witness, "schema_version")
    origin = witness.get("origin")
    allowed = {"schema_version", "origin", "phase", "initialization_id", "created_at", "completed_at",
               launch_roots.BASIS_KEY}
    if origin == "legacy_adopted":
        allowed.add("legacy_source_sha256")
        _require(re.fullmatch("[0-9a-f]{64}", witness["legacy_source_sha256"]), "Invalid profile adoption digest.")
    elif origin == "owner_reset":
        allowed.add("reset_receipt")
        if "reset_receipt" in witness:
            _require(launch_roots.reset_receipt(witness), "Unconfirmed profile initialization after Reset.")
    _require(origin in ("first_boot", "isolated_benchmark", "owner_reset", "legacy_adopted")
             and witness.keys() <= allowed and re.fullmatch("[0-9a-f]{32}", witness["initialization_id"])
             and witness.get(launch_roots.BASIS_KEY, launch_roots.HOME_BASIS) in launch_roots.BASES,
             "Unknown profile initialization record.")
    legacy = previous.get("legacy_source_sha256")
    if legacy:
        created = _time(witness["created_at"])
        _require(origin == "legacy_adopted" and witness["legacy_source_sha256"] == legacy
                 and witness.get(launch_roots.BASIS_KEY, launch_roots.HOME_BASIS) == launch_roots.HOME_BASIS
                 and _time(previous["observed_at"]) <= created,
                 "The adopted state does not descend from the observed bytes.")
        if witness.get("phase") == "pending":
            _require(observing and "completed_at" not in witness,
                     "Wait for the original profile adoption to complete before rollback.")
            if "initialization_id" not in primary:
                _require(hashlib.sha256(raw).hexdigest() == legacy, "The pending adoption's source changed.")
            else:
                _require(generation == witness["initialization_id"], "The pending profile identity changed.")
            return legacy
    _require(witness.get("phase") == "complete" and witness["initialization_id"] == generation,
             "Check the completed profile initialization.")
    completed = _time(witness["completed_at"])
    _require(_time(witness["created_at"]) <= completed, "Invalid profile initialization time.")
    _require(legacy or started and completed <= _time(started),
             "No early observation proves that profile adoption finished before this Update. "
             "Use a compatible version to verify the export.")
    return legacy


def _observation_digest(tx, row):
    stable = {k: tx[k] for k in _START_FIELDS if k in tx}
    if "task_id" in tx:
        stable["resolver_root"] = tx.get("original_root_task_id", tx["task_id"])
    else:
        stable["planned_commit"] = tx["merge_commit"]
    return _digest([stable, row])


def _observation(root, tx, source, profile, previous, *, observing=False, published=False):
    observed_at = previous["observed_at"] if previous else utils.utc_now_iso()
    when = _time(observed_at)
    if profile["operation_started_at"] is not None:
        _require(_time(profile["operation_started_at"]) <= when, "The Update link postdates this observation.")
    if "requested_at" in tx:
        _require(_time(tx["requested_at"]) <= when, "The observation predates this Update.")

    first = previous["checkout"] if previous else source
    _require(first.keys() == {"phase", "head", "merge_head", "managed_repo_dir"}
             and first["managed_repo_dir"] == source["managed_repo_dir"]
             and first["head"] in (tx["pre_update_sha"], source["head"]),
             "The previously observed checkout was replaced.")
    row = {"_schema_version": 1, **profile, "observed_at": observed_at, "checkout": first,
           "landed_sha": first["head"] if first["head"] != tx["pre_update_sha"] else None}
    if first["phase"] == "gate_blocked":
        # A blocked resolver cannot be re-enqueued. Only the stash disclosure may replace the detail.
        _require(source["phase"] == "gate_blocked"
                 and ("gate_blocked_at" not in tx or _time(tx["gate_blocked_at"]) <= when),
                 "The original Update gate changed.")
        row["gate_sha256"] = _digest([tx["gate_blocked_from_phase"], tx["gate_blocked_reason"],
                                       tx.get("gate_blocked_at"), tx.get("task_id")])
    if published and "replace_intent_sha256" in previous:
        _retain_replace(tx, source, previous, row)
    elif observing or "replace_intent_sha256" in previous:
        _switch_origin(root, tx, source, previous, row, observing=observing)
    row["binding_sha256"] = _observation_digest(tx, row)
    _require(not previous or _digest(previous) == _digest(row), "The original rollback observation no longer matches.")
    return row


def _marker(repo):
    return offline.record(repo / ".git" / git_ops_updates.UPDATE_TX_MARKER_NAME)


def _check_switch_records(root, tx):
    # Both the Git command and the store owner's intent must be disarmed before handoff.
    confirm_absent(git_ops.current_repo_dir() / ".git" / git_ops.UPDATE_INTENT_MARKER_NAME)
    confirm_absent(root / switch.INTENT_REL)
    attempt = rollback_switch_attempt(tx)
    _require(switch.refused_switch(root, _DOOR, attempt, tx["pre_update_sha"]) is None,
             "This rollback switch was refused.")
    if tx.get("strategy") == "replace":
        _require(switch.refused_switch(root, "update_replace", tx["attempt_id"], tx["target_sha"]) is None,
                 "The original Replace switch was refused.")
    return attempt


def _check_replace_intent(intent, tx, row):
    _require(intent.keys() == _INTENT_FIELDS and intent["door"] == "update_replace"
             and intent["attempt_id"] == tx["attempt_id"] and intent["target_sha"] == tx["target_sha"]
             and intent["target_ref"] == tx["target_ref"] and isinstance(intent["target_ref"], str)
             and intent["reason"] == "ui_update_apply", "Unverified Replace intent.")
    requested = _time(intent["requested_at"])
    started = row["operation_started_at"] or tx.get("requested_at")
    _require((not started or _time(started) <= requested) and requested <= _time(row["observed_at"]),
             "The Replace intent does not belong to this Update.")


def _replace_receipt(receipt, intent, attempt, tx, row, *, refused):
    # The switch writer reuses a receipt by target and time. Never let those two
    # fields introduce another attempt, even if this attempt has no receipt yet.
    if receipt is None:
        return
    saved = receipt["intent"]
    if saved.get("attempt_id") != intent["attempt_id"] and (
            saved.get("target_sha") != intent["target_sha"] or saved.get("requested_at") != intent["requested_at"]):
        _earlier(receipt, attempt, tx, row)
        return
    _require(_digest(saved) == _digest(intent) and receipt.keys() - {"abandonment"} == {
        "intent", "steps", "attempts", "export"} and _count(receipt["attempts"])
        and isinstance(receipt["steps"], dict) and isinstance(receipt["export"], dict),
        "Conflicting Replace switch receipt.")
    if refused or "abandonment" in receipt:
        _earlier(receipt, attempt, tx, row)
    else:
        _require(not receipt["steps"] and not receipt["export"] and receipt["attempts"] in (1, 2),
                 "Check the unfinished Replace export before resuming.")


def _consumed_replace(receipt, tx, source, row):
    """A vanished intent alone cannot turn the original observation into a completed Replace."""
    intent, export, result = receipt["intent"], receipt["export"], receipt["switched"]
    _check_replace_intent(intent, tx, row)
    switched, observed = _time(result["at"]), _time(row["observed_at"])
    needs, steps = export["needs"], receipt["steps"]
    _require(receipt.keys() == {"intent", "attempts", "steps", "export", "retired", "switched"}
             and _count(receipt["attempts"]) and receipt["attempts"] in (1, 2)
             and result.keys() == {"ok", "head", "at", "message"} and isinstance(result["message"], str)
             and source["head"] == tx["target_sha"] and export.keys() == {"status", "completed_at", "needs"}
             and needs.keys() == _NEEDS and all(type(flag) is bool for flag in needs.values())
             and _time(intent["requested_at"]) <= _time(export["completed_at"]) <= switched
             and (observed <= switched if row["landed_sha"] is None else switched <= observed),
             "The observed Replace has no matching checkout confirmation.")
    # Those files may have changed since Replace. Only its recorded completion
    # belongs here. The return trip needs its own live publication below.
    required = {key for key, value in needs.items() if value} | {"source_containers"}
    if needs["facts"]:
        required.add("bindings")
    retired = receipt["retired"]
    _require(required <= steps.keys() <= required | {"bindings", "wake_transitions", "dispatch_notices"}
             and (needs["dialogue"] or "dispatch_notices" not in steps)
             and (steps["facts"]["roots"].keys() == retired.keys() if needs["facts"] else not retired),
             "Incomplete Replace receipt.")
    _reports(Path(row["profile"]), receipt, needs, historical=True)
    row["replace_intent_sha256"] = _digest(intent)
    if row["landed_sha"] is not None:
        row["replace_receipt_sha256"] = _digest(receipt)


def _retain_replace(tx, source, previous, row):
    """Only a confirmation already witnessed on the landed target can outlive the shared receipt."""
    _require(tx.get("strategy") == "replace" and "replace_refused" not in previous
             and source["head"] == row["landed_sha"] == tx["target_sha"],
             "Replace completion was not observed before the rollback.")
    for key in ("replace_intent_sha256", "replace_receipt_sha256"):
        _require(re.fullmatch("[0-9a-f]{64}", previous[key]), "Missing original Replace confirmation.")
        row[key] = previous[key]  # both still have to match the original observation binding


def _rollback_intent(intent, attempt, tx, observation):
    _require(intent.keys() == _INTENT_FIELDS and intent["door"] == _DOOR and intent["attempt_id"] == attempt
             and intent["target_sha"] == tx["pre_update_sha"] and intent["target_ref"] == tx["pre_update_branch"]
             and _text(intent["reason"]) and intent["reason"] == tx.get("rollback_reason", intent["reason"])
             and _time(observation["observed_at"]) <= _time(intent["requested_at"]),
             "Unverified deferred rollback intent.")


def _rollback_in_progress(root, attempt, tx, row, pending, receipt):
    """Reopening a recorded intent or a completed refusal proves no export or checkout."""
    intent = receipt["intent"]
    _rollback_intent(intent, attempt, tx, row)
    _require(receipt.keys() - {"abandonment"} == {"intent", "steps", "attempts", "export"}
             and _count(receipt["attempts"]) and isinstance(receipt["steps"], dict)
             and isinstance(receipt["export"], dict), "Conflicting rollback receipt.")
    if "abandonment" not in receipt:
        # The owner checkpoints its work before consuming the intent. It
        # alone can resume those steps. No such checkpoint passes _publication.
        steps, export = receipt["steps"], receipt["export"]
        _require(intent == pending and receipt["attempts"] in (1, 2), "Conflicting rollback intent.")
        readers, wake, kind = _return_readers(root, Path(row["repo"]), tx["pre_update_sha"], row, inline=False)
        expected = _expected_steps(readers, wake)
        _require(steps.keys() <= expected and all(isinstance(step, dict) for step in steps.values()),
                 "Unexpected pending rollback steps.")
        if export.get("status") == "completed":
            _require(steps.keys() == expected and export.keys() == {"status", "needs", "completed_at"}
                     and offline.encoded(export["needs"]) == offline.encoded(readers.needs)
                     and _time(intent["requested_at"]) <= _time(export["completed_at"]),
                     "Incomplete pending rollback report.")
            _reports(root, receipt, readers.needs, kind)
        elif export:
            _require(export.keys() == {"status", "error", "at"} and export["status"] == "failed"
                     and _text(export["error"]) and _time(intent["requested_at"]) <= _time(export["at"]),
                     "Unknown rollback export state.")
        return
    abandoned = receipt["abandonment"]
    refused = switch.refused_switch(root, _DOOR, attempt, tx["pre_update_sha"])
    _require(receipt["attempts"] in (1, 2, 3) and abandoned["status"] == "completed"
             and _time(intent["requested_at"]) <= _time(abandoned["at"])
             and (refused is None or refused == intent)
             and (pending is None or _time(abandoned["at"]) < _time(pending["requested_at"])),
             "Unconfirmed rollback refusal.")


def _switch_origin(root, tx, source, previous, row, *, observing):
    """Leave an unconsumed Replace to its switch owner and an early refusal to its finalizer."""
    attempt = rollback_switch_attempt(tx)
    if not previous:
        _require(switch.refused_switch(root, _DOOR, attempt, tx["pre_update_sha"]) is None,
                 "This rollback switch was refused.")
    pending = offline.record(root / switch.INTENT_REL, optional=True)
    prior = "replace_intent_sha256" in previous
    rollback = pending is not None and pending.get("door") == _DOOR
    if rollback:
        _require(previous and observing and switch.refused_switch(root, _DOOR, attempt, tx["pre_update_sha"]) is None,
                 "Unverified deferred rollback intent.")
        _rollback_intent(pending, attempt, tx, previous)
        if not prior:
            return
        _require("replace_receipt_sha256" in previous, "No saved confirmation of this Replace.")

    refused = None
    if tx.get("strategy") == "replace":
        refused = switch.refused_switch(root, "update_replace", tx["attempt_id"], tx["target_sha"])
        if refused is not None:
            path = switch._refused_intent_path(root, tx["attempt_id"])
            _require(_digest(offline.record(path)) == _digest(refused), "The Replace refusal changed.")
    if (pending is None or rollback) and refused is None:
        if prior or not previous:
            receipt = offline.record(root / switch.RECEIPT_REL, optional=not prior)
            if prior and observing and receipt["intent"].get("door") == _DOOR:
                _rollback_in_progress(root, attempt, tx, row, pending, receipt)
                _retain_replace(tx, source, previous, row)
                return
            _earlier(receipt, attempt, tx, row)
            if prior or (receipt and tx.get("strategy") == "replace"
                         and receipt["intent"].get("attempt_id") == tx["attempt_id"]):
                _consumed_replace(receipt, tx, source, row)
        return

    _require(observing and tx.get("strategy") == "replace" and (pending is None or refused is None)
             and tx["phase"] in ("applying_replace", "pending_boot_smoke") and tx["pre_restart_smoke"] == "pending"
             and source["head"] == tx["pre_update_sha"], "Cannot observe a conflicting or already landed Replace.")
    intent = pending if pending is not None else refused
    _check_replace_intent(intent, tx, row)
    _replace_receipt(offline.record(root / switch.RECEIPT_REL, optional=True), intent, attempt, tx, row,
                     refused=refused is not None)
    row["replace_intent_sha256"] = _digest(intent)
    if refused is not None and (not previous or "replace_refused" in previous):
        row["replace_refused"] = True


def observe(root, repo_dir, tx: dict) -> dict:
    """Observe once or recheck without redating. A diagnostic_only result cannot authorize any write."""
    with _reading():
        root, repo, paths = offline.bound_paths(root, repo_dir)
        _require(_digest(_marker(repo)) == _digest(tx), "The saved Update record changed.")
        source = _checkout(repo, tx, observing=True)
        if "rollback_observation" not in tx:
            _require(not tx.get("boot_attempts"),
                     "An earlier boot did not record the original observation.")
        profile, previous = _profile(root, paths, tx, source, observing=True)
        row = _observation(root, tx, source, profile, previous, observing=True)
        if source["head"] == tx["pre_update_sha"] and "task_id" not in tx and not _clean_base():
            # A refusal can follow the first observation. Only the matching unconsumed
            # intent lets the finalizer abandon Replace with dirty edits still in place.
            _require(tx.get("strategy") == "replace" and row.get("replace_intent_sha256") == _digest(
                switch.refused_switch(root, "update_replace", tx["attempt_id"], tx["target_sha"])),
                "The unlanded Update has local changes.")
        return row


def _stash(tx):
    sha = tx.get("stash_sha")
    if not sha:
        return None
    ref = "refs/heads/rescue-local-" + sha[:12]
    _require(_git("show-ref", "--verify", "--hash", ref) == sha
             and _git("rev-parse", "--verify", "--end-of-options", sha + "^1") == tx["pre_update_sha"],
             f"Cannot verify the Update stash at {ref}.")
    return ref


def _drive(root, name, *, historical=False):
    drive = offline.profile_path(root, name)
    _require(drive.resolve(strict=not historical) == drive and install_identity.layout_root(drive) == root,
             "Foreign drive in the switch receipt.")
    if not historical:  # Replace can outlive a child drive.
        offline.directory(drive / "state")
    return drive


def _drives(root, report, *, historical=False):
    """Open physical paths but keep the writer's keys for counts, prefixes and digests."""
    names = {_drive(root, name, historical=historical): name for name in report}
    _require(len(names) == len(report), "Duplicate drive in the switch receipt.")
    return names


def _retired(path, name):
    _require(isinstance(name, str) and re.fullmatch(re.escape(path.name) + r"\.exported-[0-9]{8}T[0-9]{6}Z", name),
             "Invalid retired store address.")
    info = offline._regular(path.with_name(name))  # metadata only, never open a database
    _require(info.st_size > 0, "The retired store is empty.")
    return _store_stamp(utils.file_identity(info))


def _facts(root, step, retired):
    roots = step["roots"]
    _require(step["status"] == "completed" and isinstance(roots, dict) and roots.keys() == retired.keys(),
             "The exported and retired stores differ.")
    stamps = {}
    _no_current_store(root)
    for drive, name in _drives(root, roots).items():
        counts = roots[name]
        if drive != root:
            _no_current_store(drive)
        _require(isinstance(counts, dict) and counts.keys() == {"results", "written", "removed", "bytes", "sets"}
                 and all(_count(n) for n in counts.values()) and counts["written"] <= counts["results"],
                 "Incomplete facts export.")
        stamps[name] = _retired(drive / launch_roots.CURRENT_STORE_REL, retired[name])
    return stamps


def _usage_watermark(root, journal, marker):
    from ouroboros import usage_journal
    from ouroboros._usage_money import LiteralFloat

    path = root / usage_journal.IMPORT_REL
    if journal is None and not offline.present(path):
        return None
    raw, _ = offline.read_file(path)
    value = offline.object_from(raw, parse_float=LiteralFloat)
    _require(value.get("completed") is True, "Incomplete legacy usage import.")
    if usage_journal.EXPORTED_WORK_CAPS in value:
        stamp = value[usage_journal.EXPORTED_WORK_CAPS]
        size, digest, caps, _ = usage_journal.work_caps_stamp(stamp)
        _require(journal is not None and (size, digest) == (journal["size"], journal["sha256"])
                 and stamp.keys() <= {"size", "sha256", "rows", "caps", "unverified_caps"}
                 and _count(stamp["rows"]) and stamp["rows"] == marker[1],
                 "The exported work caps belong to a different journal.")
        # The import reader cannot prove a zero-byte prefix after the first append.
        _require(size or not caps or not offline._regular(root / switch.LEDGER_REL).st_size,
                 "The empty export no longer proves the work caps.")
    # The switch receipt omits the amendments. Bind the complete original
    # watermark, including decisions still carried as unverified.
    return hashlib.sha256(raw).hexdigest()


def _usage_prefix(stream, journal):
    """Leave this descriptor at the first possible append, or report a mismatch."""
    left, digest = journal["size"], hashlib.sha256()
    boundary = not left
    while left:
        part = stream.read(min(left, 1024 * 1024))
        if not part:
            return False
        digest.update(part)
        left -= len(part)
        boundary = part.endswith(b"\n")
    return boundary and digest.hexdigest() == journal["sha256"]


def _usage_generation(stream, source, journal, marker, current):
    """Validate one compacted journal or predecessor without a quarantine read."""
    from ouroboros import usage_journal
    from ouroboros._usage_money import LiteralFloat

    # A reservation can compact the export before making its first append.
    # In that case, verify the archive without decoding every exported attempt.
    if source and (source["source_size_bytes"], source["source_sha256"], source["source_row_count"]) == (
            journal["size"], journal["sha256"], marker[1]):
        _require(_usage_prefix(stream, journal) and not stream.read(1), "The archived export changed.")
        return None, current == marker

    digest = hashlib.sha256()
    header = None
    size = count = carried = 0
    found = not marker[1] and not journal["size"] and digest.hexdigest() == journal["sha256"]

    def records():
        nonlocal header, size, count, carried, found
        while line := stream.readline(source["source_size_bytes"] - size + 1 if source else -1):
            size += len(line)
            count += 1
            _require(line.endswith(b"\n") and (not source or size <= source["source_size_bytes"]),
                     "Incomplete or oversized usage generation.")
            row = offline.object_from(line, parse_float=LiteralFloat)
            _version(row, optional=True)
            _require(_count(row["seq"]) and _text(row["attempt_id"]), "Invalid usage record.")
            if count == 1 and row.get("kind") == "usage_baseline":
                header = row
            if not source and count == 1:
                _require(header and _count(header.get("compaction_epoch")) and header["compaction_epoch"] > marker[0],
                         "The exported usage journal changed.")
            digest.update(line)
            if count == marker[1]:
                found = size == journal["size"] and digest.hexdigest() == journal["sha256"]
            if row.get("kind") not in ("usage_baseline", "usage_baseline_group"):
                _require("compaction_epoch" not in row, "Unexpected usage epoch.")
                if row.get("pre_compaction_seq") is not None:
                    _require(header and header["compaction_epoch"] > marker[0], "Unexpected carried usage record.")
                    carried += 1
            yield row

    usage_journal._validate_records(records())
    epoch = header["compaction_epoch"] if header else 0
    if source:
        _require(size == source["source_size_bytes"] and count == source["source_row_count"]
                 and digest.hexdigest() == source["source_sha256"] and epoch < source["compaction_epoch"],
                 "Invalid usage archive or compaction order.")
        if epoch == marker[0]:
            _require(found, "The archived journal does not contain the export.")
            return None, current[0] == epoch and marker[1] <= current[1] <= count
    _require(header and epoch > marker[0] and carried == header["retained_row_count"],
             "Missing usage generation or retained records.")
    return header, current[0] == epoch and 1 + header["group_count"] + carried <= current[1] <= count


def _compacted_usage(root, stream, journal, marker, current):
    """The state projection may still name a predecessor. Follow only linked segments."""
    from contextlib import nullcontext
    import lzma

    header, seen = _usage_generation(stream, None, journal, marker, current)
    while header:
        # _validate_records already confined archive_rel. Also require physical
        # parents and the same single regular file throughout each read.
        path = root / header["archive_rel"]
        _require(re.fullmatch(r"segment_[\w.-]+(?:\+0000[\w.-]*)?\.jsonl", path.name), "Invalid usage archive name.")
        offline.directory(path.parent.parent)
        offline.directory(path.parent)
        packed = not offline.present(path)
        if packed:
            path = path.with_name(path.name + ".xz")
        with offline._read_stream(path) as (raw, _):
            try:
                with lzma.LZMAFile(raw, format=lzma.FORMAT_XZ) if packed else nullcontext(raw) as data:
                    header, match = _usage_generation(data, header, journal, marker, current)
            except (EOFError, lzma.LZMAError) as exc:
                raise ValueError("Damaged usage archive.") from exc
        seen |= match
    return seen


def _money(root, step, *, had_marker, verifying):
    path = root / switch.usage_store.STORE_REL
    confirm_absent(path)
    ledger = root / switch.LEDGER_REL
    absent = step["status"] == "nothing_to_export"
    if absent:
        _require(set(step) == {"status", "completed_at"}, "Contradictory usage journal export.")
        journal, marker = {"size": 0, "sha256": hashlib.sha256().hexdigest()}, [0, 0]  # No prior epoch or sequence.
    else:
        journal, marker = step["journal"], step["marker"]
        prior = step["pre_export_as"]
        _require(step["status"] == "completed" and isinstance(marker, list) and len(marker) == 2
                 and all(_count(n) for n in marker) and (prior is None or
                 re.fullmatch(re.escape(ledger.name) + r"\.pre-export-[0-9]{8}T[0-9]{6}Z", prior))
                 and str(offline.profile_path(root, journal["path"])) == str(ledger) and _count(journal["size"])
                 and (marker[1] > 0 if journal["size"] else marker == [0, 0]), "Incomplete usage journal export.")

    _require(type(had_marker) is bool or had_marker is None and (not verifying or absent),
             "Invalid usage marker evidence.")
    last = marker[1]

    def appended(stream, offset):
        # Looking at the last row alone misses duplicate settlements. Keep only
        # attempts touched by the suffix; never use the mutating quarantine reader.
        from ouroboros._usage_money import LiteralFloat
        from ouroboros.usage_ledger import late_receipt_eligible, validate_row_fields, validate_transition

        nonlocal last
        previous = {}
        for line in stream:
            _require(line.endswith(b"\n"), "Incomplete appended usage record.")
            attempt = offline.object_from(line)["attempt_id"]
            _require(_text(attempt), "Missing usage attempt.")
            previous[attempt] = None
        stream.seek(0)
        for line in stream:
            # Corrections compare durable monetary literals, including in the exported prefix.
            row = offline.object_from(line, parse_float=LiteralFloat)
            attempt = row["attempt_id"]
            if stream.tell() > offset:
                last += 1
                _version(row, optional=True)
                _require(_count(row["seq"]) and row["seq"] == last and row.get("pre_compaction_seq") is None
                         and "compaction_epoch" not in row and row.get("kind") not in ("usage_baseline", "usage_baseline_group"),
                         "The appended usage records do not follow the export.")
                earlier = previous[attempt]
                validate_row_fields(row, last)
                validate_transition(row, earlier and earlier["state"], late_receipt_eligible(earlier), last,
                                    previous_row=earlier)
            if attempt in previous:
                previous[attempt] = row

    state = offline.record(root / launch_roots.STATE_COPIES[0])
    key = "usage_ledger_high_water_seq"
    current = state.get(key, marker)
    _require((not had_marker or key in state) and isinstance(current, list) and len(current) == 2
             and all(_count(n) for n in current), "Invalid usage projection marker.")
    watermark = _usage_watermark(root, None if absent else journal, marker)
    marker_matches = None
    if absent and not (verifying and offline.present(ledger)):
        confirm_absent(ledger)
    else:
        with offline._read_stream(ledger) as (stream, identity):
            _require(not absent or identity[2] > 0, "Empty file in place of the first usage record.")
            _require(verifying or identity[2] == journal["size"], "The exported usage journal changed.")
            compacted = not _usage_prefix(stream, journal)
            if not journal["size"]:
                _require(not compacted, "The empty export digest changed.")
            if not journal["size"] and identity[2]:
                first = stream.readline()
                _require(first.endswith(b"\n"), "Incomplete appended usage record.")
                compacted = offline.object_from(first).get("kind") == "usage_baseline"
                stream.seek(0)
            if compacted:
                _require(verifying, "The exported usage journal changed.")
                stream.seek(0)
                marker_matches = _compacted_usage(root, stream, journal, marker, current)
            elif identity[2] > journal["size"]:
                appended(stream, journal["size"])
    if marker_matches is None:
        marker_matches = current[0] == marker[0] and marker[1] <= current[1] <= last
    _require(marker_matches, "The usage marker does not match the exported journal.")
    retired = None if absent else _retired(path, step["store_retired_as"])
    return retired, (had_marker if verifying else key in state), watermark


def _binding_order(header, rows):
    ordered = hashlib.sha256(offline.encoded(header))
    for item in rows:
        ordered.update(offline.encoded(item))
    return ordered.hexdigest()


def _binding_origin(root, old, row, room):
    """Check the writer's address and copy by value. Never infer visibility from matching words."""
    from ouroboros import chat_uploads, project_dialogue, projects_registry

    # A same-room writer adds only the address. The legacy copy, if any,
    # belongs to the old row and must compare exactly, not authenticate the new address.
    ref = row.get("source_ref")
    same = isinstance(ref, dict) and ref.get("chat_id") == room
    origin = projects_registry._validated_origin(dict(ref=ref, text=None if same else row.get("source_text")), room)
    if "source_text" in origin:  # Only cross-room copies carry these optional facts.
        if type(row.get("source_projectable")) is bool:
            origin["source_projectable"] = row["source_projectable"]
        if row.get("source_text_placeholder") is True:
            origin["source_text_placeholder"] = True
        media = ("source_attachments", "source_channel")
        if ("source_attachments" in row and isinstance(row.get("source_channel"), str)
                and any(k not in old or offline.encoded(old[k]) != offline.encoded(row[k]) for k in media)):
            origin.update(source_attachments=chat_uploads.stored_refs(row["source_attachments"]),
                          source_channel=row["source_channel"])
        if "source_input" in row and ("source_input" not in old
                                      or offline.encoded(row["source_input"]) != offline.encoded(old["source_input"])):
            typed = project_dialogue.opening_input(None, root, retained=row["source_input"])
            if typed:
                origin["source_input"] = typed
    return origin


def _check_missing_copies(bindings, step):
    for task in step.get("texts_missing", ()):
        row = bindings.get(task)
        _require(isinstance(row, dict) and "source_text" not in row, "Missing opening does not match the exported binding.")


def _check_enriched_bindings(root, prior, header, bindings, step):
    """Only a changed prefix needs the writer's byte-identical archive, shared by content."""
    sha = prior["sha256"]
    path = switch.store_bindings._archive_path(root, sha)
    offline.directory(path.parent)
    raw, _ = offline.read_file(path)
    _require(len(raw) == prior["size"] and hashlib.sha256(raw).hexdigest() == sha, "Wrong task bindings archive.")
    original = offline.object_from(raw)
    rows = original.pop("bindings")
    _version(original, optional=step["status"] == "legacy_file_kept")
    _require(isinstance(rows, dict) and len(rows) == prior["rows"]
             and _binding_order(original, rows.items()) == prior["ordered_sha256"]
             and offline.encoded(header) == offline.encoded(dict(original, _schema_version=1)),
             "The task bindings header or archived prefix changed.")
    _check_missing_copies(rows, step)
    for (task, old), (key, row) in zip(rows.items(), bindings.items()):
        _require(task == key, "The task bindings changed order.")
        if offline.encoded(old) == offline.encoded(row):
            continue
        _require(_text(task) and isinstance(old, dict) and isinstance(row, dict) and old.get("task_id", task) == task
                 and _text(old.get("project_id")) and not isinstance(old.get("source_ref"), dict),
                 "The exported task binding cannot gain an origin.")
        room = switch.store_bindings.room_address(old.get("project_chat_id"))
        _require(room, "Missing task binding room.")
        origin = _binding_origin(root, old, row, room)
        # The old writer overlays a validated origin, including any copy, on the ref-less row.
        kept = {k: v for k, v in old.items() if k != "origin_absent"}
        _require(offline.encoded(row) == offline.encoded({**kept, **origin}),
                 "The task binding changed beyond its origin.")


def _bindings(root, step, *, prior, verifying):
    """A kept legacy file has no writer digest. Bind its actual bytes before checkout."""
    from itertools import islice

    path = switch.store_bindings.legacy_path(root)
    _require(step["door"] == _DOOR, "The bindings belong to a different switch.")
    status = step["status"]
    absent = status == "nothing_to_export"
    if absent:
        _require(step["path"] == "" and _count(step["rows"]) and step["rows"] == 0
                 and step.get("nothing_to_export", True) is True and not ({"sha256", "size"} & step.keys()),
                 "Contradictory empty task bindings export.")
        if not verifying:
            confirm_absent(path)
            return None
        if not offline.present(path):
            return None
    else:
        _require(step["path"] == str(switch.store_bindings.LEGACY_REL) and "nothing_to_export" not in step,
                 "The task bindings export names a different file.")
    # Keep just the original byte and ordered prefix digests in Git, never a list of tasks or their texts.
    if prior is not None or (verifying and not absent):
        _require(isinstance(prior, dict) and prior.keys() == {"rows", "size", "sha256", "ordered_sha256"}
                 and _count(prior["rows"]) and _count(prior["size"]) and prior["size"] > 0
                 and all(isinstance(prior[k], str) and re.fullmatch("[0-9a-f]{64}", prior[k])
                         for k in ("sha256", "ordered_sha256")), "Invalid task bindings prefix.")
    raw, _ = offline.read_file(path)
    data = offline.object_from(raw)
    _version(data, optional=status == "legacy_file_kept")
    bindings = data.pop("bindings", None)
    _require(isinstance(bindings, dict), "Unreadable task bindings file.")
    if absent:
        _require(data.keys() == {"_schema_version"} and bindings, "Invalid first task bindings file.")
    limit = 0 if absent else (len(bindings) if prior is None else prior["rows"])
    _require(limit <= len(bindings), "Truncated task bindings prefix.")
    entries = iter(bindings.items())
    ordered = _binding_order(data, islice(entries, limit))
    for task, row in entries:
        _require(_text(task) and isinstance(row, dict) and row.get("task_id", None if absent else task) == task
                 and _text(row.get("project_id")), "Invalid appended task binding.")
    if absent:
        return None  # None of these rows belonged to the publication.
    current = dict(rows=len(bindings), size=len(raw), sha256=hashlib.sha256(raw).hexdigest(), ordered_sha256=ordered)
    stamp = prior if prior is not None else current
    if status == "legacy_file_kept":
        _require(not ({"rows", "size", "sha256"} & step.keys()), "Ambiguous legacy bindings export.")
    else:
        _require(status == "completed" and step["sha256"] == stamp["sha256"] and _count(step["size"])
                 and step["size"] == stamp["size"]
                 and _count(step["rows"]) and step["rows"] == stamp["rows"], "The exported task bindings changed.")
    if prior is not None and current != prior:
        # A bind can also stamp an unstamped legacy map, empty or not.
        if ordered != prior["ordered_sha256"] and status == "legacy_file_kept" and "_schema_version" in data:
            unstamped = {k: v for k, v in data.items() if k != "_schema_version"}
            ordered = _binding_order(unstamped, islice(bindings.items(), limit))
        if ordered == prior["ordered_sha256"]:
            _require(len(bindings) > limit, "The exported task bindings changed without an append.")
        else:
            _require(limit > 0, "The task bindings header changed.")
            _check_enriched_bindings(root, prior, data, bindings, step)
            return stamp
    # A later enrichment can supply text. In that case we checked the original archive instead.
    _check_missing_copies(bindings, step)
    return stamp


def _stream(counts):
    _require(isinstance(counts, dict) and counts.keys() - {"bytes"} == {"rows", "from", "to"}
             and all(_count(n) for n in counts.values()) and counts["from"] <= counts["to"]
             and bool(counts["rows"]) == bool(counts.get("bytes"))
             and (not counts["rows"] or counts["from"] < counts["to"]), "Incomplete dialogue export.")


def _streams(report, *, dialogue):
    """Both exporters return a drive map, including an empty map if no store exists."""
    from ouroboros.dialogue_store import STREAMS

    for streams in report.values():
        _require(isinstance(streams, dict) and streams.keys() == set(STREAMS), "Incomplete dialogue stream list.")
        for counts in streams.values():
            _require(isinstance(counts, dict) and _count(counts.get("rows")), "Missing dialogue row count.")
            if dialogue:
                _stream(counts)
            else:
                _require(set(counts) == {"rows"}, "Incomplete thread expansion.")


def _source_report(step, kind, *, historical):
    """An older reader may get a partial export. Even a failure records its counts so far."""
    packs, handles, size = step["packs"], step["handles"], step["bytes"]
    fields = {"status", "packs", "handles", "bytes"}
    _require(all(_count(n) for n in (packs, handles, size)), "Invalid source container counts.")
    failed = step["status"] == "failed"
    if failed:
        fields.add("error")
        _require(_text(step["error"]), "Missing source container failure.")
    if "target" not in step:
        # Only after checkout can the writer fail while identifying the working tree itself.
        _require(historical and failed and step.keys() == fields and not (packs or handles or size),
                 "Unknown source reader.")
        return
    target = step["target"]
    fields.add("target")
    _require(historical or target == kind, "The source reader changed.")
    if target == switch.task_source_export.CURRENT:
        _require(step["status"] == "nothing_to_export" and step.keys() == fields and not (packs or handles or size),
                 "Unexpected source container export.")
        return
    _require(target in (switch.task_source_export.STEP_1, switch.task_source_export.BEFORE_CONTAINERS)
             and (failed or step["status"] == "restored")
             and step.keys() - {"skipped_containers", "call_bodies"} == fields, "Incomplete source container export.")
    # Private calls add bytes without a checkpoint handle. A pack can fail on its first handle.
    calls = step.get("call_bodies", 0)
    _require(_count(calls) and ("call_bodies" not in step or calls > 0)
             and (not handles or packs) and (not size or handles or calls), "Inconsistent source container counts.")
    if "skipped_containers" in step:
        skipped = step["skipped_containers"]
        # A directory or custody read failure has no task id.
        _require(isinstance(skipped, list) and skipped and all(
            isinstance(row, dict) and row.keys() == {"task_id", "container", "error"}
            and isinstance(row["task_id"], str) and _text(row["container"]) and _text(row["error"])
            for row in skipped), "Invalid skipped source containers.")


def _wake_report(step):
    _require(step == {"status": "nothing_to_export"}
             or step.keys() == {"status", "error"} and step["status"] == "failed" and _text(step["error"])
             or step.keys() == {"status", "source", "link", "tasks"} and step["status"] == "exported"
             and re.fullmatch("[0-9a-f]{64}", step["link"]) and _count(step["tasks"]) and _text(step["source"]),
             "Incomplete wake transition export.")


def _missing_texts(step):
    """A completed binding export may name lost copies. The historical file can already be gone."""
    fields = {"status", "at", "door", "rows", "path", "sha256", "size", "texts_missing"}
    missing = step["texts_missing"]
    _require(step.keys() == fields and step["status"] == "completed"
             and step["path"] == str(switch.store_bindings.LEGACY_REL) and re.fullmatch("[0-9a-f]{64}", step["sha256"])
             and _count(step["size"]) and step["size"] > 0 and _count(step["rows"])
             and isinstance(missing, list) and 0 < len(missing) <= step["rows"]
             and all(_text(task) for task in missing) and len(set(missing)) == len(missing),
             "Invalid missing binding texts.")


def _reports(root, receipt, needs, kind=None, *, historical=False):
    steps = receipt["steps"]
    start, end = _time(receipt["intent"]["requested_at"]), _time(receipt["export"]["completed_at"])
    for name, step in steps.items():
        _require(isinstance(step, dict), f"Invalid {name} export report.")
        if name == "source_containers":
            _source_report(step, kind, historical=historical)
            continue
        if name == "wake_transitions":
            _wake_report(step)
            continue
        _require(step.get("ok", True) is True and not ({"error", "skipped_containers", "call_bodies"} & step.keys())
                 and (name == "bindings" or "texts_missing" not in step),
                 f"The {name} export did not finish.")
        _version(step, optional=True)
        if name in ("facts", "money", "bindings"):
            _require(start <= _time(step["at" if name == "bindings" else "completed_at"]) <= end
                     and (step["status"] == "completed" or name != "facts" and step["status"] == "nothing_to_export"
                          or name == "bindings" and step["status"] == "legacy_file_kept"),
                     f"Stale or incomplete {name} export.")
        if name == "bindings":
            _require(step["door"] == receipt["intent"]["door"], "The bindings belong to a different switch.")
            if "texts_missing" in step:
                _missing_texts(step)
        if name in ("threads", "dialogue"):
            _streams(step, dialogue=name == "dialogue")
        if name == "handles":
            counts = step["packs"], step["handles"], step["bytes"]
            _require(all(_count(n) for n in counts) and (not any(counts) or step["status"] == "restored"),
                     f"Inconsistent counts in {name}.")
    if needs["handles"]:
        handles = steps["handles"]
        _require(handles["status"] == ("restored" if handles["packs"] else "no_packs"),
                 "Incomplete checkpoint restoration.")
    if needs["dialogue"]:
        _require(steps["threads"].keys() == steps["dialogue"].keys(), "The dialogue and thread drives differ.")
    drives = _drives(root, steps.get("threads", {}), historical=historical)
    if needs["dialogue"] and "dispatch_notices" in steps:
        notices = steps["dispatch_notices"]
        _stream(notices)
        first = steps["dialogue"].get(drives.get(root))
        _require(notices["from"] == (first["chat"]["to"] if first else 0),
                 "The final chat flush does not follow the dialogue export.")
    return drives


def _expected_steps(readers, wake):
    expected = {key for key, required in readers.needs.items() if required} | {"source_containers"}
    if readers.bindings_out:
        expected.add("bindings")
    if wake:
        expected.add("wake_transitions")
    return expected


def _expanded_dialogue(path, *, publishing):
    """A thread-only target keeps writing this file. Verify the hand-off header without a SQLite open."""
    from ouroboros import dialogue_store

    info = offline._regular(path)
    # Closing a private descriptor could release another thread's SQLite locks.
    with switch.store.open_for_read(path) as stream:
        _require(os.path.samestat(info, os.fstat(stream.fileno())), "The dialogue store was replaced.")
        header = stream.read(100)
    _require(utils.file_identity(offline._regular(path)) == utils.file_identity(info),
             "The dialogue store changed during inspection.")
    page = int.from_bytes(header[16:18], "big")
    page = 65536 if page == 1 else page
    wal = header[18:20] == b"\x02\x02"
    _require(info.st_ino and info.st_size and 512 <= page <= 65536 and not page & (page - 1)
             and info.st_size % page == 0 and len(header) == 100 and header.startswith(b"SQLite format 3\0")
             and int.from_bytes(header[68:72], "big") in dialogue_store._APPLICATION_ID.values()
             and int.from_bytes(header[60:64], "big") == dialogue_store.SCHEMA_VERSION
             and (header[18:20] == b"\x01\x01" or wal and not publishing), "Unverified dialogue expansion.")
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        if offline.present(sidecar):
            sibling = offline._regular(sidecar)
            _require(suffix != "-wal" or wal or not sibling.st_size, "The dialogue store was not handed off.")
    # The proof can outlive the interpreter. Windows exposed creation as ctime before 3.12.
    born = utils.change_stamp_ns(info, windows=True) if os.name == "nt" else getattr(info, "st_birthtime", None)
    return _store_stamp((info.st_dev, info.st_ino, born, page)), info.st_size


def _steps(root, receipt, readers, wake, kind, *, proof, require_root_dialogue=False):
    needs, steps, retired = readers.needs, receipt["steps"], receipt["retired"]
    expected = _expected_steps(readers, wake)
    _require(isinstance(steps, dict) and steps.keys() - {"dispatch_notices"} == expected
             and isinstance(retired, dict) and (needs["facts"] or not retired),
             "Missing or unsupported rollback export step.")
    drives = _reports(root, receipt, needs, kind)
    if require_root_dialogue:
        _require(root in drives, "Missing full export of the new dialogue store.")
    # An admission refusal can add a notice after the ordinary export. The
    # final flush is owed even if that notice created the first chat store.
    flush = needs["dialogue"] and (root in drives or offline.present(root / launch_roots.DIALOGUE_STORE_REL))
    _require(("dispatch_notices" in steps) == flush, "Missing or unsupported rollback export step.")
    prior = proof.get("prefixes") if proof is not None else None
    _require(prior is None or isinstance(prior, dict), "Invalid rollback prefix evidence.")
    prefixes, dialogue = {}, {}
    if needs["threads"]:
        if flush:
            drives.setdefault(root, str(root))  # A final notice may have created the first store.
        elif root not in drives:
            path = root / launch_roots.DIALOGUE_STORE_REL
            if proof is None or needs["dialogue"]:
                confirm_absent(path)
            elif offline.present(path):
                # The sealed thread report omitted the absent root. Its first store belongs to the reader.
                _expanded_dialogue(path, publishing=False)
        for drive, name in drives.items():
            path = drive / launch_roots.DIALOGUE_STORE_REL
            if needs["dialogue"]:
                dialogue[name] = _store_stamp(utils.file_identity(offline._regular(path)))  # frozen behind JSONL
            else:
                identity, size = _expanded_dialogue(path, publishing=proof is None)
                floor = size if proof is None else prior["live_dialogue"][name]
                _require(_count(floor) and 0 < floor <= size, "Truncated live dialogue store.")
                prefixes.setdefault("live_dialogue", {})[name] = floor
                dialogue[name] = identity, floor
    # Bind only the live files this handoff appended to, without walking the archives.
    if needs["dialogue"]:
        from ouroboros.dialogue_store import LIVE_REL

        for drive, name in drives.items():
            files = {}
            for stream, relative in LIVE_REL.items():
                written = steps["dialogue"].get(name, {}).get(stream, {}).get("bytes", 0)
                if drive == root and stream == "chat":
                    written += steps["dispatch_notices"].get("bytes", 0)
                if written:
                    path = drive / relative
                    offline.directory(path.parent)
                    # The cursor is logical. Earlier lines can precede the batch in this file.
                    size = prior["dialogue"][name][stream] if prior is not None else None
                    files[stream] = offline.file_digest(path, prefix_size=size)
                    _require(files[stream][0] >= written, "Truncated dialogue publication.")
                    prefixes.setdefault("dialogue", {}).setdefault(name, {})[stream] = files[stream][0]
            dialogue[name] = dialogue[name], files
    bindings = money = None
    if readers.bindings_out:
        bindings = _bindings(root, steps["bindings"], prior=prior.get("bindings") if prior is not None else None,
                             verifying=proof is not None)
        if bindings is not None:
            prefixes["bindings"] = bindings
    if needs["money"]:
        marker = prior.get("usage_marker") if prior is not None else None
        money, had_marker, watermark = _money(root, steps["money"], had_marker=marker, verifying=proof is not None)
        # An old reader can finish its first import. Only a pre-existing watermark must match.
        if watermark is not None and (proof is None or "usage_import" in (prior or {})):
            prefixes["usage_import"] = watermark
        # An absent journal and absent marker need no prefix entry.
        if money is not None or had_marker:
            prefixes["usage_marker"] = had_marker
    stamps = {"dialogue": dialogue, "bindings": bindings and bindings["sha256"],
              "facts": _facts(root, steps["facts"], retired) if needs["facts"] else {}, "money": money}
    return stamps, prefixes


def _confirmed(result, target):
    return (isinstance(result, dict) and result.get("ok") is True and result.get("head") == target
            and "status" not in result and not result.get("error"))


def _earlier(receipt, attempt, tx, row):
    """An unrelated, settled receipt can remain beside an inline rollback."""
    if receipt is None:
        return
    intent = receipt["intent"]
    result = receipt["switched"] if "switched" in receipt else receipt["abandonment"]
    other = intent.get("attempt_id", "") != tx.get("attempt_id")
    started = row["operation_started_at"] or tx.get("requested_at")
    if "switched" not in receipt:
        settled = result.get("status") == "completed" and "retired" not in receipt
    elif result.get("ok") is False:
        # resume_pending_switch can record this even before a retirement map was saved.
        export = receipt["export"]
        if result["message"] == "the switch never ran after the export":
            terminal = result.keys() == {"ok", "message", "at"}
            if "abandonment" in receipt:
                # A hand-off refusal restores the stores before the next boot records the non-switch.
                abandoned = receipt["abandonment"]
                terminal = (terminal and "retired" not in receipt and abandoned["status"] == "completed"
                            and abandoned.keys() <= {"status", "at", "facts", "money"}
                            and _time(export["completed_at"]) <= _time(abandoned["at"]) <= _time(result["at"]))
        else:
            # An intervening successful Update may have advanced HEAD without replacing this receipt.
            head = result.get("head", "")
            terminal = ("abandonment" not in receipt and "retired" in receipt
                        and result.keys() == {"ok", "message", "at", "head"} and _text(result["message"])
                        and re.fullmatch(_OID, head) and len(head) == len(tx["pre_update_sha"])
                        and (head == tx["pre_update_sha"] or _git("cat-file", "-t", head) == "commit"))
        settled = (other and intent["door"] in switch.DOORS and terminal and export["status"] == "completed"
                   and isinstance(receipt.get("retired", {}), dict) and re.fullmatch(_OID, intent["target_sha"])
                   and _time(intent["requested_at"]) <= _time(export["completed_at"]) <= _time(result["at"]))
    else:
        settled = ("abandonment" not in receipt and receipt["export"]["status"] == "completed"
                   and isinstance(receipt["retired"], dict)
                   and _confirmed(result, intent["target_sha"]))
    _require(settled and _text(intent["door"]) and _text(intent["target_sha"])
             and intent.get("attempt_id") != attempt and "before_replace" not in receipt,
             "An earlier switch is unresolved or conflicts with this rollback.")
    if result.get("ok") is False or (other and started and tx.get("strategy") == "replace"):
        _require(_time(result["at"]) < _time(started), "Conflicting switch during Update.")


def _publication(root, repo, tx, *, receipt, proof):
    target, attempt = tx["pre_update_sha"], _check_switch_records(root, tx)
    observation = tx["rollback_observation"]
    deferred = proof["mode"] == "deferred" if proof is not None else receipt is not None
    readers, wake, kind = _return_readers(root, repo, target, observation, inline=not deferred)
    needs = readers.needs
    saved = offline.record(root / switch.RECEIPT_REL, optional=True)
    if not deferred:
        _earlier(saved, attempt, tx, observation)
        return {"mode": "inline", "previous_receipt_sha256": _digest(saved)}

    _require(saved is not None and (proof is not None or _digest(saved) == _digest(receipt))
             and set(saved) - {"switched"} == {"intent", "export", "steps", "attempts", "retired"}
             and _count(saved["attempts"]) and 1 <= saved["attempts"] <= 2,
             "Check the saved switch receipt after consumption and retirement.")
    intent, export = saved["intent"], saved["export"]
    _rollback_intent(intent, attempt, tx, observation)
    _require(set(export) == {"status", "needs", "completed_at"} and export["status"] == "completed"
             and offline.encoded(export["needs"]) == offline.encoded(needs)
             and _time(intent["requested_at"]) <= _time(export["completed_at"]),
             "This export does not cover the observed rollback.")
    # The owner publishes this disposition before Git. Only its confirmation
    # of the exact target may replace it; no Boolean failure is a fresh retry.
    result = saved["switched"]
    if proof is not None and _confirmed(result, target):
        _require(set(result) == {"ok", "head", "at", "message"} and isinstance(result["message"], str)
                 and _time(result["at"]) >= _time(proof["before_checkout"]["at"]), "Invalid checkout acknowledgement.")
        result = proof["before_checkout"]
    _require(isinstance(result, dict) and set(result) == {"status", "at"} and result["status"] == "unconfirmed"
             and _time(result["at"]) >= _time(export["completed_at"]), "Conflicting checkout outcome.")
    stamps, prefixes = _steps(root, saved, readers, wake, kind, proof=proof,
                              require_root_dialogue=observation.get("dialogue_absent_at_boot"))
    publication = {k: v for k, v in saved.items() if k != "switched"}
    row = {"mode": "deferred", "before_checkout": result, "publication_sha256": _digest([publication, stamps])}
    if prefixes:
        row["prefixes"] = prefixes
    return row


def _handoff(root, repo, paths, tx, source, *, receipt=None, proof=None):
    _version(tx)
    _require(tx["phase"] == _PHASE and _text(tx.get("rollback_reason")) and "rollback_handoff" not in tx,
             "Missing rollback handoff or reason.")
    _require(tx.get("strategy") != "replace" or source["head"] == tx["target_sha"],
             "An unlanded Replace cannot authorize a rollback checkout.")
    profile, previous = _profile(root, paths, tx, source)
    _require(previous, "The original boot observation is missing.")
    publication = _publication(root, repo, tx, receipt=receipt, proof=proof)
    _observation(root, tx, source, profile, previous, published=publication["mode"] == "deferred")
    generation = profile["initialization_id"]
    _require(_text(generation), "Missing Update profile generation.")
    row = {"_schema_version": 1, "source": source, "initialization_id": generation, "stash_ref": _stash(tx),
           **publication}
    row["binding_sha256"] = _digest([tx, row])
    return row


def prepare(root, repo_dir, tx: dict, *, receipt=None) -> dict:
    """Bind the exact proposed marker to the live attempt and publication under the Update lock."""
    with _reading():
        root, repo, paths = offline.bound_paths(root, repo_dir)
        live = _marker(repo)
        source = _checkout(repo, live, reason=tx.get("rollback_reason"))
        # The writer rescues the current tree and may replace a previous gate
        # diagnostic with the recovery note for the pinned, preserved stash.
        changed = {"phase", "_schema_version", "rollback_reason", "rollback_rescue", "rollback_rescue_error",
                   "failed_update_ref", "stash_restore_status"}
        preserved = tx.get("stash_restore_status") == "preserved"
        if preserved and tx.get("stash_sha") and _text(tx.get("gate_blocked_detail")):
            changed.add("gate_blocked_detail")
        _require(tx.get("stash_restore_status", "") in (("", "preserved") if tx.get("stash_sha") else ("", "not_needed"))
                 and _digest({k: v for k, v in live.items() if k not in changed}) ==
                 _digest({k: v for k, v in tx.items() if k not in changed}),
                 "The saved Update attempt or observation changed.")
        return _handoff(root, repo, paths, tx, source, receipt=receipt)


def verify(root, repo_dir, tx: dict) -> None:
    """Only a saved handoff on the restored branch is eligible for offline completion."""
    with _reading():
        root, repo, paths = offline.bound_paths(root, repo_dir)
        _require(_digest(_marker(repo)) == _digest(tx), "The rollback handoff was not saved or changed.")
        handoff = tx["rollback_handoff"]
        _require(isinstance(handoff, dict) and isinstance(handoff.get("source"), dict), "Missing rollback handoff.")
        future = {k: v for k, v in tx.items() if k != "rollback_handoff"}
        source = _checkout(repo, future, restored=handoff["source"], reason=tx.get("rollback_reason"))
        expected = _handoff(root, repo, paths, future, source, proof=handoff)
        _require(_digest(handoff) == _digest(expected), "The saved rollback handoff no longer matches.")
