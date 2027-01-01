"""Finish an interrupted Update rollback only where the previous commit is already in place.

Quit Ouroboros and its launcher and keep the checkout and profile idle.
Use python -I -B with this script's absolute path in a separate trusted
Git checkout. Supply the installation's five absolute launch paths. Review
the local recovery addresses, then repeat with --apply PREVIEW_SHA256.
No server, checkout, stash application or store conversion runs here.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import NamedTuple
import uuid


SOURCE = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    if not sys.flags.isolated or not sys.flags.dont_write_bytecode:
        sys.exit("Use python -I -B with the absolute script path in a separate trusted checkout.")
    # Load the stdlib-only entry first. Neither package initializer should
    # run before the path and armed-adoption checks.
    sys.path.insert(0, str(SOURCE / "supervisor"))
    import offline_installation as offline

    sys.path[0] = str(SOURCE)
else:
    from supervisor import offline_installation as offline


_HELPER_FILES = ("scripts/finish_rollback.py", "supervisor/offline_installation.py",
                 "supervisor/update_handoff.py", "supervisor/update_merge.py", "ouroboros/__init__.py")
_EFFECT = ("Save the Update record and this offline observation, then remove only this Update marker. "
           "Keep the checkout and any saved local edits as they are. Startup remains untested.")


class Observation(NamedTuple):
    decision: dict
    raw: bytes

    @property
    def token(self) -> str:
        return hashlib.sha256(offline.encoded(self.decision)).hexdigest()

    @property
    def folder(self) -> Path:
        root = Path(self.decision["installation"]["profile"])
        return root / "archive" / "rollback" / self.token[:40]


def _marker(repo: Path) -> Path:
    from supervisor import update_merge

    marker = repo / ".git" / update_merge.UPDATE_TX_MARKER_NAME
    if marker != update_merge._update_tx_marker_path():
        raise ValueError("The Update reader is bound to another checkout.")
    return marker


def _read_update(marker: Path) -> tuple[dict, bytes, tuple]:
    from supervisor import update_merge

    if not offline.present(marker):
        raise ValueError("No live Update marker. The outcome of any earlier attempt is unknown. "
                         "Check the saved observations under archive/rollback in the selected profile.")
    raw, stamp = offline.read_file(marker)
    tx = offline.object_from(raw)
    status, current = update_merge.read_update_tx_strict(distinguish_unreadable=True)
    if status != "valid" or offline.encoded(current) != offline.encoded(tx):
        raise ValueError(f"Cannot confirm the original Update record ({status}).")
    if (type(tx.get("_schema_version")) is not int or tx["_schema_version"] != 1
            or tx.get("phase") != "rollback_handoff" or "stash_restore" in tx or "stash_restored" in tx):
        raise ValueError("Only a version 1 rollback_handoff without a stash return can finish here.")
    branch = tx.get("pre_update_branch")
    sha = tx.get("pre_update_sha")
    if (not isinstance(branch, str) or not branch.strip() or branch != branch.strip()
            or not isinstance(sha, str) or not re.fullmatch("[a-f0-9]{40}(?:[a-f0-9]{24})?", sha)):
        raise ValueError("The Update does not name an exact previous commit and branch.")
    return tx, raw, stamp


def _local_work(tx: dict, root: Path) -> dict:
    """Disclose addresses, never a command, Settings, or an assertion that patches are complete."""
    pointers = {key: tx[key] for key in ("stash_sha", "stash_rescue_path", "failed_update_ref", "stash_ref",
                                        "local_snapshot", "keep_branch", "rescue_path")
                if isinstance(tx.get(key), str) and tx[key]}
    if stash := pointers.get("stash_sha"):
        pointers["stash_branch"] = "refs/heads/rescue-local-" + stash[:12]
    for name in ("rollback_rescue", "progress_rescue"):
        if isinstance(pointer := tx.get(name), dict):
            pointers[name] = {k: pointer[k] for k in ("path", "ref") if isinstance(pointer.get(k), str)}
        if tx.get(name + "_error"):
            pointers[name + "_error"] = "The Update recorded a rescue error. See update.json."
    if tx.get("strategy") == "replace":
        from ouroboros import launch_roots

        if tx["pre_update_dirty_count"]:
            pointers["pre_update_dirty_count"] = tx["pre_update_dirty_count"]
        observed = tx["rollback_observation"]
        if observed["operation_id"]:
            primary = offline.object_from(offline.read_file(root / launch_roots.STATE_COPIES[0])[0])
            link = primary.get("managed_update_attempt")
            if (isinstance(link, dict) and link.get("operation_id") == observed["operation_id"]
                    and link.get("tx_attempt_id") == tx["attempt_id"] and link.get("base_sha") == tx["pre_update_sha"]
                    and link.get("target_sha") == tx["target_sha"]
                    and link.get("started_at") == observed["operation_started_at"]
                    and link.get("generation") == observed["operation_generation"]
                    and isinstance(link.get("keep_branch"), str) and link["keep_branch"].strip()):
                pointers.setdefault("keep_branch", link["keep_branch"])
        # The later rollback snapshot cannot account for edits that Replace already set aside.
        if tx["pre_update_dirty_count"] and "rescue_path" not in pointers:
            pointers["replace_rescue_lookup"] = (
                "For the original edits, look for rescue.path and keep_branch in ui_update_requested "
                "in logs/supervisor.jsonl or the rotated archive/supervisor_*.jsonl files (including compressed "
                "copies) under this profile (strategy replace, status.current_sha "
                f"{tx['pre_update_sha']}, status.latest_sha {tx['target_sha']})."
            )
            if observed["operation_started_at"]:
                pointers["replace_started_at"] = observed["operation_started_at"]
    return pointers


def _receipt_revision(root: Path, *, deferred: bool):
    """Disclose gaps in this rollback only. The handoff reader checks the full receipt."""
    from ouroboros import store_switch

    path = root / store_switch.RECEIPT_REL
    if not offline.present(path):
        return None
    raw, stamp = offline.read_file(path)
    saved = offline.object_from(raw)
    revision = {"sha256": hashlib.sha256(raw).hexdigest(), "revision": stamp}
    if deferred:
        steps = saved["steps"]
        sources = steps.get("source_containers", {})
        gaps = {"source_export_failed": sources.get("status") == "failed",
                "skipped_containers": len(sources.get("skipped_containers", ())),
                "wake_export_failed": steps.get("wake_transitions", {}).get("status") == "failed",
                "missing_openings": len(steps.get("bindings", {}).get("texts_missing", ()))}
        if any(gaps.values()):
            revision["export_gaps"] = gaps
    return revision


def _still_current(args, observation: Observation, check_locks) -> Path:
    from ouroboros import store_switch
    from ouroboros.installation_stop import confirm_absent

    decision = observation.decision
    confirm_absent(args.profile / store_switch.INTENT_REL)
    if _receipt_revision(args.profile, deferred=decision["deferred"]) != decision["switch_receipt"]:
        raise ValueError("The switch receipt changed during recovery.")
    check_locks()
    marker = _marker(args.repo)
    if offline.read_file(marker) != (observation.raw, decision["marker_revision"]):
        raise ValueError("The Update record changed during recovery.")
    return marker


def _observe(args, check_locks) -> Observation:
    from supervisor import update_handoff

    installation = offline.installation(args, SOURCE)
    tx, raw, stamp = _read_update(_marker(args.repo))
    deferred = tx["rollback_handoff"].get("mode") == "deferred"
    receipt = _receipt_revision(args.profile, deferred=deferred)
    helper = offline.checkout(SOURCE, required=_HELPER_FILES)
    installed = offline.checkout(args.repo, branch=tx["pre_update_branch"], expected=tx["pre_update_sha"],
                                 own_marker=_marker(args.repo).name)
    # One owner of the handoff, including attempt/profile, publication, stash and rescue.
    if update_handoff.verify(args.profile, args.repo, tx) is not None:
        raise ValueError("Unexpected Update handoff verification result.")
    attempt = update_handoff.rollback_switch_attempt(tx)
    if not isinstance(attempt, str) or not re.fullmatch("rollback[a-f0-9]{64}", attempt):
        raise ValueError("No verified rollback attempt.")
    decision = {"effect": _EFFECT, "installation": installation, "helper": helper, "checkout": installed,
                "rollback_attempt": attempt, "update_attempt": tx.get("attempt_id"),
                "marker_sha256": hashlib.sha256(raw).hexdigest(), "marker_revision": stamp,
                "deferred": deferred, "switch_receipt": receipt, "local_work": _local_work(tx, args.profile)}
    result = Observation(decision, raw)
    _still_current(args, result, check_locks)
    if args.apply is not None and args.apply != result.token:
        raise ValueError("The installation or Update differs from the preview. Preview again.")
    return result


def _evidence(observation: Observation, at: str) -> dict[str, bytes]:
    from supervisor import update_recovery

    row = observation.decision
    checkout = row["checkout"]
    work = row["local_work"]
    gaps = (row["switch_receipt"] or {}).get("export_gaps")
    stash = work.get("stash_sha")
    note = update_recovery.stash_recovery_details(
        work, update_recovery.stash_recovery_note(stash) if stash else "")
    text = (
        f"Offline Update recovery observed at {at}\n"
        f"The clean checkout already matched {checkout['head']} on {checkout['branch']}.\n"
        "Marker removal was still pending when this file was saved. Startup remains untested.\n\n"
        "This command leaves the files as it found them and applies no stash.\n"
        + ("Incomplete exports: " + json.dumps(gaps, sort_keys=True) + "\n" if gaps else "")
        + (note + "\n" if note else "")
        + "Compare the saved copies with any later edits before recovering work. "
        "Check rescue_meta.json for gaps in a rescue copy.\n\n"
        "Local work addresses recorded by Update\n"
        + json.dumps(work, indent=2, sort_keys=True, ensure_ascii=False)
        + "\nThe exact Update record is in update.json beside this file.\n"
    )
    proof = {"observed_at": at, "observer": "finish_rollback", "stage": "before_marker_removal",
             "preview_sha256": observation.token, "observation": row}
    return {"update.json": observation.raw, "observation.json": offline.encoded(proof),
            "README.txt": text.encode("utf-8", "backslashreplace")}


def _archive_parent(root: Path, *, create: bool) -> Path:
    path = root
    for name in ("archive", "rollback"):
        path /= name
        if not offline.present(path):
            if not create:
                break
            path.mkdir(mode=0o700)
        offline.directory(path)
    return path


def _check_archive(observation: Observation, at: str) -> None:
    folder = observation.folder
    offline.directory(folder)
    for name, data in _evidence(observation, at).items():
        if offline.read_file(folder / name)[0] != data:
            raise ValueError(f"Recovery evidence changed at {folder / name}.")


def _previous_observation(observation: Observation) -> str | None:
    folder = observation.folder
    if not offline.present(folder):
        return None
    offline.directory(folder)
    proof = offline.object_from(offline.read_file(folder / "observation.json")[0])
    at = proof["observed_at"]
    datetime.fromisoformat(at)
    _check_archive(observation, at)
    return at


def _archive(observation: Observation) -> str:
    """Publish the three files together. Retrying never overwrites even a damaged original."""
    from ouroboros.platform_file_rename import publish_new
    from ouroboros import utils

    folder = observation.folder
    root = Path(observation.decision["installation"]["profile"])
    parent = _archive_parent(root, create=True)
    at = _previous_observation(observation)
    if at is None:
        at = utils.utc_now_iso()
        staged = parent / f".finish-rollback-{uuid.uuid4().hex}"
        staged.mkdir(mode=0o700)
        for name, data in _evidence(observation, at).items():
            utils.write_owner_only_bytes(staged / name, data)
        utils.fsync_folder(staged)
        publish_new(staged, folder, link=False)
        _check_archive(observation, at)
    for path in (folder, parent, parent.parent, root):
        utils.fsync_folder(path)
    return at


def finish(args, report: dict) -> str:
    from ouroboros import utils
    from ouroboros.git_observation import local_git_objects
    from ouroboros.installation_stop import confirm_absent

    with local_git_objects():
        # Even a stale --apply proves its choice before creating any lock file.
        with offline.admission(args, apply=False) as check:
            preview = _observe(args, check)
            _archive_parent(args.profile, create=False)
            _previous_observation(preview)
        report.update(decision=preview.decision, preview_sha256=preview.token, evidence=str(preview.folder))
        if args.apply is None:
            return "preview"
        with offline.admission(args, apply=True) as check:
            before = _observe(args, check)
            report["observed_at"] = _archive(before)
            after = _observe(args, check)
            if after != before:
                raise ValueError("The stopped installation changed while saving evidence.")
            _check_archive(after, report["observed_at"])
            marker = _still_current(args, after, check)
            # Every Update writer takes the bootstrap lock. clear_update_tx
            # would try to enter it again and accepts an absent marker.
            report["marker_removal"] = "unconfirmed"
            marker.unlink()
            utils.fsync_folder(marker.parent)
            confirm_absent(marker)
            report["marker_removal"] = "removed"
    return "completed"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    offline.add_installation_paths(parser)
    parser.add_argument("--apply", metavar="PREVIEW_SHA256", help="finish only the exact previewed rollback")
    args = parser.parse_args(argv)
    if args.apply is not None and not re.fullmatch("[a-f0-9]{64}", args.apply):
        parser.error("--apply requires the full preview SHA-256")
    report = {"marker_removal": "not attempted"}
    try:
        offline.bind(args, SOURCE)
        status = finish(args, report)
    except (Exception, KeyboardInterrupt) as exc:
        status = "refused" if report["marker_removal"] == "not attempted" else "unconfirmed"
        report.update(error=type(exc).__name__, message=str(exc),
                      next="Keep Ouroboros stopped. Preserve later edits and recovery records. "
                           "Check the installation and Update evidence before another preview.")
    if status == "preview":
        report["next"] = f"Keep Ouroboros stopped. To finish, repeat with --apply {report['preview_sha256']}."
    elif status == "completed":
        report["next"] = "The Update marker was removed. Check README.txt in the evidence folder for local work."
    print(json.dumps({"status": status, **report}, indent=2))
    return 0 if status in ("preview", "completed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
