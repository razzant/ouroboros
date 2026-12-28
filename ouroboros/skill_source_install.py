"""Install, update and uninstall skills from connected sources: one lifecycle for every caller.

The Skills page, Ouroboros's own tools and the starter installer all use these functions inside the
one skill lifecycle lane. An install resolves a catalog item, copies the release from the source's
local cache (a pointer entry fetches its author's repository at the exact commit), verifies the copy
against the release digest (a mismatch is refused), lands it atomically with the existing rollback
snapshot and writes the install record, whose basis is the source row's trust or an explicit check. A
built-in lands through the built-in source's own installer (``skill_builtin``), which writes the same
record. ``trusted``, recorded ``self_check`` and owner update ``owner_skip`` keep preflight, then grant under
the owner's auto-grant setting, install dependencies, turn it on once ready and reload an extension that
is on; ``review`` lands the skill, starts its ordinary review job and returns: the review grants, installs
dependencies and turns it on only when it leaves no blockers. Turning on is ``reconcile_turn_on_when_ready``:
an explicit choice of the owner is never overridden. One installed skill per name: another source's skill
of the same name is replaced only on an explicit confirmation, and the replaced payload is kept as the
previous copy.

An update names its exact candidate (digest) and refuses when the source moved meanwhile. ``replace``
keeps the previous payload; review-basis replacement also persists lifecycle state until review ends
or the owner accepts it. Rejected/interrupted updates restore that snapshot in the lane; startup settles
those without a live review. ``keep`` records the skipped release, ``merge`` lays out base, new and local
trees (three-way only when the base release can be fetched again): the owner's request goes through the
owner's door like Repair, so the task's edits count as the owner's; Ouroboros asking for itself gets
the trees for its own task, whose edits stay unreviewed until a review passes. Nothing here updates or
repairs a skill on its own.
"""

from __future__ import annotations

import logging
import pathlib
import shutil
import stat
import threading
import time
import uuid
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

from ouroboros.skill_install_record import (
    ACTIVATION_UNSETTLED,
    SkillInstallError,
    activation_pending,
    clear_install_record,
    discard_update_snapshot,
    drop_starter_publication,
    install_basis_fields,
    install_record_path,
    journal_starter_publication,
    read_install_record,
    keep_previous_payload,
    own_publication,
    published_starter_claim,
    settle_before_replacement,
    settle_pending_update,
    restore_update_snapshot,
    retain_update_snapshot,
    update_backup_path,
    update_install_record,
    write_install_record,
)
from ouroboros.skill_source_catalog import (
    entry_payload_dir,
    find_item,
    installed_index,
    installed_release_digest,
    read_manifest,
    record_matches_row,
    row_for_record,
    tree_release_digest,
)
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

BUCKETS = {"builtin": "native", "hub": "ouroboroshub", "git": "ouroboroshub"}
REGISTRY_BUCKET = "clawhub"  # where a registry install lands (``marketplace.install``)


def _note(progress: Optional[Callable[[str], None]], message: str) -> None:
    if progress is not None:
        try:
            progress(message)
        except Exception:
            log.debug("install progress callback failed", exc_info=True)


def _source_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    fields = {key: row[key] for key in ("id", "kind", "name", "url", "part") if row.get(key)}
    if row["kind"] in {"hub", "git"}:  # the view it read: another revision or folder is another release line
        fields.update({key: str(row.get(key) or "") for key in ("ref", "commit", "path")})
    return fields


def _select_check(plan: Dict[str, Any], **options: Any) -> None:
    try:
        plan.update(install_basis_fields(plan["basis"], **options))
    except ValueError as exc:
        raise SkillInstallError("bad_check", str(exc), 400) from exc


# --- planning ----------------------------------------------------------------------------------------

def plan_install(drive_root: pathlib.Path, item_id: str, *, replace: bool = False,
                 rows: Optional[List[Dict[str, Any]]] = None,
                 repo_dir: Optional[pathlib.Path] = None,
                 expected_source_key: str = "", expected_digest: str = "",
                 starter_reset_id: str = "", starter_adopt: bool = False,
                 starter_builtin: bool = False) -> Dict[str, Any]:
    """Resolve an install from local data and refuse what cannot happen; nothing is written.

    ``expected_source_key``/``expected_digest`` are the selectors the shown card holds: when present, the
    resolved item must still be that source view and release, else ``candidate_changed`` and the caller
    re-plans from a fresh card. The same check runs before queueing and again in the lane on selection.
    A registry item carries no digest at plan time; its landed bytes are checked against
    ``expected_digest`` at landing."""
    if starter_reset_id and replace:
        raise SkillInstallError("name_taken", "A starter selection cannot replace an installed skill.")
    try:
        row, item, snapshot = find_item(drive_root, item_id, rows=rows, repo_dir=repo_dir)
    except LookupError as exc:
        raise SkillInstallError("not_found", f"{exc}.", 404) from exc
    if row["kind"] == "local":
        raise SkillInstallError("local_source", f"{item['name']} is read in place from {row['name']}; it is "
                                                 "already installed there.")
    if item.get("withdrawn"):
        reason = str((item["withdrawn"] or {}).get("reason") or "no reason given")
        raise SkillInstallError("withdrawn", f"{item['name']} was withdrawn by {row['name']}: {reason}.")
    if row["kind"] != "registry" and not item.get("digest"):
        raise SkillInstallError("no_release", f"{item['name']} cannot be installed: its files could not be read.")
    expected_key = str(expected_source_key or "").strip()
    if expected_key and str(item.get("source_key") or "") != expected_key:
        raise SkillInstallError("candidate_changed",
                                f"{row['name']} now presents {item.get('name') or item_id} from another source view; "
                                "look at the card again.",
                                candidate={"version": str(item.get("version") or ""),
                                           "digest": str(item.get("digest") or ""),
                                           "source_key": str(item.get("source_key") or "")})
    expected_release = str(expected_digest or "").strip()
    if (expected_release and row["kind"] != "registry" and item.get("digest")
            and str(item["digest"]) != expected_release):
        raise SkillInstallError("candidate_changed",
                                f"{row['name']} now offers a different release of {item.get('name') or item_id}; "
                                "look at the card again.",
                                candidate={"version": str(item.get("version") or ""),
                                           "digest": str(item["digest"]),
                                           "source_key": str(item.get("source_key") or "")})
    plan = {"row": row, "item": item, "snapshot": snapshot, "name": item.get("name", ""), "basis": row["trust"],
            "occupant": None, "already_installed": False}
    registry_retry = starter_reset_id and row["kind"] == "registry"
    index = installed_index(drive_root) if item.get("name") or registry_retry else {}
    if registry_retry:
        from ouroboros.marketplace.clawhub import may_be_same_skill
        from ouroboros.marketplace.provenance import read_provenance
        from ouroboros.skill_sources import effective_registry_url

        origin = effective_registry_url(row.get("url"))
        for name, held in index.items():
            record = held.get("record") or {}
            source = record.get("source") or {}
            if (origin and held["locations"] == ["clawhub"] and source.get("id") == row["id"]
                    and source.get("kind") == "registry" and record.get("starter_reset_id") == starter_reset_id
                    and may_be_same_skill(record.get("entry"), item.get("registry_slug"))):
                installed_origin = (read_provenance(drive_root, name) or {}).get("registry_url")
                if installed_origin and effective_registry_url(installed_origin) == origin:
                    plan.update(name=name, own_landing=record)
                    return plan
        if origin and (published := _registry_publication(drive_root, row, item, starter_reset_id, origin)):
            plan.update(name=published[0], registry_landing=published[1])
            return plan
    name = item.get("name")
    occupant = index.get(name)
    bucket = BUCKETS.get(row["kind"])
    reset_target = pathlib.Path(drive_root) / "skills" / bucket / name if (
        starter_reset_id and bucket and name) else None
    if not occupant:
        if reset_target and (reset_target.is_symlink() or reset_target.exists()):
            raise SkillInstallError("name_taken", f"The folder for {name} is already taken; it was left unchanged.",
                                    occupant={"name": name, "source": "", "locations": []})
        return plan
    record = occupant.get("record")
    same = bool(record and record_matches_row(record, row) and record.get("entry") == name)
    holder = ((record or {}).get("source") or {}).get("name") or ", ".join(occupant["locations"])
    facts = {"occupant": {"name": name, "source": holder, "locations": list(occupant["locations"])}}
    if reset_target:
        if occupant["locations"] == [bucket] and pathlib.Path(occupant["skill_dir"]).resolve() == (
                pathlib.Path(drive_root).resolve() / "skills" / bucket / name):
            source = (record or {}).get("source") or {}
            own = bool(same and source.get("id") == row["id"] and source.get("kind") == row["kind"]
                       and source.get("part") == row.get("part") and record.get("starter_reset_id") == starter_reset_id)
            resumed = own and (record.get("release") or {}).get("digest") == item["digest"]
            marker = ".seed-origin" if row["kind"] == "builtin" else ".ouroboroshub.json"
            pending = _pending_starter_record(drive_root, reset_target, row, item, starter_reset_id)
            # This Reset's own landing of an earlier release (the catalog moved on after a stop before its review
            # was recorded): that one local payload, checked against the release it recorded, is finished and
            # reviewed; the newer release stays for Update.
            earlier = None if row["kind"] == "builtin" or resumed or pending else record if own else (
                None if record is not None else _pending_starter_record(drive_root, reset_target, row, item,
                                                                        starter_reset_id, any_release=True))
            if earlier and _holds_recorded_release(reset_target, earlier, bucket):
                plan.update({"own_landing" if earlier is record else "journal_landing": earlier})
                return plan
            if resumed and row["kind"] == "builtin":
                seed = entry_payload_dir(drive_root, row, snapshot, name, repo_dir=repo_dir)
                if _matches_retained_release(seed, reset_target, item["digest"], bucket=bucket):
                    plan["own_landing"] = record
                    return plan
            elif resumed or (pending and (record is None or record.get("converted_from") == marker)):
                plan.update(retained=reset_target, retained_record=record if resumed else pending, resumed=resumed,
                            pending_landing=bool(pending))
                return plan
            elif (record or {}).get("converted_from") == marker:
                # A built-in copy is the app's own release only when its bytes are (the landing compares them);
                # a Hub or Git copy is adopted only on an explicit tick.
                if starter_adopt or row["kind"] == "builtin":
                    plan.update(retained=reset_target)
                else:
                    plan.update(not_adopted=record)
                return plan
            elif ((starter_adopt or row["kind"] == "builtin") and record is None
                  and (row["kind"] != "builtin" or (reset_target / marker).is_file())):
                try:
                    install_record_path(drive_root, name).lstat()
                except FileNotFoundError:
                    plan.update(retained=reset_target)
                    return plan
        raise SkillInstallError("name_taken", f"The folder for {name} is already taken; it was left unchanged.",
                                **facts)
    if same and (record.get("release") or {}).get("digest") == item["digest"]:
        if starter_builtin and row["kind"] == "builtin":
            folder = pathlib.Path(occupant["skill_dir"])
            native = pathlib.Path(drive_root).resolve() / "skills" / BUCKETS["builtin"] / name
            if occupant["locations"] != ["native"] or folder != native or not (folder / ".seed-origin").is_file():
                raise SkillInstallError("name_taken", f"The folder for {name} is already taken.", **facts)
        plan["already_installed"] = True
        return plan
    if same:
        raise SkillInstallError("update_instead", f"{item['name']} is installed from {row['name']}; use Update.",
                                **facts)
    if len(occupant["locations"]) > 1:
        raise SkillInstallError("name_collision", f"Several folders already use the name {item['name']}; "
                                                  "rename one first.", **facts)
    if "user_repo" in occupant["locations"]:
        raise SkillInstallError("name_taken", f"{item['name']} lives in your local skills folder; rename or "
                                              "remove it there first.", **facts)
    if not replace:
        raise SkillInstallError("name_taken", f"A skill named {item['name']} is already installed ({holder}). "
                                              "Keep it, or replace it.", **facts)
    plan["occupant"] = occupant
    return plan


def _install_record(plan: Dict[str, Any], *, actor: str, reason: str, task_id: str,
                    turn_on_when_ready: bool) -> Dict[str, Any]:
    row, item, snapshot = plan["row"], plan["item"], plan["snapshot"]
    entry = next((e for e in snapshot.get("entries") or [] if e.get("name") == item["name"]), {})
    source = entry.get("source") or {}
    release: Dict[str, Any] = {"version": item.get("version", ""), "digest": item["digest"]}
    if row["kind"] == "builtin":
        release["path"] = f"skills/{item['name']}"
    elif source.get("kind") == "git":
        release.update(commit=source.get("commit", ""), repo=source.get("repo", ""), path=source.get("path", ""))
    elif row["kind"] in {"hub", "git"}:
        prefix = str(snapshot.get("path") or "")
        release.update(commit=str(snapshot.get("commit") or ""),
                       path="/".join(part for part in (prefix, str(source.get("path") or "")) if part))
    record = {"source": _source_fields(row), "entry": item["name"], "release": release,
              "base_digest": item["digest"], "basis": plan["basis"], "official": bool(item.get("official")),
              "installed_by": "ouroboros" if actor == "ouroboros" else "owner",
              "turn_on_when_ready": bool(turn_on_when_ready)}
    if reason:
        record["reason"] = str(reason)[:500]
    if task_id:
        record["task_id"] = str(task_id)
    if plan.get("check"):
        record["check"] = plan["check"]
    return record


# --- landing -----------------------------------------------------------------------------------------

def _move_aside(skill_dir: pathlib.Path, name: str) -> pathlib.Path:
    rollback = skill_dir.parent / ".rollback"
    rollback.mkdir(parents=True, exist_ok=True)
    aside = rollback / f"{name}.replaced-{uuid.uuid4().hex[:12]}"
    skill_dir.rename(aside)
    return aside


def _unload(drive_root: pathlib.Path, name: str) -> bool:
    """Unload before the payload changes; True when the extension was live (``update_skill``'s rule)."""
    from ouroboros.extension_loader import is_extension_live, unload_extension
    from ouroboros.extension_registry_state import _lifecycle_lock_for, realtime_load_refusal

    with _lifecycle_lock_for(name):
        if refusal := realtime_load_refusal(name):
            raise SkillInstallError(refusal, "A live call is using this skill; retry after it ends.")
        was_live = bool(is_extension_live(name, pathlib.Path(drive_root)))
        unload_extension(name)
    return was_live


def _undo_landing(drive_root: pathlib.Path, name: str, record: Dict[str, Any], rollback: Any,
                  aside: Optional[pathlib.Path], occupant_dir: pathlib.Path, was_live: bool) -> None:
    """Return a failed landing to the previous payload, then reconcile an extension that was live
    against the owner's current choice and live calls. Without a snapshot nothing was replaced (its
    owner removed an incomplete copy); a reconcile failure is logged and never replaces the error."""
    from ouroboros.marketplace.install import restore_payload_state
    from ouroboros.skill_uninstall_state import reconcile_after_aborted_change

    if record.get("pending_update"):
        restored = restore_update_snapshot(drive_root, name, "landing_failed")
    else:
        if rollback is not None:
            restore_payload_state(rollback)
        restored = True
    if aside is not None and not occupant_dir.exists():
        aside.rename(occupant_dir)
    if restored and was_live:
        reconcile_after_aborted_change(drive_root, name)


def _land_builtin(drive_root: pathlib.Path, plan: Dict[str, Any], record: Dict[str, Any], *,
                  repo_dir: Optional[pathlib.Path], progress: Optional[Callable[[str], None]]) -> Dict[str, Any]:
    """A built-in lands through its own source's installer, inside the same rollback as every release."""
    from ouroboros.config import ensure_data_skills_dir
    from ouroboros.marketplace.install import snapshot_payload_state
    from ouroboros.skill_builtin import new_builtin_publication

    name = plan["name"]
    target = ensure_data_skills_dir(pathlib.Path(drive_root)) / BUCKETS["builtin"] / name
    _note(progress, f"Installing {name} from the built-in skills…")
    if check_name := plan.get("check_builtin_name"):
        with new_builtin_publication(pathlib.Path(drive_root), target, check_name) as publish:
            return _install_builtin_record(drive_root, name, record, repo_dir, publish_new=publish)
    occupant_dir = pathlib.Path((plan.get("occupant") or {}).get("skill_dir") or target)
    was_live, rollback, aside = False, None, None
    try:
        was_live = _unload(drive_root, name)
        rollback = snapshot_payload_state(drive_root, name, target)
        if occupant_dir.exists() and occupant_dir.resolve() != target.resolve():
            aside = _move_aside(occupant_dir, name)
        if plan.get("update"):
            retain_update_snapshot(rollback, record)
        landed = _install_builtin_record(drive_root, name, record, repo_dir)
    except Exception:
        _undo_landing(drive_root, name, record, rollback, aside, occupant_dir, was_live)
        raise
    if not record.get("pending_update"):
        keep_previous_payload(rollback.backup_dir, name)
    keep_previous_payload(aside, name)
    return landed


def _install_builtin_record(drive_root: pathlib.Path, name: str, record: Dict[str, Any],
                            repo_dir: Optional[pathlib.Path], *,
                            publish_new: Optional[Callable[[pathlib.Path], str]] = None) -> Dict[str, Any]:
    from ouroboros.config import REPO_DIR
    from ouroboros.skill_builtin import install_builtin_skill

    result = install_builtin_skill(
        name, drive_root=pathlib.Path(drive_root), seed_dir=pathlib.Path(repo_dir or REPO_DIR) / "skills",
        turn_on_when_ready=bool(record.get("turn_on_when_ready")), installed_by=record["installed_by"],
        reason=str(record.get("reason") or ""), task_id=str(record.get("task_id") or ""),
        **({"publish_new": publish_new, "expected_digest": record["release"]["digest"], "source": record["source"]}
           if publish_new is not None else {}))
    if not result.get("ok"):
        raise SkillInstallError(str(result.get("code") or "builtin_install_failed"),
                                f"{name} was not installed: {result.get('error') or 'the built-in did not land'}")
    builtin = read_install_record(pathlib.Path(drive_root), name) or {}
    if publish_new is not None:
        record = {**record, "basis": result["basis"]}  # use the strict observation made at publication
    return write_install_record(pathlib.Path(drive_root), name, {**builtin, **record,
                                "release": {**builtin.get("release", {}), **record["release"]}})


def _pending_starter_record(drive_root: pathlib.Path, target: pathlib.Path, row: Dict[str, Any],
                            item: Dict[str, Any], reset_id: str, *,
                            any_release: bool = False) -> Optional[Dict[str, Any]]:
    """The install record this Reset's publication journal holds for ``target`` (published, record not yet written)
    when it names this row and entry, at the offered release (or, ``any_release``, at the one it recorded)."""
    claim = published_starter_claim(drive_root, target)
    record = (claim or {}).get("record")
    if not isinstance(record, dict):
        return None
    source = record.get("source") or {}
    if (record.get("starter_reset_id") != reset_id or source.get("id") != row["id"]
            or source.get("kind") != row["kind"] or source.get("part") != row.get("part")
            or not record_matches_row(record, row) or record.get("entry") != item["name"]
            or not (any_release or (record.get("release") or {}).get("digest") == item["digest"])):
        return None
    return record


def _holds_recorded_release(target: pathlib.Path, record: Dict[str, Any], bucket: str) -> bool:
    """Whether the one local payload at ``target`` is exactly the release ``record`` names."""
    recorded = str((record.get("release") or {}).get("digest") or "")
    try:
        return bool(recorded) and tree_release_digest(target, bucket=bucket) == recorded
    except Exception:  # noqa: BLE001 — an unreadable payload is no release
        return False


def _registry_publication(drive_root: pathlib.Path, row: Dict[str, Any], item: Dict[str, Any], reset_id: str,
                          origin: str) -> Optional[tuple]:
    """A registry starter folder this Reset's choice published before a stop, whose provenance and install record
    were not written yet: (name, journal), found only by its own journal and directory."""
    from ouroboros.marketplace.clawhub import may_be_same_skill
    from ouroboros.skill_sources import effective_registry_url

    bucket = pathlib.Path(drive_root) / "skills" / REGISTRY_BUCKET
    try:
        folders = sorted(path for path in bucket.iterdir() if not path.name.startswith("."))
    except OSError:
        return None
    for target in folders:
        claim = published_starter_claim(drive_root, target)
        record = (claim or {}).get("record") or {}
        source = record.get("source") or {}
        provenance = (claim or {}).get("provenance")
        if (claim and isinstance(provenance, dict) and record.get("starter_reset_id") == reset_id
                and source.get("id") == row["id"] and source.get("kind") == "registry"
                and may_be_same_skill(record.get("entry"), item.get("registry_slug"))
                and effective_registry_url(provenance.get("registry_url")) == origin
                and not install_record_path(drive_root, target.name).exists()):
            return target.name, claim
    return None


def _finish_starter_landing(drive_root: pathlib.Path, target: pathlib.Path, record: Dict[str, Any]) -> Dict[str, Any]:
    if not own_publication(drive_root, target, record):  # right before the record: only this landing's own folder
        raise SkillInstallError("name_taken", f"The folder for {target.name} changed before its install record.")
    try:
        written = write_install_record(drive_root, target.name, record)
    except OSError as exc:
        raise SkillInstallError("landing_pending", f"The install record for {target.name} will be retried.") from exc
    drop_starter_publication(drive_root, target)
    return written


def _finish_registry_publication(drive_root: pathlib.Path, name: str, claim: Dict[str, Any]) -> Dict[str, Any]:
    """Complete the provenance and the install record of this choice's own published registry folder."""
    from ouroboros.marketplace.provenance import write_provenance

    target = pathlib.Path(drive_root) / "skills" / REGISTRY_BUCKET / name
    if published_starter_claim(drive_root, target) != claim:  # right before the provenance; the record checks again
        raise SkillInstallError("name_taken", f"The folder for {name} changed during recovery.")
    try:
        write_provenance(drive_root, name, claim["provenance"])
    except OSError as exc:
        raise SkillInstallError("landing_pending", f"The provenance of {name} will be retried.") from exc
    return _finish_starter_landing(drive_root, target, claim["record"])


def _publish_starter_landing(drive_root: pathlib.Path, staging: pathlib.Path, target: pathlib.Path,
                             record: Dict[str, Any], *, automatic_builtin: bool = False) -> Dict[str, Any]:
    from ouroboros.marketplace.install import owns_payload_directory, publish_new_builtin_directory
    from ouroboros.platform_file_rename import rename_exclusive

    identity = staging.lstat()
    journal_starter_publication(drive_root, staging, target, record)
    try:
        (publish_new_builtin_directory if automatic_builtin else rename_exclusive)(staging, target)
    except OSError as exc:
        try:
            not_moved = owns_payload_directory(staging, identity)
        except OSError:
            not_moved = False  # a successful move with a lost result has the same disappearance
        if not_moved:
            drop_starter_publication(drive_root, target)
            if isinstance(exc, FileExistsError):
                raise SkillInstallError("name_taken", f"The folder for {target.name} is already taken.") from exc
        raise SkillInstallError("landing_pending", f"Could not confirm publication of {target.name}: {exc}") from exc
    # A process death here leaves the exact published directory and manifest bound to this Reset.
    return _finish_starter_landing(drive_root, target, record)


def _land_release(drive_root: pathlib.Path, plan: Dict[str, Any], record: Dict[str, Any], *,
                  repo_dir: Optional[pathlib.Path], progress: Optional[Callable[[str], None]]) -> Dict[str, Any]:
    from ouroboros.config import ensure_data_skills_dir
    from ouroboros.marketplace.fetcher import FetchError, copy_tree_checked, land_staged_tree
    from ouroboros.marketplace.install import snapshot_lifecycle_state, snapshot_payload_state
    from ouroboros.skill_builtin import SHIPPED_IGNORE

    row, item, name = plan["row"], plan["item"], plan["name"]
    if row["kind"] == "builtin" and not record.get("starter_reset_id"):
        return _land_builtin(drive_root, plan, record, repo_dir=repo_dir, progress=progress)
    check_name = plan.get("check_builtin_name")
    if check_name:
        check_name(name)  # an unavailable local source must not cost a copy on every retry
    bucket = ensure_data_skills_dir(pathlib.Path(drive_root)) / BUCKETS[row["kind"]]
    target = bucket / name
    _note(progress, f"Reading {name} from {row['name']}…")
    try:
        folder = entry_payload_dir(drive_root, row, plan["snapshot"], name, repo_dir=repo_dir)
    except Exception as exc:
        raise SkillInstallError("fetch_failed", f"{name} could not be read from {row['name']}: {exc}", 502) from exc
    staging = bucket / ".staging" / f"{name}-{uuid.uuid4().hex[:12]}"
    try:
        if row["kind"] == "builtin":
            # Preserve the executable bits and layout of the app's shipped files as the native installer does.
            shutil.copytree(folder, staging, ignore=SHIPPED_IGNORE)
        else:
            copy_tree_checked(folder, staging)
    except (FetchError, OSError) as exc:
        raise SkillInstallError("payload_refused", f"{name} was not installed: {exc}") from exc
    try:
        digest = tree_release_digest(staging, bucket=BUCKETS[row["kind"]])
    except Exception as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise SkillInstallError("payload_unreadable", f"{name} was not installed: {exc}") from exc
    if digest != item["digest"]:
        shutil.rmtree(staging, ignore_errors=True)
        raise SkillInstallError("digest_mismatch", f"The copy of {name} does not match its release digest; "
                                                   "nothing was installed.", expected=item["digest"], actual=digest)
    if retained := plan.get("retained"):
        try:
            expected = pathlib.Path(drive_root).resolve() / "skills" / BUCKETS[row["kind"]] / name
            if (retained.resolve() != expected or target.resolve() != expected
                    or not _matches_retained_release(staging, target, item["digest"], bucket=BUCKETS[row["kind"]])):
                raise SkillInstallError("name_taken", f"The retained copy of {name} does not match this release; "
                                                      "it was left unchanged.")
            if plan.get("resumed"):
                return plan["retained_record"]  # its environment was built for this adoption: keep it
            if plan.get("pending_landing"):
                pending = _pending_starter_record(drive_root, target, row, item, record["starter_reset_id"])
                if pending != plan["retained_record"]:
                    raise SkillInstallError("name_taken", f"The folder for {name} changed during recovery.")
                return _finish_starter_landing(drive_root, target, pending)
            _drop_retained_environment(target)  # rebuilt from the checked release's declarations
            from ouroboros.work_skill_payloads import drop_work_environment

            drop_work_environment(name, item["digest"])  # a managed skill's real dependency build: this release's own
            return write_install_record(drive_root, name, record)
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    _note(progress, f"Installing {name}…")
    if record.get("starter_reset_id"):
        try:
            if row["kind"] == "builtin":
                (staging / ".seed-origin").write_text("seeded_from=skills\nsource=builtin\n", encoding="utf-8")
                if check_name:
                    record = {**record, "basis": check_name(name)}
                    try:
                        snapshot_lifecycle_state(drive_root, name, strict=True)
                    except OSError as exc:
                        raise SkillInstallError("landing_pending",
                                                f"Cannot read the current state for {name}: {exc}") from exc
            return _publish_starter_landing(drive_root, staging, target, record, automatic_builtin=bool(check_name))
        finally:
            shutil.rmtree(staging, ignore_errors=True)
    occupant_dir = pathlib.Path((plan.get("occupant") or {}).get("skill_dir") or target)
    was_live, rollback, aside = False, None, None
    try:
        was_live = _unload(drive_root, name)
        rollback = snapshot_payload_state(drive_root, name, target)
        if occupant_dir.exists() and occupant_dir.resolve() != target.resolve():
            aside = _move_aside(occupant_dir, name)
        if plan.get("update"):
            retain_update_snapshot(rollback, record)
        land_staged_tree(staging, target, replacement_suffix="replaced-source")
        written = write_install_record(pathlib.Path(drive_root), name, record)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        _undo_landing(drive_root, name, record, rollback, aside, occupant_dir, was_live)
        raise
    if not record.get("pending_update"):
        keep_previous_payload(rollback.backup_dir, name)
    keep_previous_payload(aside, name)
    return written


def _dependency_environment(retained: pathlib.Path, path: pathlib.Path) -> bool:
    """The isolated dependency environment the installer builds inside an unmanaged copy (never part of a release):
    the real ``.ouroboros_env`` folder, and the ``node_modules`` link into it."""
    from ouroboros.marketplace.isolated_deps import ENV_DIRNAME

    info = path.lstat()
    if path.name == ENV_DIRNAME:
        return stat.S_ISDIR(info.st_mode)
    if path.name == "node_modules" and stat.S_ISLNK(info.st_mode):
        env = retained / ENV_DIRNAME
        return (env.is_dir() and not env.is_symlink()
                and path.resolve() == (env / "node" / "node_modules").resolve())
    return False


def _drop_retained_environment(retained: pathlib.Path) -> None:
    """Before adopting a matched copy, remove the environment its pre-Reset installation built (link first)."""
    from ouroboros.marketplace.isolated_deps import ENV_DIRNAME

    link = retained / "node_modules"
    if link.is_symlink():
        link.unlink()
    env = retained / ENV_DIRNAME
    if env.is_dir() and not env.is_symlink():
        shutil.rmtree(env)


def _bundled_bytecode(path: pathlib.Path) -> bool:
    """A name in the app's bundled tree a built-in landing never copies (``__pycache__``, ``*.pyc``): the bundled
    release digest leaves it out too (``bundled_release_digest``), so the comparison skips it on that side alone."""
    from ouroboros.skill_builtin import SHIPPED_IGNORE

    return bool(SHIPPED_IGNORE(str(path.parent), [path.name]))


def _same_plain_tree(staged: pathlib.Path, retained: pathlib.Path, *, bucket: str = "", top: bool = True) -> bool:
    """Only exact ordinary files qualify; at the top, allow the legacy Hub note and the dependency environment.
    For a built-in (``native``) the bundled side may carry Python's bytecode, which is skipped there only: the
    retained side is compared strictly."""
    from ouroboros.marketplace.fetcher import _MAX_PER_FILE_BYTES

    left, right = staged.lstat(), retained.lstat()
    if stat.S_ISDIR(left.st_mode) and stat.S_ISDIR(right.st_mode):
        children = {path.name: path for path in staged.iterdir()
                    if not (bucket == "native" and _bundled_bytecode(path))}
        for path in retained.iterdir():
            original = children.pop(path.name, None)
            if original is None and top and bucket and path.name == (
                    ".seed-origin" if bucket == "native" else ".ouroboroshub.json"):
                info = path.lstat()
                if stat.S_ISREG(info.st_mode) and info.st_size <= _MAX_PER_FILE_BYTES:
                    continue
            if original is None and top and bucket and _dependency_environment(retained, path):
                continue
            if original is None or not _same_plain_tree(
                    original, path, bucket="native" if bucket == "native" else "", top=False):
                return False
        return not children
    if (stat.S_ISREG(left.st_mode) and stat.S_ISREG(right.st_mode) and left.st_size == right.st_size):
        with staged.open("rb") as source, retained.open("rb") as local:
            return all(local.read(len(block)) == block for block in iter(lambda: source.read(65536), b"")) and not local.read(1)
    return False


def _matches_retained_release(staged: pathlib.Path, retained: pathlib.Path, digest: str, *, bucket: str) -> bool:
    from ouroboros.skill_dependencies import payload_declared_install_specs
    from ouroboros.skill_loader import SkillPayloadUnreadable

    try:
        if not _same_plain_tree(staged, retained, bucket=bucket):
            return False
        manifest = read_manifest(staged)  # the two manifest files agree byte for byte
        if manifest is None or tree_release_digest(retained, manifest, bucket=bucket) != digest:
            return False
        # Hub installs use the payload resolver, not the state provenance for ClawHub. The release hash can
        # bind a sidecar's raw declaration while the dependency installer actually sees its normalized auto list.
        return (payload_declared_install_specs(SimpleNamespace(skill_dir=retained, manifest=manifest))
                == payload_declared_install_specs(SimpleNamespace(skill_dir=staged, manifest=manifest)))
    except (OSError, ValueError, TypeError, AttributeError, SkillPayloadUnreadable):
        return False


def _install_registry(drive_root: pathlib.Path, plan: Dict[str, Any], *, actor: str, reason: str, task_id: str,
                      turn_on_when_ready: bool, repo_dir: Optional[pathlib.Path],
                      progress: Optional[Callable[[str], None]], expected_digest: str = "",
                      version: str = "", starter_reset_id: str = "") -> Dict[str, Any]:
    from ouroboros.config import REPO_DIR
    from ouroboros.marketplace.install import install_skill

    row, item = plan["row"], plan["item"]
    record = {"source": _source_fields(row), "basis": plan["basis"], "official": False,
              "installed_by": "ouroboros" if actor == "ouroboros" else "owner",
              "turn_on_when_ready": bool(turn_on_when_ready),
              **({"reason": str(reason)[:500]} if reason else {}), **({"task_id": task_id} if task_id else {})}
    if plan.get("check"):
        record["check"] = plan["check"]
    if starter_reset_id:
        record["starter_reset_id"] = starter_reset_id  # the landing of a post-Reset starter list (see plan_install)
    result = install_skill(pathlib.Path(drive_root), pathlib.Path(repo_dir or REPO_DIR),
                           slug=item["registry_slug"], version=str(version or "") or None, auto_review=False,
                           progress_callback=progress,
                           install_record=record, registry_url=row.get("url") or None,
                           expected_digest=str(expected_digest or ""))
    if not result.ok:
        codes = {"name_taken", "landing_pending", "activation_unsettled", "owner_uninstalled", "uninstall_source_unknown",
                 "author_needed"}
        code = result.error_code if result.error_code in codes else "registry_install_failed"
        raise SkillInstallError(code, result.error or "install failed", int(result.error_status or 400))
    plan["name"] = result.sanitized_name  # the adapter decides the local name (it may avoid a clash)
    return read_install_record(pathlib.Path(drive_root), result.sanitized_name) or {}


# --- acceptance and turning on -------------------------------------------------------------------------

def accept_and_turn_on(drive_root: pathlib.Path, name: str, *, repo_path: Optional[str] = None,
                       repo_dir: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    """After an accepted release landed (inside its lane job): the deterministic preflight floor, then the
    grants the owner's auto-grant setting gives, the dependencies, turning on when ready, and the extension's
    reconcile to the accepted bytes (``_reload_accepted``).

    A failed preflight keeps the release off (a payload failure persists the pending record the gate
    honours before the install basis; an infrastructure failure persists nothing).
    """
    from ouroboros.config import REPO_DIR
    from ouroboros.marketplace.install import _MarketplaceReviewCtx
    from ouroboros.skill_dependencies import ensure_skill_dependencies
    from ouroboros.skill_lifecycle_actions import _reload_accepted, reconcile_turn_on_when_ready
    from ouroboros.skill_loader import auto_grant_if_enabled, find_skill
    from ouroboros.skill_review import run_acceptance_preflight

    drive = pathlib.Path(drive_root)
    if repo_path is None:
        from ouroboros.config import get_skills_repo_path

        repo_path = get_skills_repo_path()
    out: Dict[str, Any] = {"accepted": False, "granted_keys": [], "granted_permissions": [], "deps_status": ""}
    preflight = run_acceptance_preflight(_MarketplaceReviewCtx(drive, pathlib.Path(repo_dir or REPO_DIR)), drive, name)
    if not preflight.get("ok"):
        return {**out, "turn_on": "not_ready", "preflight_error": str(preflight.get("error") or "")[:500],
                "setup_error": "Its files did not pass the check; it remains off."}
    loaded = find_skill(drive, name, repo_path=repo_path)
    if loaded is not None and not loaded.load_error and loaded.review.gate_for(loaded.content_hash)["executable_review"]:
        grant = auto_grant_if_enabled(drive, loaded)
        out.update(accepted=True, granted_keys=list(grant.granted_keys),
                   granted_permissions=list(grant.granted_permissions))
        out["deps_status"], deps_error = ensure_skill_dependencies(drive, loaded)
        if deps_error:
            out["deps_error"] = deps_error
            out["setup_error"] = "Its packages did not install; it remains unavailable."
    if out["deps_status"] in {"installed", "not_required"}:  # only proven readiness permits turn-on
        out["turn_on"] = reconcile_turn_on_when_ready(drive, name, repo_path=repo_path,
                                                      reason="installed release accepted")["action"]
        if out["turn_on"] not in {"enabled", "load_error"}:  # those two already loaded (or tried) these bytes
            out.update(_reload_accepted(drive, loaded, repo_path))
    else:
        out["turn_on"] = "not_ready"
    return out


def run_in_lane(drive_root: pathlib.Path, kind: str, target: str, runner: Callable[[], Any], *,
                message: str = "", chat_id: int = 0) -> Any:
    """Run one blocking operation through the skill lifecycle lane (tools, starter)."""
    from ouroboros.skill_lifecycle_queue import LifecycleJobOptions, run_lifecycle_job_blocking

    def _error(value: Any) -> str:
        return str(value.get("error") or "") if isinstance(value, dict) and value.get("ok") is False else ""

    return run_lifecycle_job_blocking(
        kind=kind, target=target, source="skills", message=message or f"{kind} {target}", chat_id=chat_id,
        runner=runner, options=LifecycleJobOptions(drive_root=pathlib.Path(drive_root), result_error=_error),
    )


def _await_install_review_slot(drive_root: pathlib.Path, name: str, digest: str, queued: str,
                               expected_update: Optional[dict] = None) -> bool:
    """Wait outside the lane. Return True if a matching job takes responsibility for setup and for settling
    ``expected_update`` (the job's recorded kept update); a job that settles another update is waited out."""
    from ouroboros.skill_lifecycle_queue import lifecycle_job_reserved
    from ouroboros.skill_review_runner import _running_job_interrupt_reason, read_review_job

    while True:
        time.sleep(1)
        job = read_review_job(drive_root, name)
        live = job.get("status") == "running" and not _running_job_interrupt_reason(job)
        if digest and job.get("content_hash") == digest and (live or (queued and job.get("job_id") == queued)) and (
                expected_update is None or (job.get("pending_update") or {}) == expected_update):
            return True
        if not live and not (queued and lifecycle_job_reserved(queued)):
            return False


def start_review(drive_root: pathlib.Path, name: str, *, repo_dir: Optional[pathlib.Path] = None,
                 reviewers: Optional[List[str]] = None, reason: str = "", chosen_by: str = "owner", panel: Any = None,
                 ctx: Any = None, digest: str = "", expected_update: Optional[dict] = None) -> threading.Thread:
    """Start the ordinary review job of an install in the background.

    The review lends the lifecycle lane out while its panel reads the frozen payload; when it leaves no
    blockers it grants, installs dependencies and turns the skill on as its record asks
    (``skill_review_runner``). An interrupted review stays an honest interrupted job, never an acceptance.
    ``expected_update`` is the landing's own ``_review_handoff`` token: the lane is free by now, so a later landing
    may already hold the record.
    """
    from ouroboros.reviewer_slot_config import compose_review_panel
    from ouroboros.marketplace.install import _MarketplaceReviewCtx
    from ouroboros.model_wait import TaskModelWait, current_model_wait, operation_wait_scope
    from ouroboros.deadline_utils import task_wall_origin
    from ouroboros.config import REPO_DIR
    from ouroboros.skill_lifecycle_queue import start_review_delivery
    import copy

    panel = panel or compose_review_panel(reviewers or (), reason, surface="skill", chosen_by=chosen_by)
    # Capture the real caller before returning from install/update. The review
    # runs later, but its authority, money and room still belong to this task.
    # A separate carrier keeps the runner's temporary review fields out of the
    # author's next tool call; contextvars retain the host's usage/source scope.
    review_ctx = copy.copy(ctx) if ctx is not None else _MarketplaceReviewCtx(
        pathlib.Path(drive_root), pathlib.Path(repo_dir or REPO_DIR))
    if ctx is not None:
        review_ctx.task_metadata = dict(getattr(ctx, "task_metadata", None) or {})
        review_ctx.messages = list(getattr(ctx, "messages", None) or [])
        review_ctx.pending_events = []
        review_ctx.owner_wait_callback = review_ctx.review_wait_callback = None
    # This worker owns no author slot. Give the ordinary review operation a
    # frozen task frame, without the author's live waits/typing or call clocks.
    # Its own operation wait still retains Stop, Pause, custody and billing.
    parent = current_model_wait()
    review_wait = None
    if ctx is not None and parent is not None:
        task = {key: value for key, value in parent.task.items()
                if not str(key).startswith("_") or key in {"_attempt", "_presence_turn", "_execution_owner"}}
        # A bounded task's execution clock goes on (#4917): its spent time, read at one instant, rides the frame's
        # fresh origin at that instant. On the wall clock that origin stands where the author's recorded start and
        # its own clock place it (``task_wall_origin``), never at a later wall reading: the review still ends when
        # its task does, however long the Mac slept.
        stamp = time.monotonic()
        spent = {} if parent.execution_window_remaining() is None else {
            "_execution_consumed_sec": parent.executed_seconds(now=stamp)}
        task = copy.deepcopy({**task, "metadata": review_ctx.task_metadata, **spent})
        review_wait = TaskModelWait(task=task, drive_root=parent.drive_root,
                                   event_queue=parent.event_queue, worker_slot_held=False)
        if spent:
            review_wait.started_monotonic = stamp
            if (origin := task_wall_origin(parent)) is not None:
                review_wait.started_wall = origin + stamp - parent.started_monotonic
        review_wait.canonical_root = parent.canonical_root
        review_wait.author_detached = True
        review_wait.overrides.update(copy.deepcopy(parent.overrides))
        review_ctx.model_wait_context = review_wait
    source = "tool" if ctx is not None else "skills"
    install = read_install_record(drive_root, name) or {}
    pending_update = (install.get("pending_update") or {}) if expected_update is None else expected_update
    digest = digest or str((install.get("release") or {}).get("digest") or "")

    def _run() -> None:
        with operation_wait_scope(review_wait):
            replaced_update = None
            try:
                from ouroboros.config import get_skills_repo_path
                from ouroboros.skill_review_runner import run_skill_review_lifecycle_blocking

                while True:
                    result = run_skill_review_lifecycle_blocking(
                        review_ctx, name, source=source, repo_path=get_skills_repo_path(),
                        expected_update_digest=digest, expected_update=pending_update, _panel=panel)
                    if result.get("busy_content_hash") or result.get("awaiting_checkpoint"):
                        queued = result.get("job_id", "") if result.get("awaiting_checkpoint") else ""
                        if _await_install_review_slot(drive_root, name, digest, queued, pending_update):
                            return
                        continue
                    if result.get("superseded"):
                        if not pending_update:
                            return
                        replaced_update = pending_update
                    elif result.get("job_id"):
                        return
                    break
            except Exception:
                log.warning("Review after install failed for %s", name, exc_info=True)
            if update_backup_path(drive_root, name).exists():
                run_in_lane(drive_root, "update_settle", name, lambda: settle_pending_update(
                    drive_root, name, expected_digest=digest, replaced_update=replaced_update,
                    expected_update=pending_update))

    return start_review_delivery(f"skill-install-review-{name}", _run, task_id=str(getattr(ctx, "task_id", "") or ""))


def settle_pending_updates_at_startup(drive_root: pathlib.Path) -> None:
    """At startup, in the lane: settle each kept update, then what a restart left of the secret form's allows (a
    claimed grant step is recorded unknown and never runs again; an unclaimed consent whose exact files are already
    admitted finishes once; a known result is published to its card). An interrupted activation settles first."""
    from ouroboros.skill_candidate_activation import settle_activations_at_startup
    from ouroboros.skill_grant_follow import consents_to_recover, recover_consent

    recovered = settle_activations_at_startup(drive_root)
    root = pathlib.Path(drive_root) / "state" / "skills"
    for path in sorted(root.glob("*/update_backup.json")):
        name = path.parent.name
        try:
            run_in_lane(drive_root, "update_settle", name, lambda name=name: (
                None if activation_pending(drive_root, name) else settle_pending_update(drive_root, name)))
        except Exception:
            log.warning("Pending update settlement failed for %s; kept evidence at %s", name, path, exc_info=True)
    for name in consents_to_recover(drive_root):
        try:
            run_in_lane(drive_root, "grant", name, lambda name=name: recover_consent(drive_root, name))
        except Exception:
            log.warning("The allow a restart left for %s was not settled", name, exc_info=True)
    if recovered:
        from ouroboros.skill_builtin import _dependency_pass

        _dependency_pass(drive_root, recovered, log)  # the earlier startup pass may have skipped these names


# --- the operations ----------------------------------------------------------------------------------

def _review_handoff(drive_root: pathlib.Path, name: str) -> Dict[str, Any]:
    """What a landing hands its review before the lane is free: the update it kept, {} for none."""
    return {"needs_review": True,
            "pending_update": (read_install_record(pathlib.Path(drive_root), name) or {}).get("pending_update") or {}}


def install_item(drive_root: pathlib.Path, item_id: str, *, replace: bool = False, actor: str = "owner",
                 reason: str = "", task_id: str = "", turn_on_when_ready: bool = True,
                 rows: Optional[List[Dict[str, Any]]] = None, repo_dir: Optional[pathlib.Path] = None,
                 progress: Optional[Callable[[str], None]] = None,
                 check: str = "review", check_notes: str = "", cyber: Optional[bool] = None,
                 expected_source_key: str = "", expected_digest: str = "",
                 version: str = "", starter_reset_id: str = "", starter_adopt: bool = False,
                 starter_name_check: Optional[Callable[[str], str]] = None) -> Dict[str, Any]:
    """Install one catalog item (inside the lane). A ``review`` result carries ``needs_review``
    and its landing's own update (``_review_handoff``).

    ``expected_source_key``/``expected_digest`` re-check the card's selectors here, on actual selection,
    after the same check before queueing. ``version`` pins a registry offer's disclosed release (registry
    rows only; empty keeps the previous latest-release behavior). ``starter_reset_id`` binds a landing to the
    post-Reset starter list that asked for it (a retry resumes that landing); ``starter_adopt``, for an explicit
    tick, also allows adopting a matching retained copy in place. Neither allows replacement.
    A starter name check authorizes only a new built-in, never replacing an occupant or settling its update."""
    if starter_name_check is not None and replace:
        raise SkillInstallError("name_taken", "A starter selection cannot replace an installed skill.")
    starter_reset_id = starter_reset_id if actor == "owner" else ""
    def plan_now() -> Dict[str, Any]:
        return plan_install(drive_root, item_id, replace=replace, rows=rows, repo_dir=repo_dir,
                            expected_source_key=expected_source_key, expected_digest=expected_digest,
                            starter_reset_id=starter_reset_id, starter_adopt=bool(starter_adopt and starter_reset_id),
                            starter_builtin=starter_name_check is not None)

    from ouroboros.deployment_extensions import install_refusal

    plan = plan_now()
    if plan["name"] and activation_pending(drive_root, plan["name"]):
        if not replace:
            raise SkillInstallError("activation_unsettled", ACTIVATION_UNSETTLED)
        if managed := install_refusal(drive_root, plan["name"]):
            raise SkillInstallError("managed_by_deployment", managed, 403)
        _select_check(plan, check=check, check_notes=check_notes, task_id=task_id, cyber=cyber)
        settle_before_replacement(drive_root, plan["name"], activation_only=True)
        plan = plan_now()  # the previous installed folder may only now be visible
    row, item = plan["row"], plan["item"]
    base = {"ok": True, "id": item["id"], "source": _source_fields(row), "basis": plan["basis"],
            "official": bool(item.get("official"))}
    if held := plan.get("not_adopted"):
        return {**base, "name": plan["name"], "not_adopted": True, "basis": held["basis"]}
    if plan["already_installed"]:
        return {**base, "name": plan["name"], "already_installed": True, "version": item.get("version", "")}
    from ouroboros.skill_sources import source_key
    from ouroboros.skill_uninstall_state import repository_key, starter_folder_uninstall_code

    bucket = BUCKETS.get(row["kind"], "")  # a registry folder is final only in its writer, which checks it there
    if starter_reset_id and bucket and (code := starter_folder_uninstall_code(
            drive_root, bucket, plan["name"], starter_reset_id, source_key(row), plan["name"], repository_key(row))):
        raise SkillInstallError(code, "The removed copy's source is unknown. To install this skill, use Extensions › "
                                      "Skills." if code == "uninstall_source_unknown" else "The owner uninstalled "
                                "this skill; the Reset does not install it again.")  # before anything lands
    if managed := install_refusal(drive_root, plan["name"]):  # before settling, landing or replacing anything
        raise SkillInstallError("managed_by_deployment", managed, 403)
    if starter_name_check is not None and row["kind"] == "builtin" and not (plan.get("retained") or plan.get("own_landing")):
        plan["check_builtin_name"] = starter_name_check
    _select_check(plan, check=check, check_notes=check_notes, task_id=task_id, cyber=cyber)
    lands_here = row["kind"] != "registry" and not (starter_reset_id or plan.get("check_builtin_name")) and all(
        plan.get(key) is None for key in ("registry_landing", "own_landing", "journal_landing"))
    if not plan.get("retained") and (plan.get("occupant") or lands_here and plan["name"]
                                     and update_backup_path(drive_root, plan["name"]).exists()):
        settle_before_replacement(drive_root, plan["name"])  # also a kept update discovery no longer reads
    if plan.get("registry_landing") is not None:  # this choice's own folder, published before a stop
        record = _finish_registry_publication(drive_root, plan["name"], plan["registry_landing"])
    elif plan.get("own_landing") is not None:
        record = plan["own_landing"]  # a retry of this choice's own built-in or registry landing: nothing lands
    elif plan.get("journal_landing") is not None:  # its own earlier release, published before its record
        target = pathlib.Path(drive_root) / "skills" / BUCKETS[row["kind"]] / plan["name"]
        if _pending_starter_record(drive_root, target, row, item, starter_reset_id,
                                   any_release=True) != plan["journal_landing"]:
            raise SkillInstallError("name_taken", f"The folder for {plan['name']} changed during recovery.")
        record = _finish_starter_landing(drive_root, target, plan["journal_landing"])
    elif row["kind"] == "registry":
        record = _install_registry(drive_root, plan, actor=actor, reason=reason, task_id=task_id,
                                   turn_on_when_ready=turn_on_when_ready, repo_dir=repo_dir, progress=progress,
                                   expected_digest=expected_digest, version=version,
                                   starter_reset_id=starter_reset_id)
    else:
        new_record = _install_record(plan, actor=actor, reason=reason, task_id=task_id,
                                     turn_on_when_ready=turn_on_when_ready)
        if starter_reset_id:
            new_record["starter_reset_id"] = starter_reset_id  # a retry of this choice resumes, never skips review
        record = _land_release(drive_root, plan, new_record, repo_dir=repo_dir, progress=progress)
    release = record.get("release") or {}
    basis = str(record.get("basis") or plan["basis"])  # the basis the record holds is what the gate reads
    result = {**base, "name": plan["name"], "basis": basis, "version": release.get("version", item.get("version", "")),
              "digest": release.get("digest", ""), "replaced": bool(plan.get("occupant") and not plan.get("retained"))}
    if basis == "trusted" and (check != "review" or check_notes):
        result["check_ignored"] = "This source is trusted; no additional check is needed."
    if basis in {"trusted", "self_check", "owner_skip"}:
        result["acceptance"] = accept_and_turn_on(drive_root, result["name"], repo_dir=repo_dir)
    else:
        from ouroboros.skill_review_runner import review_job_recorded

        result.update(_review_handoff(drive_root, result["name"]))
        if ((plan.get("resumed") or any(plan.get(key) is not None
                                        for key in ("own_landing", "registry_landing", "journal_landing")))
                and review_job_recorded(drive_root, result["name"], result["digest"])):
            result["needs_review"] = False  # do not replay this release's existing or interrupted job
    return result


def _candidate_plan(drive_root: pathlib.Path, name: str, record: Dict[str, Any], rows: List[Dict[str, Any]],
                    repo_dir: Optional[pathlib.Path]) -> Dict[str, Any]:
    """The update candidate of an install: its source's current entry (any part of the same hub)."""
    row = row_for_record(record, rows)
    if row is None:
        raise SkillInstallError("source_gone", f"The source {name} came from is no longer connected.")
    for candidate_row in [row, *[r for r in rows if r is not row and record_matches_row(record, r)]]:
        try:
            found_row, item, snapshot = find_item(drive_root, f"{candidate_row['id']}/{record.get('entry')}",
                                                  rows=rows, repo_dir=repo_dir)
        except LookupError:
            continue
        if item.get("withdrawn"):
            raise SkillInstallError("withdrawn", f"{name} was withdrawn by {found_row['name']}; it cannot be "
                                                 "updated.")
        return {"row": found_row, "item": item, "snapshot": snapshot, "name": name, "basis": found_row["trust"],
                "occupant": None, "already_installed": False}
    raise SkillInstallError("left_source", f"{name} is no longer offered by {row['name']}; it keeps working.")


def _merge_trees(drive_root: pathlib.Path, name: str, record: Dict[str, Any], plan: Dict[str, Any],
                 repo_dir: Optional[pathlib.Path]) -> Dict[str, str]:
    """Lay out the new release and, when it can be fetched again, the release the local copy started
    from (verified against its base digest), under the data root."""
    from ouroboros.marketplace.fetcher import copy_tree_checked
    from ouroboros.skill_source_git import checkout_at_commit, scratch_dir

    drive = pathlib.Path(drive_root)
    scratch = scratch_dir(drive, f"merge-{name}")
    copy_tree_checked(entry_payload_dir(drive, plan["row"], plan["snapshot"], name, repo_dir=repo_dir), scratch / "new")
    release = record.get("release") or {}
    url = release.get("repo") or (record.get("source") or {}).get("url")
    if release.get("commit") and url and record.get("base_digest"):
        try:
            base_root = checkout_at_commit(drive, str(url), str(release["commit"]))
            copy_tree_checked((base_root / str(release.get("path") or "")).resolve(), scratch / "base")
            if tree_release_digest(scratch / "base") != record["base_digest"]:
                shutil.rmtree(scratch / "base", ignore_errors=True)
        except Exception as exc:
            log.info("Base release of %s is not retrievable: %s", name, exc)
    return {"new_tree": (scratch / "new").relative_to(drive).as_posix(),
            "base_tree": (scratch / "base").relative_to(drive).as_posix() if (scratch / "base").is_dir() else ""}


def _merge_instructions(name: str, item: Dict[str, Any], payload_root: str, trees: Dict[str, str], *,
                        by_owner: bool) -> str:
    base = trees["base_tree"]
    return (
        (f"The owner asked you to merge an update into the locally modified skill {name}.\n\n" if by_owner else
         f"Merge the update of the locally modified skill {name} in this task.\n\n")
        + f"Local copy (keep its intent): {payload_root}\n"
        f"New release {item.get('version', '')} ({item['digest']}): {trees['new_tree']} (data root)\n"
        "Original release it was installed from: "
        + (f"{base} (data root)" if base else "unknown: that release cannot be fetched again") + "\n\n"
        "Merge the new release into the local copy in place: keep the local changes, take the release's "
        "changes, and resolve conflicts by judgment. "
        + ("Use the original release as the common base for a three-way merge. " if base else
           "Without the original release this is a two-way merge: say so in your summary. ")
        + "Then run skill_review for it. Do not enable it or grant keys yourself."
    )


def _start_merge(drive_root: pathlib.Path, name: str, record: Dict[str, Any], plan: Dict[str, Any],
                 loaded: Any, repo_dir: Optional[pathlib.Path], *, actor: str) -> Dict[str, Any]:
    """An owner-initiated Merge is selected-skill work, not a Skills Repair press for key continuity."""
    item = plan["item"]
    trees = _merge_trees(drive_root, name, record, plan, repo_dir)
    try:
        payload_root = pathlib.Path(loaded.skill_dir).resolve().relative_to(pathlib.Path(drive_root).resolve()).as_posix()
    except ValueError:
        payload_root = ""
    by_owner = actor != "ouroboros"
    instructions = _merge_instructions(name, item, payload_root, trees, by_owner=by_owner)
    if by_owner:
        from supervisor.message_bus import get_bridge

        try:
            bridge = get_bridge()
        except AssertionError as exc:
            raise SkillInstallError("not_ready", "Complete provider setup before asking Ouroboros.", 409) from exc
        bridge.ui_send(instructions, broadcast=False, task_constraint={
            "mode": "normal", "skill_name": name, "payload_root": payload_root, "allow_enable": False,
            "allow_review": True}, task_metadata={"client_surface": {"channel": "skill_update"}})
    update_install_record(pathlib.Path(drive_root), name, update_rejected=None, skipped_release_digest=item["digest"], merge={
        "digest": item["digest"], "version": item.get("version", ""), "requested_at": utc_now_iso(),
        "requested_by": "owner" if by_owner else "ouroboros", **trees})
    out = {"ok": True, "name": name, "mode": "merge", "base_available": bool(trees["base_tree"]),
           "candidate": {"version": item.get("version", ""), "digest": item["digest"]}}
    if by_owner:
        return {**out, "task": "queued"}
    return {**out, "task": "current", "local_tree": payload_root, **trees, "instructions": instructions}


def update_installed(drive_root: pathlib.Path, name: str, *, mode: str, digest: str = "", local_digest: str = "",
                     actor: str = "owner", reason: str = "", task_id: str = "",
                     rows: Optional[List[Dict[str, Any]]] = None, repo_dir: Optional[pathlib.Path] = None,
                     progress: Optional[Callable[[str], None]] = None,
                     check: str = "review", check_notes: str = "", skip_review: bool = False, cyber: Optional[bool] = None,
                     author: str = "", version: str = "") -> Dict[str, Any]:
    """Apply one update choice (inside the lane): ``replace``, ``keep`` or ``merge``. ``author`` is whose ClawHub
    skill a copy installed before authors were recorded follows from now on; ``version`` is the release its card showed."""
    from ouroboros.config import get_skills_repo_path
    from ouroboros.skill_loader import find_skill
    from ouroboros.skill_sources import load_sources

    if mode not in {"replace", "keep", "merge"}:
        raise SkillInstallError("bad_mode", "mode is replace, keep or merge.", 400)
    if skip_review and mode != "replace":
        raise SkillInstallError("bad_mode", "skip_review applies only to mode replace.", 400)
    from ouroboros.deployment_extensions import change_refusal

    if mode != "keep" and (managed := change_refusal(name, "update")):  # Keep only records a skipped release
        raise SkillInstallError("managed_by_deployment", managed, 403)
    if activation_pending(drive_root, name):
        if mode != "replace":
            raise SkillInstallError("activation_unsettled", ACTIVATION_UNSETTLED)
        settle_before_replacement(drive_root, name, activation_only=True)
    record = read_install_record(pathlib.Path(drive_root), name)
    loaded = find_skill(pathlib.Path(drive_root), name, repo_path=get_skills_repo_path())
    if record is None or loaded is None:
        raise SkillInstallError("not_from_source", f"{name} was not installed from a source.", 404)
    rows = rows if rows is not None else load_sources()
    current = installed_release_digest(loaded)
    if local_digest and local_digest != current:
        raise SkillInstallError("local_changed", f"The local copy of {name} changed; look at it again.",
                                local_digest=current)
    if (record.get("source") or {}).get("kind") == "registry":
        return _update_registry(drive_root, name, mode=mode, digest=digest, author=author, version=version,
                                repo_dir=repo_dir, progress=progress,
                                acceptance_options={"check": check, "check_notes": check_notes, "cyber": cyber,
                                                    "skip_review": skip_review, "task_id": task_id})
    plan = _candidate_plan(drive_root, name, record, rows, repo_dir)
    item = plan["item"]
    if digest and digest != item["digest"]:
        raise SkillInstallError("candidate_changed", f"{plan['row']['name']} now offers a different release of "
                                                     f"{name}; look at it again.",
                                candidate={"version": item.get("version", ""), "digest": item["digest"]})
    if mode == "keep":
        update_install_record(pathlib.Path(drive_root), name, skipped_release_digest=item["digest"], update_rejected=None)
        return {"ok": True, "name": name, "mode": "keep", "skipped": {"version": item.get("version", ""),
                                                                       "digest": item["digest"]}}
    if mode == "merge":
        return _start_merge(drive_root, name, record, plan, loaded, repo_dir, actor=actor)
    _select_check(plan, check=check, check_notes=check_notes, task_id=task_id, skip_review=skip_review, cyber=cyber)
    settle_before_replacement(drive_root, name)
    record = read_install_record(pathlib.Path(drive_root), name) or record
    plan["update"] = True
    plan["occupant"] = {"skill_dir": str(loaded.skill_dir), "locations": [loaded.location]}
    new_record = _install_record(plan, actor=actor, reason=reason, task_id=task_id,
                                 turn_on_when_ready=bool(record.get("turn_on_when_ready", True)))
    landed = _land_release(drive_root, plan, new_record, repo_dir=repo_dir, progress=progress)
    basis = str(landed.get("basis") or plan["basis"])
    result = {"ok": True, "name": name, "mode": "replace", "basis": basis,
              "version": item.get("version", ""), "digest": item["digest"], "previous_kept": True}
    if basis == "trusted" and (check != "review" or check_notes):
        result["check_ignored"] = "This source is trusted; no additional check is needed."
    if basis in {"trusted", "self_check", "owner_skip"}:
        result["acceptance"] = accept_and_turn_on(drive_root, name, repo_dir=repo_dir)
    else:
        result.update(_review_handoff(drive_root, name))
    return result


def _update_registry(drive_root: pathlib.Path, name: str, *, mode: str, digest: str, author: str, version: str,
                     repo_dir: Optional[pathlib.Path], progress: Optional[Callable[[str], None]],
                     acceptance_options: Dict[str, Any]) -> Dict[str, Any]:
    if mode != "replace":
        raise SkillInstallError("bad_mode", "A registry skill updates by replacing it with the newest version.", 400)
    from ouroboros.config import REPO_DIR
    from ouroboros.marketplace.install import update_skill

    rejected = (read_install_record(drive_root, name) or {}).get("update_rejected") or {}
    if digest and rejected.get("digest") == digest:  # that very release, and whose it was: the restored record may name nobody
        version, author = rejected.get("version") or "", author or rejected.get("entry") or ""
    # The registry is the one the copy's own provenance pins (``update_skill``), never the record's address alone.
    result = update_skill(pathlib.Path(drive_root), pathlib.Path(repo_dir or REPO_DIR), sanitized_name=name,
                          version=version or None, expected_digest=digest, progress_callback=progress, author=author,
                          auto_review=False, acceptance_options=acceptance_options)
    if not result.ok:
        raise SkillInstallError(result.error_code or "registry_update_failed", result.error or "update failed",
                                int(result.error_status or 400),
                                **({"candidate": result.candidate} if result.candidate else {}))
    record = read_install_record(pathlib.Path(drive_root), name) or {}
    trusted = record.get("basis") in {"trusted", "self_check", "owner_skip"}
    out = {"ok": True, "name": name, "mode": "replace", "basis": record.get("basis"),
           "digest": (record.get("release") or {}).get("digest", ""),
            **({"acceptance": accept_and_turn_on(drive_root, name, repo_dir=repo_dir)} if trusted
               else _review_handoff(drive_root, name))}
    if record.get("basis") == "trusted" and (acceptance_options.get("check") != "review"
                                             or acceptance_options.get("check_notes")):
        out["check_ignored"] = "This source is trusted; no additional check is needed."
    return out


def uninstall_installed(drive_root: pathlib.Path, name: str, *, explicit: bool = False,
                        expected_content_hash: str = "") -> Dict[str, Any]:
    """One uninstall for every source (inside the lane). Grants and the publication receipt survive. An ``explicit``
    one (the person's, not a built-in the product retires) waits until no other program's settings run the skill.
    ``expected_content_hash``: the revision the person saw; another copy that took the name since stays."""
    from ouroboros.config import get_skills_repo_path
    from ouroboros.deployment_extensions import change_refusal
    from ouroboros.marketplace.isolated_deps import DEPS_STATE_FILENAME
    from ouroboros.skill_loader import find_skill, skill_state_dir_path
    from ouroboros.skill_uninstall_state import (
        connected_refusal, connections_held, reconcile_after_aborted_change, removal_action, removed_identity,
        still_connected, write_uninstall_tombstone,
    )

    if managed := change_refusal(name, "uninstall"):  # before the unload and the removal
        raise SkillInstallError("managed_by_deployment", managed, 403)
    if activation_pending(drive_root, name):
        raise SkillInstallError("activation_unsettled", ACTIVATION_UNSETTLED)
    loaded = find_skill(pathlib.Path(drive_root), name, repo_path=get_skills_repo_path())
    if loaded is None:
        raise SkillInstallError("not_installed", f"{name} is not installed.", 404)
    record = read_install_record(pathlib.Path(drive_root), name)
    if removal_action(loaded, record) != "uninstall":  # the one admission rule; the words are this remover's
        if loaded.identity_collision:
            raise SkillInstallError("name_collision", f"Several folders use the name {name}; rename one first.")
        if loaded.location == "user_repo":
            raise SkillInstallError("local_folder", f"{name} lives in your local skills folder; remove it there.")
        raise SkillInstallError("not_from_source", f"{name} was made on this computer; use Delete to remove it.")
    if expected_content_hash and loaded.content_hash != expected_content_hash:
        raise SkillInstallError("local_changed", f"The local copy of {name} changed; look at it again.")

    def connected(places: List[str]) -> SkillInstallError:
        return SkillInstallError("still_connected", connected_refusal(places, "uninstall"))
    if explicit and (places := still_connected(pathlib.Path(drive_root), name)):  # before anything changes
        raise connected(places)
    skill_dir = pathlib.Path(loaded.skill_dir)
    if loaded.location == "clawhub" and (skill_dir / ".clawhub.json").is_file():
        from ouroboros.marketplace.install import uninstall_skill

        result = uninstall_skill(pathlib.Path(drive_root), sanitized_name=name)  # its mark notes the starter list
        if not result.ok:
            raise SkillInstallError(result.code or "uninstall_failed", result.error)
        return {"ok": True, "name": name, "source": "clawhub"}
    from ouroboros.extension_loader import unload_extension
    from ouroboros.skill_starter import withdraw_before_uninstall

    removed = removed_identity(pathlib.Path(drive_root), name, skill_dir, loaded.location)
    starter_scope = withdraw_before_uninstall(pathlib.Path(drive_root), name, removed)
    if starter_scope is None:  # no file goes before a known, durable decision
        raise SkillInstallError("uninstall_failed", f"{name} was not removed: the setup's choice of it could not be "
                                                    "withdrawn first. Try again.", 500)
    unload_extension(name)  # an explicit owner removal keeps ordinary cancellation
    # Nothing seeds built-ins at startup, so a removed one stays removed. Work of the skill the unload could not end may
    # still connect it: it ends before this last look, or finds the files gone.
    with connections_held(pathlib.Path(drive_root), name) as places:
        if not (explicit and places):
            shutil.rmtree(skill_dir)
    if explicit and places:
        reconcile_after_aborted_change(drive_root, name)  # only now: loading may take the lock that just went
        raise connected(places)
    discard_update_snapshot(pathlib.Path(drive_root), name)
    (skill_state_dir_path(pathlib.Path(drive_root), name) / DEPS_STATE_FILENAME).unlink(missing_ok=True)
    source = str(((record or {}).get("source") or {}).get("id") or loaded.location)
    clear_install_record(pathlib.Path(drive_root), name)
    # The durable mark first, then the starter list's and the cards' note: newer than a Reset's unsettled choice.
    write_uninstall_tombstone(pathlib.Path(drive_root), name, source=source, removed=removed, bucket=loaded.location,
                              starter_scope=starter_scope)
    return {"ok": True, "name": name, "source": source}


__all__ = [
    "BUCKETS", "SkillInstallError", "accept_and_turn_on", "install_item", "plan_install", "run_in_lane",
    "settle_before_replacement", "start_review", "uninstall_installed", "update_installed",
]
