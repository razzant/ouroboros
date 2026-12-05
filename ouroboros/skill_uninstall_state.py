"""Uninstall tombstones for per-skill owner state (CPL4-C11, owner batch 3A).

Uninstalling a skill removes its payload but its ``state/skills/<name>/``
directory used to outlive it forever (only ``deps.json`` was cleared). The
hub uninstall paths now write an ``uninstalled.json`` tombstone, and the
startup sweep clears the dead state BY that mark — keeping ``grants.json``
(granted keys are OWNER authority, preserved across reinstall), the
``ouroboroshub.json`` publication receipt (the owner's local submission
history, not payload state) and the tombstone itself. A reinstall self-heals:
the sweep sees a live payload and retires the tombstone instead of sweeping.

Explicit local deletion also lives here. Unlike marketplace uninstall, it
removes the entire state directory under the owner's specific delete action.
``removal_action`` is the one rule both removers admit by; the listing serializes it
as ``removal`` and the Skills card renders exactly that, never its own derivation.
"""

from __future__ import annotations

import contextlib
import json
import logging
import pathlib
import shutil
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

from ouroboros.contracts.schema_versions import with_schema_version
from ouroboros.contracts.skill_payload_policy import skill_state_dir_path
from ouroboros.marketplace.provenance import PUBLICATION_FILENAME
from ouroboros.utils import atomic_write_json, read_json_dict, utc_now_iso

log = logging.getLogger(__name__)

UNINSTALL_TOMBSTONE_FILENAME = "uninstalled.json"
# Owner facts survive the sweep: grants are the owner's durable key/permission
# decisions (batch №8 3A), and the publication receipt is local submission
# history that a later reinstall still shows (#1314) — neither is payload state.
_SWEEP_KEEP = frozenset({UNINSTALL_TOMBSTONE_FILENAME, "grants.json", PUBLICATION_FILENAME})


def removal_action(loaded: Any, record: Any) -> str:
    """Which removal the host offers one installed skill: ``uninstall`` (``uninstall_installed``:
    installed from a source, or bundled, with or without an install record), ``delete``
    (``delete_local_skill``: made on this computer under ``skills/external/``) or ``""`` (a name
    collision, the owner's own skills folder, or a sourced payload that lost its record)."""
    if loaded is None or getattr(loaded, "identity_collision", False):
        return ""
    location = str(getattr(loaded, "location", "") or "")
    if location == "user_repo":
        return ""
    if location == "external" and record is None:
        return "delete" if str(getattr(loaded, "source", "") or "") in {"self_authored", "external"} else ""
    return "uninstall"


@contextlib.contextmanager
def _own_sign_ins(name: str, services: Any, drive: pathlib.Path):
    """Hold every sign-in lock of one skill across its explicit deletion, in the writers' order (``service_sign_in``: each service's
    pending lock, then its saved accounts', the clients' last), each taken once and never waited for: a lock a sign-in step holds is a
    ``SignInRequired`` (``sign_in_busy``) before anything changes. Its begin, complete, token and handover then wait the deletion out
    and find no skill. Yields ``(forget, left)``: ``forget()`` removes the skill's account and pending files and its own handover
    client rows and raises on any failure; once the block ends ``left`` names the folders that kept other content. Emptied folders
    go by ``rmdir``; nothing else is deleted."""
    import errno

    from ouroboros import oauth_engine, service_sign_in as sign_in
    from ouroboros.service_sign_in_declaration import _ID

    files: list = []
    left: list = []
    with sign_in.at_data_dir(drive), contextlib.ExitStack() as held:
        if sign_in.canonical_skill_name(name) != name:  # no sign-in exists under another name
            yield (lambda: None), left
            return
        folder = sign_in._grant(name, "x", "pending").path.parent.parent  # this skill's grants, no other skill's
        if folder.is_symlink() or any((folder / str(service)).is_symlink() for service in services):  # never follow a link out of the grants
            raise oauth_engine.SignInRequired("sign_in_storage_unavailable", "a sign-in folder is a link; nothing was deleted")
        found = [path.name for path in folder.iterdir() if path.is_dir() and not path.is_symlink() and _ID.fullmatch(path.name)] if folder.is_dir() else []
        for service in sorted({*services, *found}):
            pending = sign_in._grant(name, service, "pending")
            held.enter_context(oauth_engine.lock_all([pending]))
            accounts = [sign_in._grant(name, service, path.stem) for path in sign_in._account_files(name, service)]  # none can appear now
            held.enter_context(oauth_engine.lock_all(accounts))
            files += [*(grant.path for grant in accounts), pending.path]
        registry = sign_in._clients_file()
        if registry.path.is_file() or files:  # a first registration may be writing before the file exists; no empty registry is written
            held.enter_context(oauth_engine.lock_all([registry]))

        def forget() -> None:
            for path in files:
                path.unlink(missing_ok=True)
            rows = sign_in.clients() if registry.path.is_file() else []
            kept = [row for row in rows if row.get("source") != f"handover:{name}"]
            if len(kept) != len(rows):
                oauth_engine._save_sign_in(registry, {"clients": kept})

        yield forget, left
    for path in [*sorted({file.parent for file in files}), folder]:
        try:
            path.rmdir()
        except FileNotFoundError:
            pass
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise
            left.append(f"{path.parent.name}/{path.name}" if path != folder else path.name)


def delete_local_skill(
    drive_root: pathlib.Path, loaded: Any, *, payload_root: str = "", repo_path: str = "",
) -> Dict[str, Any]:
    """Delete the exact local external payload after host action admission; the path, symlink
    and same-name checks are rmtree safety, not eligibility (``removal_action`` is)."""
    from ouroboros import extension_loader
    from ouroboros.extension_registry_state import _lifecycle_lock_for
    from ouroboros.skill_install_record import read_install_record
    from ouroboros.skill_loader import discover_skills

    def refuse(error: str, status: int = 403, **facts: Any) -> Dict[str, Any]:
        return {"ok": False, "error": error, "status_code": status, **facts}

    from ouroboros.deployment_extensions import change_refusal

    if managed := change_refusal(loaded.name, "delete"):  # before any unload or file change
        return refuse(managed, code="managed_by_deployment")
    requested_root = payload_root or f"skills/external/{loaded.name}"
    parts = pathlib.PurePosixPath(requested_root).parts
    if len(parts) != 3 or parts[:2] != ("skills", "external"):
        return refuse("local skill delete requires payload_root=skills/external/<name>")
    drive = pathlib.Path(drive_root).absolute()
    skills_root = drive / "skills"
    external_root = skills_root / "external"
    payload_dir = external_root / parts[2]
    if any(path.is_symlink() for path in (skills_root, external_root, payload_dir)):
        return refuse("local skill delete refuses symlinked data/skills/external payloads")
    if pathlib.Path(loaded.skill_dir).absolute() != payload_dir:
        return refuse("selected skill payload does not match the requested delete path", 409)
    skills = discover_skills(drive, repo_path=repo_path)
    if getattr(loaded, "identity_collision", False) or any(
            item.name == loaded.name and pathlib.Path(item.skill_dir).absolute() != payload_dir for item in skills):
        return refuse("refusing to delete while another skill uses the same sanitized name; rename one first", 409)
    if removal_action(loaded, read_install_record(drive, loaded.name)) != "delete":
        return refuse("local skill delete is limited to self-authored/external skills")
    state_root = (drive / "state" / "skills").absolute()
    state_dir = state_root / loaded.name
    if state_root.is_symlink() or state_dir.is_symlink() or not state_dir.is_relative_to(state_root):
        return refuse(f"refusing to delete unsafe state path for {loaded.name!r}", 500)
    from ouroboros import oauth_engine
    from ouroboros.service_sign_in_declaration import declared
    from ouroboros.skill_grant_follow import end_receipt

    with _lifecycle_lock_for(loaded.name), contextlib.ExitStack() as owned:
        try:  # every sign-in lock of this skill, taken before anything changes and held to the end
            forget, left = owned.enter_context(_own_sign_ins(loaded.name, declared(loaded), drive))
        except oauth_engine.SignInRequired as exc:
            return refuse(f"a sign-in step of {loaded.name!r} holds its lock, or its sign-ins cannot be read ({exc.reason}); "
                          "nothing was deleted; try again", 409)
        try:  # before any file of the skill: a failure leaves it installed, to delete again
            forget()  # explicit deletion forgets its sign-ins; uninstall keeps them, as it keeps grants
        except Exception as exc:
            return refuse(f"the sign-ins of {loaded.name!r} could not all be forgotten ({type(exc).__name__}); some may already be gone, "
                          "the skill itself was not deleted; delete it again to finish", 500)
        extension_loader.unload_extension(loaded.name)
        shutil.rmtree(payload_dir)
        end_receipt(drive, loaded.name)  # the installation ended: a later folder of this name starts unconfirmed
        had_state = state_dir.exists()
        if had_state:
            shutil.rmtree(state_dir)
        deleted_state = had_state and not state_dir.exists()
    from ouroboros.extension_reconcile_queue import announce_extension_state_change
    announce_extension_state_change(drive, loaded.name, reason="deleted")
    if payload_dir.exists() or state_dir.exists():
        return refuse(f"failed to fully delete local skill {loaded.name!r}", 500)
    return {
        "ok": True, "skill": loaded.name, "source": loaded.source,
        "content_hash": loaded.content_hash, "deleted_payload_root": requested_root,
        "deleted_state": deleted_state, "extension_action": "extension_unloaded",
        "extension_reason": "deleted", **({"sign_ins_left": left} if left else {}),
    }


def write_uninstall_tombstone(drive_root: pathlib.Path, name: str, *, source: str,
                              removed: Optional[Dict[str, Any]] = None, bucket: str = "",
                              starter_scope: Optional[tuple[str, bool]] = None) -> None:
    """Record confirmed payload removal, then let the starter list and its cards note it. ``starter_scope`` is the
    Reset and timing read before removal, not a choice to resample afterwards. The mark names the removed item's
    source and entry when known, and its folder's bucket. Never raises."""
    from ouroboros.skill_grant_follow import end_receipt
    from ouroboros.skill_loader import SKILL_OWNER_STATE_SCHEMA_VERSION, skill_state_dir
    from ouroboros.skill_starter import after_owner_uninstall

    try:
        end_receipt(drive_root, name)  # the payload is gone: a reinstall starts unconfirmed
        starter = _starter_fact(pathlib.Path(drive_root), removed, bucket, starter_scope=starter_scope)
        atomic_write_json(
            skill_state_dir(pathlib.Path(drive_root), name) / UNINSTALL_TOMBSTONE_FILENAME,
            with_schema_version(
                {"uninstalled_at": utc_now_iso(), "source": str(source or ""),
                 **({"starter": starter} if starter else {})},
                SKILL_OWNER_STATE_SCHEMA_VERSION,
            ),
        )
        from ouroboros.maintenance_retirement import artifact_changed
        artifact_changed(drive_root, immediate=True)
    except Exception:
        log.debug("uninstall tombstone write failed for %s", name, exc_info=True)
    after_owner_uninstall(pathlib.Path(drive_root), name, removed, bucket=bucket, starter_scope=starter_scope)


_UNRECORDED = {"clawhub": ("registry", ".clawhub.json"), "ouroboroshub": ("hub", ".ouroboroshub.json")}


def removed_identity(drive_root: pathlib.Path, name: str, skill_dir: pathlib.Path, bucket: str) -> Dict[str, Any]:
    """What names the copy an owner uninstall is about to remove, read once, before any file or provenance goes: its
    install record (a registry conversion names the registry configured at conversion, so it is not one), else a
    starter publication's own journal while this folder is still exactly the one it published, else its payload
    sidecar: the entry, and a Hub one's repository address. The source is the original one the catalog reads
    (``_record_source_fields``/``_record_key``: the branch a Hub sidecar named, the registry a provenance or that
    journal recorded). Where the key stays unknown the copy names no source: ``unproven`` keeps its kind and recorded
    repository address, and only choices that may be that copy are deferred to the owner's own install; today's
    default is never guessed. ``{}`` names nothing."""
    from ouroboros.skill_install_record import published_starter_claim, read_install_record
    from ouroboros.skill_source_catalog import _record_key, _record_source_fields
    from ouroboros.skill_sources import repo_from_catalog_url

    held, claim, sidecar = read_install_record(drive_root, name) or {}, {}, {}
    record = held
    if not held or held.get("converted_from") == ".clawhub.json":
        claim = published_starter_claim(drive_root, skill_dir) or {}
        record = claim.get("record") or {}
    if not record and bucket in _UNRECORDED:
        kind, filename = _UNRECORDED[bucket]
        sidecar = read_json_dict(skill_dir / filename) or {}
        fallback = name if kind == "hub" else held.get("entry")  # a registry slug is no folder
        record = {"source": {"kind": kind}, "entry": str(sidecar.get("slug") or "").strip() or str(fallback or "")}
    if not record and not held and bucket == "native":
        target = pathlib.Path(drive_root).absolute() / "skills" / "native" / name
        with contextlib.suppress(OSError):  # one physical folder, by the loader's canonical path or a root alias
            if skill_dir.samefile(target) and not any(  # never a link standing in the skills tree for it
                    path.is_symlink() for path in (target, target.parent, target.parent.parent)):
                return {"native_target": name}  # addresses a withdrawal; proves no install record or source
    source = record.get("source")
    if not isinstance(source, dict) or not source:
        return dict(record)
    url, journaled = "", claim.get("provenance")
    try:
        if source.get("kind") == "registry" and not source.get("url") and isinstance(journaled, dict):
            url = str(journaled.get("registry_url") or "").strip()
        elif source.get("kind") == "hub" and sidecar:  # no record: it names the repository even without a branch
            url = repo_from_catalog_url(str(sidecar.get("catalog_url") or ""))[0]
        source = {**source, "url": url} if url else source
        fields = _record_source_fields({**record, "source": source}, skill_dir, local_name=name, drive_root=drive_root)
        key = _record_key(record, fields)
    except Exception:  # noqa: BLE001 — an unreadable address names no source and stops no uninstall
        fields, key = {}, None
    if key:
        return {**record, "source": fields}
    entry, url = str(record.get("entry") or ""), fields.get("url")
    unproven = {"kind": str(source.get("kind") or ""), **({"url": url} if url else {})}
    return {"entry": entry, "unproven": unproven} if entry else {}


def removed_starter_view(removed: Optional[Dict[str, Any]]) -> Tuple[str, Optional[str]]:
    """The starter item a removed copy (``removed_identity``) names (``<source id>/<entry>``) and its source's view
    key (``source_key``: one for the Official and Community views of a repository), or ("", None)."""
    from ouroboros.skill_sources import source_key

    source = (removed or {}).get("source") or {}
    entry = (removed or {}).get("entry")
    if not isinstance(source, dict):
        return "", None
    return (f"{source['id']}/{entry}" if source.get("id") and entry else ""), source_key(source)


def repository_key(source: Any) -> Optional[str]:
    """The ``source_key`` of a Hub or Git source without its revision and folder: its kind and its address exactly as
    written (another spelling is another address there too); None for any other source."""
    from ouroboros.skill_sources import source_key

    if not isinstance(source, dict) or source.get("kind") not in ("hub", "git"):
        return None
    return source_key({"kind": source["kind"], "url": source.get("url")})


def _starter_fact(drive_root: pathlib.Path, removed: Optional[Dict[str, Any]], bucket: str = "", *,
                  starter_scope: Optional[tuple[str, bool]] = None) -> Dict[str, Any]:
    """The Reset this root is under, with the removed copy's item, view key and entry (or, unproven, its entry and
    repository address) and the removed folder's bucket; ``{}`` where no Reset governs."""
    from ouroboros.skill_starter import read_marker

    try:
        reset_id, before_choice = (starter_scope if starter_scope is not None else
                                   (str(read_marker(drive_root).get("reset_id") or ""), False))
        named, key = removed_starter_view(removed)
        repo = repository_key((removed or {}).get("unproven"))
    except Exception:  # noqa: BLE001 — nothing of a Reset is known: the marker's own note still applies
        return {}
    entry = str((removed or {}).get("entry") or "")  # a registry slug is not its folder
    return {"reset_id": reset_id, **({"item": named} if named else {}), **({"key": key} if key else {}),
            **({"repo": repo} if repo else {}), **({"entry": entry} if entry else {}),
            **({"bucket": bucket} if bucket else {}),
            **({"before_choice": True} if before_choice else {})} if reset_id else {}


def _fact_entry(fact: Dict[str, Any]) -> str:
    return str(fact.get("entry") or str(fact.get("item") or "").partition("/")[2])


def _predates_explicit_choice(drive_root: pathlib.Path, fact: Dict[str, Any], *, builtin_name: str = "") -> bool:
    """A proven earlier uninstall holds defaults but not the same Reset's later explicit choice."""
    if fact.get("before_choice") is not True:
        return False
    from ouroboros.skill_starter import reset_builtin_card_consented, strict_marker

    marker = strict_marker(drive_root) or {}
    reset_id = fact["reset_id"]
    return (marker.get("reset_id") == reset_id and marker.get("origin") == "onboarding"
            and (marker.get("reset_reselect") is True or
                 reset_builtin_card_consented(marker, builtin_name, reset_id)))


def starter_uninstall_recorded(drive_root: pathlib.Path, item_id: str, reset_id: str, key: Optional[str]) -> bool:
    """Whether the uninstall mark of the folder named by the item's entry says the owner uninstalled it under this
    Reset: the same item, or that folder from the same repository in another view. One read per target. A Hub, Git
    or built-in entry is its folder; a registry slug may not be, and then this says nothing. Where the source is
    known on both sides (``key``, the mark's) only the same source's same entry matches (a registry's same slug, never
    another slug that only shares the folder name); a differing source is a namesake and says nothing. A mark or a
    choice without a key keeps the item's match. A mark a reinstall retired, one of another
    Reset, or an unreadable one says nothing. A mark predating a later explicit choice does not bind that choice."""
    from ouroboros.skill_sources import BUILTIN_ID

    source_id, _, entry = item_id.partition("/")
    try:
        path = skill_state_dir_path(pathlib.Path(drive_root), entry) / UNINSTALL_TOMBSTONE_FILENAME
        fact = (json.loads(path.read_text(encoding="utf-8")) or {}).get("starter") if path.is_file() else None
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(fact, dict) or fact.get("reset_id") != reset_id:
        return False
    if _predates_explicit_choice(drive_root, fact, builtin_name=entry if source_id == BUILTIN_ID else ""):
        return False
    if key and fact.get("key"):  # both sources known: only the removed one's views of its entry, whatever the id
        return fact["key"] == key and _fact_entry(fact) == entry
    return fact.get("item") == item_id


def builtin_uninstalled_at(drive_root: pathlib.Path, name: str, reset_id: str) -> Optional[datetime]:
    """When the uninstall mark of folder ``name``, written only once its payload was gone, says the owner removed the
    built-in copy under this Reset: its bucket, and the item, key and entry where the removed record named them (that
    Reset then lands nothing there: ``starter_folder_uninstall_code``). None without that exact mark (none, another
    Reset's, another source's, an unread one): a missing folder or record proves nothing."""
    from ouroboros.skill_sources import BUILTIN_ID, source_key

    builtin_key = source_key({"kind": "builtin"})
    try:
        path = skill_state_dir_path(pathlib.Path(drive_root), name) / UNINSTALL_TOMBSTONE_FILENAME
        mark = json.loads(path.read_text(encoding="utf-8"))
        fact = mark.get("starter") or {}
        if not reset_id or fact.get("reset_id") != reset_id or fact.get("bucket") != "native" \
                or fact.get("item", f"{BUILTIN_ID}/{name}") != f"{BUILTIN_ID}/{name}" \
                or fact.get("key", builtin_key) != builtin_key or fact.get("entry", name) != name:
            return None
        if fact.get("before_choice") is True:  # not the removal of a card consented to at this Reset's Finish
            return None
        return datetime.fromisoformat(mark["uninstalled_at"])
    except Exception:  # noqa: BLE001
        return None


def starter_folder_uninstall_code(drive_root: pathlib.Path, bucket: str, name: str, reset_id: str,
                                  key: Optional[str] = None, entry: str = "", repo: Optional[str] = None) -> str:
    """The reason to skip this Reset's landing at its final folder, or ''. A different known source, repository
    address (``repository_key``) or entry is an unrelated choice. A matching entry without proof of its source waits
    for a manual install. Older records without an entry retain the bucket-and-folder rule; the absence of a matching
    mark says nothing."""
    try:
        path = skill_state_dir_path(pathlib.Path(drive_root), name) / UNINSTALL_TOMBSTONE_FILENAME
        fact = (json.loads(path.read_text(encoding="utf-8")) or {}).get("starter") if path.is_file() else None
    except Exception:  # noqa: BLE001
        return ""
    if (not (bucket and name and reset_id) or not isinstance(fact, dict)
            or fact.get("reset_id") != reset_id or fact.get("bucket") != bucket):
        return ""
    if _predates_explicit_choice(drive_root, fact, builtin_name=name if bucket == "native" else ""):
        return ""
    removed_key, removed_entry = fact.get("key"), _fact_entry(fact)
    if (key and removed_key and key != removed_key) or (repo and fact.get("repo") and repo != fact["repo"]):
        return ""
    if entry and removed_entry:
        if entry != removed_entry:
            return ""
        if not (key and removed_key):
            return "uninstall_source_unknown"
    return "owner_uninstalled"


def sweep_uninstalled_skill_state(drive_root: pathlib.Path) -> Dict[str, Any]:
    """Clear owner state of tombstoned skills; self-heal reinstalled ones.

    Fail-closed per entry: anything that cannot be removed is kept and
    reported, never half-guessed. A state dir WITHOUT a tombstone is never
    touched — the mark is the only authority to sweep by.
    """
    from ouroboros.skill_loader import find_skill

    report: Dict[str, Any] = {"swept": [], "restored": [], "errors": []}
    state_root = pathlib.Path(drive_root) / "state" / "skills"
    try:
        state_dirs = sorted(p for p in state_root.iterdir() if p.is_dir())
    except OSError:
        return report
    for state_dir in state_dirs:
        tombstone = state_dir / UNINSTALL_TOMBSTONE_FILENAME
        if not tombstone.exists():
            continue
        name = state_dir.name
        try:
            live = find_skill(pathlib.Path(drive_root), name) is not None
        except Exception:
            report["errors"].append({"skill": name, "error": "payload_probe_failed"})
            continue  # fail-closed: cannot prove the payload is gone
        if live:
            # Reinstalled since the tombstone landed: the mark is stale.
            try:
                tombstone.unlink()
                report["restored"].append(name)
            except OSError:
                report["errors"].append({"skill": name, "error": "tombstone_unlink_failed"})
            continue
        removed_any = False
        for entry in sorted(state_dir.iterdir()):
            if entry.name in _SWEEP_KEEP:
                continue
            try:
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
                removed_any = True
            except OSError:
                report["errors"].append({"skill": name, "entry": entry.name,
                                         "error": "remove_failed"})
        if removed_any:
            report["swept"].append(name)
    return report


__all__ = [
    "UNINSTALL_TOMBSTONE_FILENAME",
    "builtin_uninstalled_at",
    "delete_local_skill",
    "removal_action",
    "removed_identity",
    "removed_starter_view",
    "repository_key",
    "starter_folder_uninstall_code",
    "starter_uninstall_recorded",
    "sweep_uninstalled_skill_state",
    "write_uninstall_tombstone",
]
