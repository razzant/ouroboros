"""Uninstall tombstones for per-skill owner state (CPL4-C11, owner batch 3A).

Uninstalling a skill removes its payload but its ``state/skills/<name>/``
directory used to outlive it forever (only ``deps.json`` was cleared). The
hub uninstall paths now write an ``uninstalled.json`` tombstone, and the
startup sweep clears the dead state BY that mark — keeping ``grants.json``
(granted keys are OWNER authority, preserved across reinstall), the
``ouroboroshub.json`` publication receipt (the owner's local submission
history, not payload state) and the tombstone itself. A reinstall self-heals:
the sweep sees a live payload and retires the tombstone instead of sweeping.
A skill listed in ``SKILL_OUTSIDE_SETTINGS`` may have connected itself to another
program whose settings run a script from that directory (``still_connected``): its
explicit uninstall is refused until the entry is out, the sweep keeps the directory
while one stands, and a Reset waits for it too (``outside_connections_held``). Each
looks and removes while the skill's own changes are held off (``connections_held``),
so a setup still running, even its first one, ends before or finds no skill.

Explicit local deletion also lives here. Unlike marketplace uninstall, it
removes the entire state directory under the owner's specific delete action.
``removal_action`` is the one rule both removers admit by; the listing serializes it
as ``removal`` and the Skills card renders exactly that, never its own derivation.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import shutil
import sqlite3
import stat
from datetime import datetime
from typing import Any, Dict, Iterator, Optional, Tuple

from ouroboros.contracts.schema_versions import with_schema_version
from ouroboros.contracts.skill_payload_policy import (
    CONNECTION_COPIES, CONNECTION_LOCK, CONNECTION_RECORD, SKILL_OUTSIDE_SETTINGS, json_strings, names_folder,
    operator_home, reads_argv, skill_state_dir_path,
)
from ouroboros.marketplace.provenance import PUBLICATION_FILENAME
from ouroboros.utils import atomic_write_json, read_json_dict, utc_now_iso

log = logging.getLogger(__name__)

UNINSTALL_TOMBSTONE_FILENAME = "uninstalled.json"
_CONNECTION_WAIT_SEC = 5.0  # a change of a skill's connections takes milliseconds
_PLAIN_MAX_BYTES = 1 << 22  # a larger file is not read: it counts as one that could not be checked
# Owner facts survive the sweep: grants are the owner's durable key/permission
# decisions (batch №8 3A), and the publication receipt is local submission
# history that a later reinstall still shows (#1314) — neither is payload state.
# The lock file stays too, with the journal SQLite keeps beside it while the sweep itself holds it: a change still
# waiting on a deleted one would no longer exclude the next.
_SWEEP_KEEP = frozenset({UNINSTALL_TOMBSTONE_FILENAME, "grants.json", PUBLICATION_FILENAME, CONNECTION_LOCK,
                         f"{CONNECTION_LOCK}-journal"})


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
    if places := still_connected(drive, loaded.name):  # before anything changes, as every person's removal asks
        return refuse(connected_refusal(places, "delete"), 409, code="still_connected")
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
        with connections_held(drive, loaded.name) as places:  # the last look, after the unload and never across it
            if not places:
                shutil.rmtree(payload_dir)
        if not places:
            end_receipt(drive, loaded.name)  # the installation ended: a later folder of this name starts unconfirmed
            had_state = state_dir.exists()
            if had_state:
                shutil.rmtree(state_dir)
            deleted_state = had_state and not state_dir.exists()
    if places:  # a setup still running at the first look ended since: the skill stays, and is loaded again
        reconcile_after_aborted_change(drive, loaded.name)  # only now: loading may take the lock that just went
        return refuse(f"{connected_refusal(places, 'delete')} Its sign-ins were already forgotten.", 409,
                      code="still_connected")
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


def reconcile_after_aborted_change(drive_root: pathlib.Path, name: str, *, retry_load_error: bool = False) -> None:
    """Reconcile an extension unloaded for a change that did not happen (a removal the last look refused, a landing
    undone) against the owner's current choice and live calls; a failure is logged and never replaces the error.
    It lives here, where the registry remover, Delete and the installer all reach it, so neither this module nor the
    registry adapter imports the install orchestration (``skill_source_install``). A rollback may retry the
    restored copy once: a layout-only replacement's load error can match its content hash and installed path."""
    try:
        from ouroboros.config import load_settings
        from ouroboros.extension_loader import reconcile_extension

        reconcile_extension(name, pathlib.Path(drive_root), load_settings, retry_load_error=retry_load_error)
    except Exception:
        log.warning("%s was unloaded for a change that did not happen and still needs reconciliation", name,
                    exc_info=True)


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
    """The removed item's view, entry and bucket for this Reset, or for an ordinary native starter."""
    from ouroboros.skill_starter import read_marker

    try:
        reset_id, before_choice = (starter_scope if starter_scope is not None else
                                   (str(read_marker(drive_root).get("reset_id") or ""), False))
        named, key = removed_starter_view(removed)
        repo = repository_key((removed or {}).get("unproven"))
    except Exception:  # noqa: BLE001 — nothing of a Reset is known: the marker's own note still applies
        return {}
    entry = str((removed or {}).get("entry") or "")  # a registry slug is not its folder
    if not reset_id:
        if target := (removed or {}).get("native_target"):
            key, entry = "builtin", target
        if bucket != "native" or key != "builtin" or not entry:
            return {}
    return {"reset_id": reset_id, **({"item": named} if named else {}), **({"key": key} if key else {}),
            **({"repo": repo} if repo else {}), **({"entry": entry} if entry else {}),
            **({"bucket": bucket} if bucket else {}),
            **({"before_choice": True} if before_choice else {})}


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
    """Whether the uninstall mark for this entry withdraws the starter choice. Outside Reset only a built-in's own
    ordinary removal counts. Under Reset it is the same item or that folder from the same repository in another view. A Hub, Git
    or built-in entry is its folder; a registry slug may not be, and then this says nothing. Where the source is
    known on both sides (``key``, the mark's) only the same source's same entry matches (a registry's same slug, never
    another slug that only shares the folder name); a differing source is a namesake and says nothing. A mark or a
    choice without a key keeps the item's match. A mark a reinstall retired, one of another
    Reset, or an unreadable one says nothing. A mark predating a later explicit choice does not bind that choice."""
    from ouroboros.skill_sources import BUILTIN_ID

    source_id, _, entry = item_id.partition("/")
    try:
        path = skill_state_dir_path(pathlib.Path(drive_root), entry) / UNINSTALL_TOMBSTONE_FILENAME
        mark = json.loads(path.read_text(encoding="utf-8"))
        fact = mark.get("starter")
        if not reset_id:
            exact = (isinstance(fact, dict) and fact.get("reset_id") == "" and fact.get("bucket") == "native"
                     and fact.get("key") == "builtin" and _fact_entry(fact) == entry)
            return (key == "builtin" and (exact or fact is None and mark.get("source") in ("builtin", source_id))
                    and not os.path.lexists(pathlib.Path(drive_root) / "skills" / "native" / entry))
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


def _place(path: pathlib.Path) -> str:
    home = operator_home()
    return f"~/{path.relative_to(home).as_posix()}" if path.is_relative_to(home) else str(path)


def _linked(path: pathlib.Path) -> bool:
    """A symlink, or on Windows a junction or another name-surrogate reparse point, which ``is_symlink`` misses."""
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_reparse_tag", 0) & 0x20000000)


def _behind_link(state_dir: pathlib.Path) -> bool:
    """Whether ``state/``, ``state/skills/`` or this skill's folder there is a link or junction: what stands behind one
    may be somebody's own folder, so no record is read, no lock made and nothing cleared through it."""
    return any(_linked(part) for part in (state_dir.parent.parent, state_dir.parent, state_dir))


def _plain_bytes(path: pathlib.Path, top: pathlib.Path) -> bytes:
    """The bytes of a plain file reached from ``top`` down through no link or junction (each part looked at only after
    the one above it), opened without following one or waiting on a pipe; anything else is an OSError that says why."""
    if any(_linked(part) for part in reversed((path, *path.parents)) if part.is_relative_to(top)):
        raise OSError("behind a link")
    flags = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    with open(path, "rb", opener=lambda name, mode: os.open(name, mode | flags)) as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise OSError("not a plain file")
        data = handle.read(_PLAIN_MAX_BYTES + 1)
    if len(data) > _PLAIN_MAX_BYTES:
        raise OSError("too large")
    return data


def still_connected(drive_root: pathlib.Path, name: str) -> list:
    """Other programs' settings that still name a script in this skill's state directory, whoever changed the entry
    since and whatever payload has the skill's name now. Only the files ``SKILL_OUTSIDE_SETTINGS`` lists for that name
    are opened, to read; the removal of any other skill reads nobody's settings. A missing file names nothing. One that
    cannot be checked (behind a link or junction, which the skill never writes through; unreadable; not a plain file;
    not JSON, with no such name to see in its text) may still name one: it counts, and says why, when this folder's
    record names it or cannot be read itself. With no such record (a namesake's own is none) it is as likely a person's
    file the skill never wrote. The record is only that hint: it adds no file to open, and a lost, stale or copied one
    hides no entry that stands. A listed file it says got our entry under another home counts unopened, until Ouroboros
    runs with that home again: there it is checked like any other, and ``disable`` takes its row out."""
    def ours(value: object, file: object) -> bool:  # a path in this folder, read as ``file`` runs it (``names_folder``)
        return any(names_folder(value, folder, argv=reads_argv(file)) for folder in folders)

    state_dir = skill_state_dir_path(pathlib.Path(drive_root), name)
    home, record = operator_home(), state_dir / CONNECTION_RECORD
    listed = SKILL_OUTSIDE_SETTINGS.get(state_dir.name, {})
    known = {home / file for files in listed.values() for file in files}
    if not known:
        return []
    folders = {str(state_dir.absolute()), str(state_dir.resolve())}  # through a link left in its place, and behind it
    wrote, found = set(), []
    try:
        saved = json.loads(_plain_bytes(record, state_dir.parent.parent))  # from ``state/`` down, through no link
        told = saved.get("state") if isinstance(saved, dict) else None
        if isinstance(told, str) and os.path.realpath(told) == os.path.realpath(state_dir):  # else another folder's
            folders.add(told)
            rows = [(target, pathlib.Path(row["file"]), ours(row["value"], row["file"]))
                    for target, own in saved["registrations"].items() for row in own]
            wrote = {file for _target, file, _entry in rows}
            found = sorted({f"{file} (written under another home: start Ouroboros with {base} as its home first)"
                            for target, file, entry in rows if entry and file.is_absolute()
                            for tail in listed.get(target, ()) for base in file.parents
                            if base != home and base / tail == file})
    except (FileNotFoundError, NotADirectoryError):
        pass  # nothing recorded: only an entry that is seen counts
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        wrote = known  # something was recorded, and nobody can say what
    for path in sorted(known):
        why, settings = "", None
        try:
            raw = _plain_bytes(path, home)
            settings = json_strings(raw.decode("utf-8", "replace"))  # an entry is seen in a file no longer JSON too
            settings = json.loads(raw.strip() or b"{}")
        except (FileNotFoundError, NotADirectoryError):
            continue  # that program has no such settings any more
        except OSError as exc:
            why = exc.strerror or exc
        except (ValueError, RecursionError):
            why = "not JSON"
        if ours(settings, path):
            found.append(_place(path))
        elif why and path in wrote:
            found.append(f"{_place(path)} (could not be checked: {why})")
    return found


def connected_refusal(places: list, removal: str) -> str:
    """Why a person's ``uninstall`` or ``delete`` of a skill did not happen while another program's settings may still
    run it (``still_connected``), and what to do first: the words of every removal path."""
    done = "deleted" if removal == "delete" else "uninstalled"
    return (f"It was not {done}, because another program may still run it: {', '.join(places)}. Ask Ouroboros to "
            f"disconnect it (the skill must be on), or delete its entry there, then {removal} it again.")


@contextlib.contextmanager
def connections_held(drive_root: pathlib.Path, name: str) -> Iterator[list]:
    """``still_connected``, with the connecting skill's own changes waited out and held off until the block ends: the
    exclusive SQLite lock each of them takes, which the system frees when its holder dies. It is made here when none
    ever ran, so the first one is held off too; any other skill gets no lock. One still held after the wait, or that
    cannot be opened, counts as a connection. A link, or anything else that is no lock file, is never followed and holds
    nothing: the skill can change nothing by it either. Through a linked folder (``_behind_link``) none is made or
    taken, and only an entry counts. Never held across an unload or a load: loading the skill may take it."""
    state_dir = skill_state_dir_path(pathlib.Path(drive_root), name)
    places: list = []
    with contextlib.ExitStack() as held:
        if state_dir.name in SKILL_OUTSIDE_SETTINGS:
            path = state_dir / CONNECTION_LOCK
            try:
                linked = _behind_link(state_dir)
                if not linked:
                    state_dir.mkdir(parents=True, exist_ok=True)
                if not linked and (not os.path.lexists(path) or stat.S_ISREG(path.lstat().st_mode)):
                    lock = sqlite3.connect(path, timeout=_CONNECTION_WAIT_SEC, isolation_level=None)
                    held.callback(lock.close)
                    lock.execute("BEGIN EXCLUSIVE")
            except (OSError, sqlite3.OperationalError):
                log.warning("the connections of %s cannot be held still", name, exc_info=True)
                places = [f"{_place(path)} (held by a change that is still running, or unusable)"]
            except sqlite3.DatabaseError:
                log.warning("the connection lock of %s is no lock file", name, exc_info=True)
            places = places or still_connected(drive_root, name)
        yield places


@contextlib.contextmanager
def outside_connections_held(drive_root: pathlib.Path) -> Iterator[list]:
    """For a Reset, which clears every skill's state directory: ``(skill, place)`` for each place ``connections_held``
    finds of a listed skill that keeps its record, its scripts or its lock there, with every such lock held until the
    block ends. Behind a linked folder nobody looks for those three, and an entry still counts: a Reset takes the link
    such an entry may run through."""
    skills = pathlib.Path(drive_root) / "state" / "skills"
    marks = (CONNECTION_RECORD, CONNECTION_COPIES, CONNECTION_LOCK)
    with contextlib.ExitStack() as held:
        yield [(name, place) for name in sorted(SKILL_OUTSIDE_SETTINGS)
               if _behind_link(skills / name) or any(os.path.lexists(skills / name / mark) for mark in marks)
               for place in held.enter_context(connections_held(drive_root, name))]


def sweep_uninstalled_skill_state(drive_root: pathlib.Path) -> Dict[str, Any]:
    """Clear owner state of tombstoned skills; self-heal reinstalled ones.

    Fail-closed per entry: anything that cannot be removed is kept and
    reported, never half-guessed. A state dir WITHOUT a tombstone is never
    touched — the mark is the only authority to sweep by. A marked one that is a
    link is ``held``, and nothing behind it listed or removed; behind a linked
    ``state/`` or ``state/skills/`` nothing is even looked for. ``held`` too is one
    another program still runs a script from, or may (``connections_held``): without
    it that program would fail, or start it again and again. Every start asks anew.
    """
    from ouroboros.skill_loader import find_skill

    report: Dict[str, Any] = {"swept": [], "restored": [], "held": [], "errors": []}
    state_root = pathlib.Path(drive_root) / "state" / "skills"
    if _linked(state_root.parent) or _linked(state_root):
        return report
    try:
        state_dirs = sorted(p for p in state_root.iterdir() if p.is_dir())
    except OSError:
        return report
    for state_dir in state_dirs:
        tombstone = state_dir / UNINSTALL_TOMBSTONE_FILENAME
        if not tombstone.exists():
            continue
        name = state_dir.name
        if _linked(state_dir):
            report["held"].append(name)  # what stands behind the link may be somebody's own folder
            continue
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
        if all(entry.name in _SWEEP_KEEP for entry in state_dir.iterdir()):
            continue  # cleared before: its mark, which stays, opens nobody's settings at every start
        with connections_held(drive_root, name) as places:  # a setup that began before the removal may still end
            if places:
                report["held"].append(name)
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
    "connected_refusal",
    "connections_held",
    "delete_local_skill",
    "outside_connections_held",
    "reconcile_after_aborted_change",
    "removal_action",
    "removed_identity",
    "removed_starter_view",
    "repository_key",
    "starter_folder_uninstall_code",
    "starter_uninstall_recorded",
    "still_connected",
    "sweep_uninstalled_skill_state",
    "write_uninstall_tombstone",
]
