"""Read one published workspace capture independently of the other files in its result bundle."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
import hashlib
import json
import re
import tempfile
import unicodedata
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath

from ouroboros.confined_files import confined_directory, lexical_relative, physical_path, relative_parts, root_spellings
from ouroboros.headless_status import ARTIFACT_READY_STATUSES, ARTIFACT_STATUS_FAILED, _FINAL_STATUSES
from ouroboros.workspace_file_outputs import UNAPPLIED_FILE_ARTIFACT, unapplied_file_artifacts


def _address(row):
    return str(row.get("relpath") or row.get("name") or Path(str(row.get("path") or "")).name)


_CAPTURE_FILES = {"workspace_patch_manifest", "workspace_patch", "workspace_file_outputs_manifest",
                  "workspace_file_outputs", "workspace_registered_output", UNAPPLIED_FILE_ARTIFACT}


def restored_store_spellings(root):
    """Boot/retirement may already have resolved the installation's configured directory."""
    from ouroboros.config import resolve_data_dir
    from ouroboros.launch_roots import same_location

    spellings = root_spellings(root)
    configured = resolve_data_dir().absolute()
    return (*spellings, configured) if configured not in spellings and same_location(spellings[0], configured) else spellings


def same_capture_workspace(expected, recorded):
    """Compare workspace identity only; the manifest's spelling never supplies an I/O root."""
    from ouroboros.workspace_copies import same_directory

    return bool(expected and Path(str(recorded or "")).is_absolute() and same_directory(expected, recorded))


def historical_capture_rows(store, rows, spellings=()):
    """Canonical history owns its recorded addresses, even for unmeasured or missing members."""
    return {rel: row for row in rows if isinstance(row, dict) and row.get("kind") == "workspace_capture_history"
            and (rel := lexical_relative(store, row.get("path"), spellings))}


def history_matches_bytes(row, observed):
    """Compare a reserved row with byte evidence, never repair or upgrade its identity by association."""
    return row.get("status") in (None, "ready") and all(row.get(key) == observed.get(key) for key in ("sha256", "size"))


def current_capture_rows(result):
    """Only the canonical row's exact ready publication can keep a capture kind through relocation."""
    if (result.get("artifact_status") in ARTIFACT_READY_STATUSES and not result.get("artifact_error")
            and not result.get("native_capture_pending") and _has_manifest(result.get("artifacts"))):
        return [row for row in result.get("artifacts", []) if isinstance(row, dict) and row.get("kind") in _CAPTURE_FILES]
    return []


def capture_reservations(store, result, spellings):
    """Index current and historical reservations once; alternate spellings need native evidence.

    When both spellings are absent and their directory's lookup is unknown, place beside the
    reservation. An observed independent spelling on a sensitive volume does not collide.
    """
    exact = historical_capture_rows(store, result.get("artifacts") or (), spellings)
    for row in current_capture_rows(result):
        if row.get("sha256") and (rel := lexical_relative(store, row.get("path"), spellings)):
            exact.setdefault(rel, row)
    if not exact:
        return lambda _rel: ("", None)
    folded = defaultdict(list)

    def key(path):
        return unicodedata.normalize("NFD", path).casefold()

    for address in exact:
        folded[key(address)].append(address)
    scope = store.relative_to(spellings[0]).parts
    def locate(relative):
        if relative in exact:
            return relative, exact[relative]
        for reserved in folded.get(key(relative), ()):
            if _possible_alias(spellings[0], scope, reserved.split("/"), relative.split("/")):
                return reserved, exact[reserved]
        return "", None
    return locate


def current_capture_matches(row, observed):
    return bool(row and row["kind"] != "workspace_capture_history" and observed.get("sha256")
                and history_matches_bytes(row, observed))


def relocated_capture_rows(result, source, rows, spellings):
    """Rebase child artifacts without selecting a capture. Placement may change, not capture identity or relpath."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.headless import _capture_history

    target = task_artifact_dir_path(spellings[0], source.name) if spellings else None
    kept = [({**row, "path": str(target / rel)} if target is not None and row.get("kind") == "workspace_capture_history"
             and (rel := lexical_relative(target, row.get("path"), spellings)) else row)
            for row in result.get("artifacts") or () if isinstance(row, dict)
            and not lexical_relative(source, row.get("path"), spellings)]
    current = current_capture_rows(result)
    if not current:
        return kept, _capture_history(rows) if any(row.get("kind") == "workspace_capture_history" for row in kept) else rows
    if target is None:
        raise ValueError("retirement of a current capture needs its canonical store address")
    copied = {lexical_relative(target, row.get("path"), spellings): row for row in rows}
    selected = set()
    for row in current:
        old = lexical_relative(source, row.get("path"), spellings)
        rel = old or lexical_relative(target, row.get("path"), spellings)
        copy = copied.get(rel) or {}
        kind = copy.get("kind")
        # A legacy output can still have its original registration kind in the child store.
        # Only the already-published address and exact measured bytes let it keep its capture role.
        registered = (row["kind"] == "workspace_registered_output" and row.get("sha256")
                      and kind and kind not in _CAPTURE_FILES | {"workspace_capture_history"})
        if ((kind == row["kind"] or registered)
                and copy.get("size") == row.get("size") and row.get("sha256") in (None, "", copy.get("sha256"))):
            copied[rel] = {**copy, "kind": row["kind"]}
            selected.add(rel)
        elif old:
            raise ValueError("retirement would lose a published capture address or its bytes")
    fresh = [row if rel in selected else _capture_history([row])[0] for rel, row in copied.items()]
    return kept, fresh


def keep_current_capture_on_repeat(root, current, incoming):
    """A late/repeated transfer adds history; a copy of the canonical publication keeps its role."""
    from ouroboros.headless import _capture_history

    spellings = restored_store_spellings(root)
    held = {physical_path(spellings, row.get("path")): row for row in current_capture_rows(current)}
    # A failure to copy onto a reserved name leaves the reference owed; it cannot re-label that name.
    return [held.get(physical_path(spellings, row.get("path"))) or _capture_history([row])[0] for row in incoming]


def _possible_alias(root, scope, old, new):
    """Only compare the two confined names, never scan the store for case or Unicode aliases."""
    def identity(held, name, directory):
        try:
            if directory:
                with held.child(name) as child:
                    return child.revision()[:2]
            return held.identity(name)
        except FileNotFoundError:
            return None

    prefix = scope
    for idx, (a, b) in enumerate(zip(old, new)):
        if a != b:
            try:
                with confined_directory(root, prefix) as held:
                    directory = idx < len(old) - 1
                    aa, bb = identity(held, a, directory), identity(held, b, directory)
                    if aa is not None or bb is not None:
                        if aa != bb:
                            return False
                    elif a.isascii() and b.isascii():
                        # The actual manifest's case variants can distinguish the two directories' lookup rules
                        # even when the patch bytes are gone. No probe file and no cross-directory inference.
                        witness = identity(held, "workspace_patch.json", False)
                        if witness and identity(held, "WORKSPACE_PATCH.JSON", False) != witness:
                            return False
            except FileNotFoundError:
                return True  # no historical directory to prove the alternative independent
        prefix = (*prefix, a)
    return True


# The fixed Git writer predating ready_{with,no}_changes always published both
# files, including SHA-256(empty). Copy-back can subsequently measure its manifest.
_FIXED_GIT_MANIFEST = {
    "schema_version", "created_at", "status", "workspace_root", "patch_name", "manifest_name",
    "patch_size", "sha256", "diffstat", "counts", "tracked_changed", "untracked_included",
    "untracked_excluded", "sensitive_blocked", "exclude_rules_version", "diagnostics", "errors",
}


def legacy_workspace_materials(root, base, workspace, result=None):
    """Address independently usable earlier generations; an empty/export-only or unfinished version proves no ownership."""
    spellings = restored_store_spellings(root)
    root, base = spellings[0], physical_path(spellings, base)
    parts = base.relative_to(root).parts
    copied = _copied_capture_store(base, result, spellings, require_copyback=True) if result else None
    if copied is not None:
        copied = physical_path(spellings, copied)
    with ExitStack() as held:
        try:
            store = held.enter_context(confined_directory(root, parts))
        except FileNotFoundError:
            return []
        rows = _historical_generation(store, base, (), workspace, spellings, copied)
        try:
            versions = held.enter_context(store.child("captures"))
        except FileNotFoundError:
            return rows
        for version, _ in sorted(versions.entries(include_links=True)):
            if re.fullmatch(r"[a-f0-9]{32}", version):
                with versions.child(version) as generation:
                    rows.extend(_historical_generation(generation, base, ("captures", version), workspace, spellings, copied))
    return rows


def _manifest_only_file_changes(manifest):
    """A Git writer needs no ZIP for a removal or a symlink; validate those recorded facts without opening paths."""
    from ouroboros.workspace_file_outputs import _validate_side

    changes = manifest.get("file_output_changes")
    if manifest.get("file_outputs") != [] or not isinstance(changes, list) or not changes:
        return False
    seen = set()
    try:
        for row in changes:
            path, before, after = row["path"], row["before"], row["after"]
            if not isinstance(path, str) or not relative_parts(path) or path in seen:
                return False
            _validate_side(before)
            _validate_side(after)
            if after is not None and after["kind"] != "symlink":
                return False
            seen.add(path)
    except (KeyError, TypeError, ValueError):
        return False
    return True


def _historical_generation(store, base, prefix, workspace, spellings, copied):
    try:
        handle, info = store.open_for_read("workspace_patch.json")
    except FileNotFoundError:
        return []
    with handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("legacy workspace capture could not be inspected")
    capture_status = manifest.get("status")
    failed = capture_status == ARTIFACT_STATUS_FAILED and bool(manifest.get("errors"))
    if (not (failed or capture_status in ARTIFACT_READY_STATUSES and not manifest.get("errors"))
            or not same_capture_workspace(workspace, manifest.get("workspace_root"))):
        return []

    def history(kind, relative, size, digest="", status="ready"):
        relative = (*prefix, *relative)
        return {"kind": "workspace_capture_history", "capture_kind": kind, "name": relative[-1],
                "path": str(base.joinpath(*relative)), "size": size, "sha256": digest,
                "measured": bool(digest), "immutable": bool(digest), "status": status,
                **({"relpath": "/".join(relative)} if len(relative) != 1 else {})}

    rows = [history("workspace_patch_manifest", ("workspace_patch.json",), info.st_size)]
    directory = manifest.get("capture_kind") == "directory_direct"
    if directory and (not (failed or capture_status == "ready") or manifest.get("apply_state") != "already_applied"):
        return []
    patch_size, digest = manifest.get("patch_size"), manifest.get("sha256")
    products = {}
    if not failed and not directory and manifest.get("patch_name", "workspace.patch") == "workspace.patch" and digest:
        products[("workspace.patch",)] = ("workspace_patch", patch_size, digest)
    parents = [place.joinpath(*prefix) for place in (base, copied) if place is not None]
    file_rows = manifest.get("registered_outputs" if directory else "file_outputs") or ()
    declared = set()
    for item in file_rows:
        if (not isinstance(item, dict) or item.get("status") not in (None, "ready")
                or len(names := relative_parts(item.get("name"))) != 1):
            continue
        name = names[0]
        if directory:
            kind, allowed = "workspace_registered_output", {name, f"registered_outputs/{name}"}
        else:
            kind = item.get("kind")
            if not name.endswith({"workspace_file_outputs": ".zip",
                                  "workspace_file_outputs_manifest": ".manifest.json"}.get(kind, "/")):
                continue
            allowed = {name}
        size, sha = item.get("size"), item.get("sha256")
        if type(size) is not int or size < 0 or not re.fullmatch(r"[a-f0-9]{64}", str(sha or "")):
            continue
        declared.add(kind)
        address = _store_address(parents, item.get("path"), spellings)
        if address in allowed and address != "workspace_patch.json":
            products[tuple(address.split("/"))] = (kind, size, sha)

    if not directory:
        # Read the recovery member beside this manifest, never its original path in the workspace.
        for item in unapplied_file_artifacts(manifest):
            relative = (item["name"],)
            if relative in products:
                raise ValueError(f"duplicate historical recovery member {item['name']!r}")
            products[relative] = (item["kind"], item["size"], item["sha256"])

    for relative, (kind, size, digest) in products.items():
        if type(size) is not int or size < 0 or not re.fullmatch(r"[a-f0-9]{64}", str(digest or "")):
            continue
        try:
            with (store.child(relative[0]) if len(relative) == 2 else nullcontext(store)) as folder:
                member, observed = folder.open_for_read(relative[-1])
                member.close()
        except FileNotFoundError:
            status = "missing"
        except OSError:
            status = "unavailable"  # an unreadable member does not hide the other older files
        else:
            status = "ready" if observed.st_size == size else "failed"
        rows.append(history(kind, relative, size, digest, status))
    # An own, complete manifest can prove a historical save even when its address spellings
    # no longer bind. In that case only the manifest itself is published as history, not its links.
    if directory:
        file_only = (bool(declared) and manifest.get("evidence_extent") == "registered_outputs_only"
                     and manifest.get("complete") is False and manifest.get("before") in ("unknown", "absent"))
    else:
        file_only = capture_status == "ready_with_changes" and patch_size == 0 and not digest and (
            declared == {"workspace_file_outputs", "workspace_file_outputs_manifest"} and bool(manifest.get("file_output_changes"))
            or type(patch_size) is int and _manifest_only_file_changes(manifest))
    return rows if (failed or len(rows) > 1 or file_only or not file_rows and (
        directory or capture_status == "ready_no_changes" and patch_size == 0)) else []


def rebuild_artifact_bundle(result):
    """Recompute from current artifact rows, including an independently failed memory export."""
    from ouroboros.outcomes import artifact_bundle_from_result

    return artifact_bundle_from_result({**result, "artifact_bundle": None})


def _has_manifest(rows):
    return any(isinstance(row, dict) and row.get("kind") == "workspace_patch_manifest" for row in rows or ())


def _replica_prefix(sha256):
    return f"captures/replica-{sha256}/" if re.fullmatch(r"[a-f0-9]{64}", str(sha256 or "")) else ""


def _replica_collides(destination, child, previous, rows, spellings, *, kinds=_CAPTURE_FILES):
    reserved = capture_reservations(destination, previous, spellings)
    try:
        return any(reserved(rel)[1] for row in rows if isinstance(row, dict)
                   and row.get("kind") in kinds and (rel := lexical_relative(child, row.get("path"), spellings)))
    except OSError:
        return True  # the passive reader cannot prove an independent address


def replica_manifest_retired(root, task_id, canonical, producer, replica, *, rows=None):
    """An ended replica whose manifest address the canonical row keeps as history is withdrawn, whatever that row holds now."""
    from ouroboros.artifacts import task_artifact_dir_path

    held = rows(canonical, root) if rows else canonical.get("artifacts") or ()
    if held is not None and not any(isinstance(row, dict) and row.get("kind") == "workspace_capture_history" for row in held):
        return False  # nothing kept as history; ``None`` (a view's rows ``TaskReads`` cannot read) proves nothing new
    spellings = restored_store_spellings(root)
    child = task_artifact_dir_path(physical_path(spellings, producer), task_id)
    current = None if held is None else rows(replica, producer) if rows else replica.get("artifacts") or ()
    return child.is_relative_to(spellings[0]) and (current is None or _replica_collides(
        child, child, {"artifacts": held}, current, spellings, kinds={"workspace_patch_manifest"}))


def read_replica(root, task_id, canonical, candidate, load, *, startup=False, rows=None):
    """Read the selected result once. Only a host-admitted store can supply its first current capture, and only a
    replica of the canonical row's own attempt (``replica_attempt_matches``, attempt 0 is never 1) may become current;
    other locations serve their historical status, a withdrawn ending (``replica_manifest_retired``) nothing."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.headless import _workspace_root_from_task, task_requires_workspace_capture
    from ouroboros.post_task_checkpoint import canonical_keeps_replica_ending, replica_attempt_matches
    from ouroboros.task_custody import copied_child_drive, own_child_drives

    admitted, status = None, canonical.get("artifact_status")
    initial = status in (None, "", "pending") and not canonical.get("artifact_finalized_at")
    adopted = (startup and status in {"pending", "finalizing"}
               and "result" in canonical and canonical.get("child_status") == canonical.get("status")
               and copied_child_drive(canonical))
    if (initial or adopted) and not (canonical.get("native_capture_pending") or canonical.get("artifact_error")):
        spellings = restored_store_spellings(root)
        selected = physical_path(spellings, candidate)
        if (initial or physical_path(spellings, adopted) == selected) and selected in own_child_drives(
                root, task_id, store_row=canonical, spellings=spellings):
            admitted = selected
    source = admitted or candidate
    replica = load(source, task_id) or {}
    if (isinstance(ending := replica.get("status"), str) and ending in _FINAL_STATUSES
            and replica_manifest_retired(root, task_id, canonical, source, replica, rows=rows)):
        return {}, None
    if (admitted is None or replica.get("task_id") != task_id or ending not in ("completed", "failed")
            or replica.get("artifact_status") not in ARTIFACT_READY_STATUSES or replica.get("native_capture_pending")
            or replica.get("artifact_error") or not replica_attempt_matches(canonical, replica)
            or canonical_keeps_replica_ending(canonical, replica) or not task_requires_workspace_capture({**replica, **canonical})):
        return replica, None
    if (expected := _workspace_root_from_task(canonical)) is not None and not same_capture_workspace(
            expected, _workspace_root_from_task(replica)):
        return replica, None
    held = rows(canonical, root) if rows else canonical.get("artifacts") or ()
    if held is None or ((not adopted or physical_path(spellings, adopted) != source)
                        and any(row.get("kind") in _CAPTURE_FILES for row in held if isinstance(row, dict))):
        return replica, None
    seen = rows(replica, source) if rows else replica.get("artifacts") or ()
    if not _has_manifest(seen) or (not startup and _replica_collides(
            task_artifact_dir_path(spellings[0], task_id), task_artifact_dir_path(source, task_id),
            {**canonical, "artifacts": held}, seen, spellings)):
        return replica, None  # boot can verify and copy a publication beside an occupied address
    return replica, admitted


def replica_files_for_copyback(root, task_id, replica, producer, previous):
    """Prepare precisely one producer's verified manifest, with members to be hash-checked by copyback.

    A partial copyback may have left a member at the exact canonical address. Keep its original
    identity either way: the copier's measured records, not a second ZIP scan, prove the transfer.
    """
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.headless import _workspace_root_from_task

    spellings = restored_store_spellings(root)
    canonical, child = (task_artifact_dir_path(drive, task_id) for drive in (spellings[0], producer))
    publication = capture_publication(root, task_id, replica, producer_drive=producer)

    def address(row):
        return lexical_relative(child, row.get("path"), spellings)

    # A historical direct writer used the actual registration, not a list of artifact kinds.
    # Offer those addresses as candidates: only dependencies of the verified manifest are read/staged.
    rows = [row for row in replica.get("artifacts") or [] if isinstance(row, dict)
            and row.get("kind") != "workspace_capture_history" and address(row)]
    staged = {}

    def read(row, *, manifest=False):
        relative = address(row)
        if (not relative or not row.get("sha256") or row.get("released") or row.get("release_pending")
                or row.get("release_unavailable") or row.get("copy_status") == "failed"):
            raise ValueError("workspace capture member has no exact producer identity")
        for base in (child, canonical):
            path = base / relative
            try:
                with confined_directory(spellings[0], path.parent.relative_to(spellings[0]).parts) as folder:
                    handle, info = folder.open_for_read(path.name)
                    with handle:
                        if info.st_size != row["size"]:
                            raise ValueError("workspace capture member size changed")
                        staged[relative] = {**row, "path": str(path), "immutable": True}
                        return handle.read() if manifest else None
            except FileNotFoundError:
                continue
        raise FileNotFoundError(f"published workspace capture member {relative!r} is absent")

    view, registered = {}, {}
    # This transaction is adopting one producer, not browsing the result's other stores.
    publication["stores"] = _store_spellings([child], spellings)
    checked_capture({**replica, "workspace_capture": publication, "artifact_bundle": {
        "status": replica["artifact_status"], "artifacts": [
            {**row, "status": "ready" if row.get("status") is None else row["status"]} for row in rows]}},
        lambda row: read(row, manifest=True), lambda row, _is_patch: read(row), view, registered_addresses=registered)
    if not same_capture_workspace(_workspace_root_from_task(replica), view.get("workspace_root")):
        raise ValueError("published workspace manifest names another workspace")
    members = set(registered.values())
    held = []
    for row in previous.get("artifacts") or ():
        kind = row.get("kind")
        relative = _store_address((canonical, child), row.get("path"), spellings)
        member = staged.get(relative) or {}
        if kind not in _CAPTURE_FILES:
            if (kind == "workspace_capture_history" or relative not in members or member.get("kind") != kind
                    or not history_matches_bytes(row, member)
                    or any(row.get(key) for key in ("released", "release_pending", "release_unavailable", "copy_status"))):
                held.append(row)
            continue
        verified_kind = "workspace_registered_output" if relative in members else member.get("kind")
        if verified_kind != kind or not history_matches_bytes(member, row):
            raise ValueError("previous copyback claims a different capture")
    for relative in members:
        staged[relative]["kind"] = "workspace_registered_output"
    rows = [staged.get(address(row), row) if row.get("kind") != "workspace_capture_history" else row
            for row in replica["artifacts"]]
    targets = {}
    reserved = capture_reservations(canonical, previous, spellings)
    if any(reserved(rel)[1] for rel in staged):
        if publication.get("fixed_git_workspace"):
            raise ValueError("the replica uses a legacy fixed-address Git capture; prior files remain available")
        prefix = _replica_prefix(staged[publication["manifest"]]["sha256"])
        staged = {prefix + relative: row for relative, row in staged.items()}
        targets = {row["path"]: relative for relative, row in staged.items()}
    return staged, rows, held, targets


def copy_replica_member(source, destination, row, reservation, releases):
    """A verified set has exactly one destination layout; no per-file renaming or replacement."""
    from ouroboros.artifacts import copy_artifact_file
    from ouroboros.payload_release_state import released_publication_row

    if (source.resolve(strict=False) != source or destination.resolve(strict=False) != destination
            or reservation and not current_capture_matches(reservation, row)):
        raise OSError("workspace replica destination is not available at its selected address")
    address = releases.address(destination.relative_to(releases.store).as_posix())
    if address in releases.released and (released := released_publication_row(releases, source, destination, row, exact=True)):
        return {**released, "released": True}  # a repeat keeps the receipt; this cannot verify a new capture
    releases.require_available(address)
    kept = destination if destination.exists() else source
    return copy_artifact_file(kept, destination, expected=row, exclusive=True)


def verify_replica_copyback(root, task_id, staged, copied):
    """The canonical destination must now hold every member at its selected address and identity."""
    from ouroboros.artifacts import task_artifact_dir_path

    spellings = restored_store_spellings(root)
    base = task_artifact_dir_path(spellings[0], task_id)
    def identity(row):
        return row.get("kind"), row.get("size"), row.get("sha256")

    current = {lexical_relative(base, row.get("path"), spellings): identity(row)
               for row in copied.get("artifacts") or [] if row.get("kind") in _CAPTURE_FILES
               and row.get("copy_status") != "failed" and not row.get("released")}
    if current != {address: identity(row) for address, row in staged.items()}:
        raise ValueError("workspace capture copyback is incomplete or changed a selected address")


def copied_replica_addresses(source, target, current, replica, spellings):
    """Map the adopted producer's capture members, whether or not their addresses moved."""
    from ouroboros.post_task_checkpoint import replica_attempt_matches

    stored = current_capture_rows(current)
    manifest = next((row for row in stored if row["kind"] == "workspace_patch_manifest"), {})
    prefix = _replica_prefix(manifest.get("sha256"))
    pointer = lexical_relative(target, manifest.get("path"), spellings)
    if (not prefix or not pointer or not replica_attempt_matches(current, replica)
            or physical_path(spellings, _copied_capture_store(target, current, spellings, require_copyback=True)) != source):
        return {}
    prefix = prefix if pointer.startswith(prefix) else ""
    original = {rel: row for row in replica.get("artifacts") or () if isinstance(row, dict)
                and row.get("kind") != "workspace_capture_history"
                and (rel := lexical_relative(source, row.get("path"), spellings))}
    witness = original.get(pointer.removeprefix(prefix), {})
    if witness.get("kind") != "workspace_patch_manifest" or not history_matches_bytes(manifest, witness):
        return {}
    aliases = {}
    for row in stored:
        address = lexical_relative(target, row.get("path"), spellings)
        member = address.removeprefix(prefix)
        producer = original.get(member, {})
        kind = producer.get("kind")
        # A legacy direct capture may have named the ordinary registration itself.
        if (address and address.startswith(prefix) and row.get("sha256") and kind
                and (row["kind"] == kind or row["kind"] == "workspace_registered_output" and kind not in _CAPTURE_FILES)
                and history_matches_bytes(row, producer)):
            aliases[member] = address
    return aliases


def copied_replica_targets(root, task_id, drive, current, replica):
    from ouroboros.artifacts import task_artifact_dir_path

    if not current_capture_rows(current):
        return {}
    spellings = restored_store_spellings(root)
    source, target = (task_artifact_dir_path(path, task_id) for path in (physical_path(spellings, drive), spellings[0]))
    addresses = copied_replica_addresses(source, target, current, replica, spellings)
    return {row["path"]: addresses[relative] for row in replica.get("artifacts") or () if isinstance(row, dict)
            and row.get("kind") != "workspace_capture_history"
            and (relative := lexical_relative(source, row.get("path"), spellings)) in addresses}


def _capture_stores(root, task_id, canonical, spellings):
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.task_custody import own_child_drives

    drives = [spellings[0], *own_child_drives(root, task_id, store_row=canonical, spellings=spellings)]
    return [task_artifact_dir_path(drive, task_id) for drive in drives]


def _store_address(stores, path, spellings):
    return next((rel for store in stores if (rel := lexical_relative(store, path, spellings))), "")


def _store_spellings(stores, spellings):
    return [str(spelling / store.relative_to(spellings[0])) for store in stores for spelling in spellings]


def _copied_capture_store(base, result, spellings, *, canonical_header=True, require_copyback=False):
    """A copied manifest retains its producer's spelling; this store is a comparison, never a reader."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.task_custody import child_layout_owner, copied_child_drive

    raw = result.get("headless_child_drive_root")
    child = physical_path(spellings, raw)
    if not child.is_relative_to(spellings[0]) or ".." in child.parts:
        return None
    owner = child_layout_owner(child.relative_to(spellings[0]).parts)
    if not owner or require_copyback and copied_child_drive(result) is None:
        return None
    if owner != base.name:
        metadata = result.get("metadata")
        keys = ("child_drive_root", "drive_root")
        placement = [result[key] for key in keys if result.get(key)]
        if not placement and isinstance(metadata, dict):
            placement = [metadata[key] for key in keys if metadata.get(key)]
        # A retry can publish files from another directory only when admission and copyback agree.
        if not (canonical_header and copied_child_drive(result) is not None
                and {physical_path(spellings, path) for path in placement} == {child}):
            return None
    return task_artifact_dir_path(Path(raw), base.name)


def capture_publication(root, task_id, result, *, producer_drive=None, replica=None):
    """The producer's current addresses and identities, before store listings and aggregate statuses replace them."""
    rows = [row for row in result.get("artifacts") or [] if isinstance(row, dict)]
    current = [row for row in rows if row.get("kind") in _CAPTURE_FILES]
    history = any(row.get("kind") == "workspace_capture_history" for row in rows)
    metadata = result.get("metadata")
    workspace = result.get("workspace_root") or (isinstance(metadata, dict) and metadata.get("workspace_root"))
    has_publication = (workspace and result.get("artifact_finalized_at")) or history
    status = result.get("artifact_status")
    if (not current and not has_publication and not result.get("artifact_error")
            and (status in ARTIFACT_READY_STATUSES or not workspace and status in (None, "", "not_applicable"))):
        if replica and _has_manifest(replica.get("artifacts")):
            return {"status": status, "manifest": "", "files": {}, "read_error": "no current capture from an admitted producer"}
        return None  # a pre-publication result may have only the old fixed-name patch
    from ouroboros.artifacts import task_artifact_dir_path

    spellings = restored_store_spellings(root)
    base = task_artifact_dir_path(spellings[0], task_id)
    if producer_drive is None:
        stores = _capture_stores(root, task_id, result, spellings)
        addressed = [(_store_address(stores, row.get("path"), spellings), row) for row in current]
    else:
        producer_store = task_artifact_dir_path(producer_drive, task_id)
        stores = [base, producer_store]
        addressed = [(lexical_relative(producer_store, row.get("path"), spellings), row) for row in current]
    manifests = {address: row for address, row in addressed if row["kind"] == "workspace_patch_manifest"}
    # Keep duplicate addresses unresolved so the reader can report the bundle's
    # conflicting identities when it checks the affected manifest or dependency.
    claims = Counter(address for address, _ in addressed)
    publication = {"status": status, "manifest": next(iter(manifests)) if len(manifests) == 1 else "",
                   "stores": _store_spellings(stores, spellings),
                   "files": {address: row.get("sha256") if claims[address] == 1 else None
                             for address, row in addressed}}
    if history and not current and replica and _has_manifest(replica.get("artifacts")):
        publication["read_error"] = "The current capture has not been published; earlier files remain separately available."
    if status == "ready" and (pointer := publication["manifest"]):
        header = manifests[pointer]
        held = any(row["kind"] == "workspace_registered_output" and PurePosixPath(address).parent.name == "registered_outputs"
                   for address, row in addressed)
        publication["held_manifest" if held else "source_manifest"] = str(header["path"])
        canonical_header = producer_drive is None and lexical_relative(base, header["path"], spellings) == pointer
        if producer_drive is None and (copied := _copied_capture_store(base, result, spellings, canonical_header=canonical_header)):
            publication["copyback_manifest"] = str(copied / pointer.removeprefix(_replica_prefix(header.get("sha256"))))
            # Historical producer spellings are for manifest comparison, not a file read.
            publication["stores"] = list(dict.fromkeys((*publication["stores"],
                *_store_spellings([physical_path(spellings, copied)], spellings))))
        if (not history and result.get("artifact_finalized_at") and pointer == "workspace_patch.json"
                and claims == {"workspace_patch.json": 1, "workspace.patch": 1}
                and header.get("workspace_root") and all(
                    row.get("name") == address and row.get("workspace_root") == header["workspace_root"]
                    and row["kind"] == ("workspace_patch_manifest" if address == pointer else "workspace_patch")
                    for address, row in addressed)):
            publication["fixed_git_workspace"] = header["workspace_root"]
    # Before manifests carried digests the finalizer published their size and root,
    # alongside independently hashed patch/file records, all at fixed addresses.
    for address, row in addressed:
        if (address == "workspace_patch.json" and claims[address] == 1 and row["kind"] == "workspace_patch_manifest"
                and set(row) == {"kind", "name", "path", "size", "workspace_root"}
                and row["name"] == address and row["workspace_root"] and type(row["size"]) is int
                and result.get("artifact_finalized_at") and not history):
            publication.update(legacy_manifest_size=row["size"], legacy_workspace_root=row["workspace_root"])
            # A later finalizer also persisted its measured identity in the raw bundle.
            stored = result.get("artifact_bundle")
            if isinstance(stored, dict) and any(
                isinstance(item, dict) and item.get("path") == row["path"] and item.get("sha256")
                for item in stored.get("artifacts") or []
            ):
                publication["read_error"] = "measured manifest lacks its producer digest"
        # The first headless finalizer published just this patch, with no manifest or lifecycle.
        if (address == "workspace.patch" and row["kind"] == "workspace_patch"
                and set(row) == {"kind", "path", "size", "workspace_root"} and type(row["size"]) is int
                and row["workspace_root"] and len(addressed) == 1 and not history
                and not result.get("artifact_finalized_at") and not result.get("artifact_bundle")
                and result.get("status") in {"completed", "failed"} and "artifact_status" not in result
                and not result.get("artifact_error") and not result.get("native_capture_pending")):
            publication["legacy_patch_size"] = row["size"]
    return publication


def fault_text(row):
    return f"{_address(row)} is {row['status']}: " + ("; ".join(map(str, row.get("errors") or [])) or "no error recorded")


def checked_bytes(raw, row):
    if len(raw) != row.get("size") or hashlib.sha256(raw).hexdigest() != row.get("sha256"):
        raise ValueError(f"{_address(row)} bytes differ from their recorded identity")
    return raw


def _reported_path(value):
    # CLI and server need not share a path flavour. Use the recorded spelling, with no filesystem lookup.
    text = str(value or "")
    windows = PureWindowsPath(text)
    return windows if windows.drive else PurePosixPath(text)


def _bundle_files(result):
    """Index exact store addresses; free-standing artifacts still contribute faults, not capture members."""
    bundle = result.get("artifact_bundle") or {}
    stores = [_reported_path(store) for store in result["workspace_capture"].get("stores", ())]
    files, faults = defaultdict(list), []
    for row in bundle.get("artifacts") or []:
        if not isinstance(row, dict) or row.get("kind") == "workspace_capture_history":
            continue
        path = _reported_path(row.get("path"))
        address = ""
        if path.is_absolute() and ".." not in path.parts:
            address = next((path.relative_to(store).as_posix() for store in stores
                            if type(path) is type(store) and path != store and path.is_relative_to(store)), "")
        if address:
            files[address].append(row)
        if row.get("status") in {"missing", "failed"}:
            faults.append((address, {**row, "relpath": address} if address and _address(row) != address else row))
    return bundle, files, faults


def _bundle_row(files, address):
    rows = files.get(address, ())
    if len(rows) > 1:
        raise ValueError(f"several artifact bundle records name {address!r}")
    if not rows:
        return {}
    # Give both transports the actual selector, not the row's display name.
    row = {**rows[0], "name": address.rsplit("/", 1)[-1]}
    row.pop("relpath", None)
    if "/" in address or row["name"] != rows[0].get("name"):
        row["relpath"] = address
    return row


def legacy_patch_bytes(result, download, view):
    """The pre-manifest CLI result recorded a store address and byte count, without a digest."""
    publication = result["workspace_capture"]
    bundle, rows, faults = _bundle_files(result)
    view["other_artifact_faults"] = [row for address, row in faults if address != "workspace.patch"]
    patch = _bundle_row(rows, "workspace.patch")
    if bundle.get("status") in {"missing", "failed"} and not any(row["status"] == bundle["status"] for _, row in faults):
        raise ValueError("legacy bundle failure has no attributable file")
    if (publication.get("read_error") or result.get("artifact_error") or result.get("native_capture_pending")
            or patch.get("kind") != "workspace_patch" or patch.get("status") != "ready"
            or patch.get("size") != publication["legacy_patch_size"]):
        raise ValueError("legacy workspace.patch publication is unavailable")
    raw = download(patch)
    if len(raw) != publication["legacy_patch_size"]:
        raise ValueError("legacy workspace.patch size differs from its publication")
    return checked_bytes(raw, patch) if patch.get("sha256") else raw


def _registered_address(item, folder, publication, manifest_row, files):
    """Bind a manifest member to its exact published address, before choosing a transport."""
    name = item["name"]
    held = folder / "registered_outputs" / name
    dedicated = str(held) in files
    if not dedicated and ("legacy_manifest_size" in publication or not publication.get("source_manifest")):
        raise ValueError("registered output has no published capture address")
    # Old servers did not project the source manifest for held members. Their
    # explicit dedicated row still binds the name and identity without a local path.
    address = held if dedicated else folder / name
    if not dedicated or publication.get("held_manifest"):
        parents = {_reported_path(source).parent for source in (publication.get("source_manifest"),
                   publication.get("held_manifest"), publication.get("copyback_manifest"), manifest_row["path"]) if source}
        parents.update(_reported_path(store) / str(folder) for store in publication.get("stores", ()))
        if _reported_path(item["path"]) not in {parent.joinpath(*address.relative_to(folder).parts) for parent in parents}:
            raise ValueError("registered output is outside its recorded capture")
    return str(address)


def checked_capture(result, read_manifest, verify_file, view, *, registered_addresses=None):
    """Fill view from verified manifest bytes. Callers verify each dependency on their own transport.

    A failed read may leave verified manifest facts for a rejection. Only a successful return
    identifies a usable text patch (None for file-only or clean captures).
    """
    publication = result["workspace_capture"]
    status, files, pointer = publication["status"], publication["files"], publication["manifest"]
    bundle, rows, faults = _bundle_files(result)
    others = [(address, row) for address, row in faults if address not in files]
    other_faults = [row for _, row in others]
    view["other_artifact_faults"] = other_faults
    if result.get("native_capture_pending") or result.get("artifact_error") or status not in ARTIFACT_READY_STATUSES:
        raise ValueError(result.get("artifact_error") or f"workspace capture is not current (producer status {status!r})")
    if bundle.get("status") not in ARTIFACT_READY_STATUSES and not any(
        row["status"] == bundle.get("status") for _, row in faults
    ):
        raise ValueError(f"artifact bundle is {bundle.get('status')!r} without an attributable file failure")

    def recorded(address, *, legacy_manifest=False):
        row = _bundle_row(rows, address)
        if row.get("status") in {"missing", "failed"}:
            raise ValueError(fault_text(row))
        if row.get("status") != "ready" or not isinstance(row.get("size"), int):
            raise ValueError(f"no current verified artifact identity for {address!r}")
        if not legacy_manifest and (not files.get(address) or files[address] != row.get("sha256")):
            raise ValueError(f"no current verified artifact identity for {address!r}")
        return row

    if publication.get("read_error"):
        raise ValueError(publication["read_error"])
    if not pointer or PurePosixPath(pointer).name != "workspace_patch.json":
        raise ValueError("current capture manifest has not been published")
    if not isinstance(files, dict) or "" in files:
        raise ValueError("published capture files lack an address in the task store")
    legacy = "legacy_manifest_size" in publication
    manifest_row = recorded(pointer, legacy_manifest=legacy)
    raw = read_manifest(manifest_row)
    if legacy and not (manifest_row["size"] == len(raw) == publication["legacy_manifest_size"]):
        raise ValueError("legacy manifest size differs from its publication")
    if not legacy or manifest_row.get("sha256"):
        checked_bytes(raw, manifest_row)
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or manifest.get("status") != status or manifest.get("errors"):
        raise ValueError("published manifest disagrees with the producer's capture status or records a capture error")
    if legacy and manifest.get("workspace_root") != publication["legacy_workspace_root"]:
        raise ValueError("legacy manifest workspace differs from its publication")
    for key in ("tracked_changed", "untracked_included"):
        paths = manifest.get(key, [])
        if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
            raise ValueError(f"invalid {key} in published manifest")
    for key in ("tracked_excluded", "untracked_excluded", "sensitive_blocked", "file_output_changes"):
        entries = manifest.get(key, [])
        if not isinstance(entries, list) or not all(isinstance(row, dict) and isinstance(row.get("path"), str)
                                                     for row in entries):
            raise ValueError(f"invalid {key} in published manifest")
    view.update(manifest)
    view.update(other_artifact_faults=other_faults, file_results_carried=[], manifest_verified=not legacy)
    view.pop("file_results_unverified", None)
    view.pop("capture_error_code", None)
    folder = PurePosixPath(pointer).parent
    dependencies = {}
    patch = None
    if manifest.get("patch_name", "workspace.patch") != "workspace.patch":
        raise ValueError("invalid workspace patch name")
    fixed_workspace = publication.get("fixed_git_workspace")
    old_ready = status == "ready" and (
        (legacy and files.keys() == {"workspace_patch.json", "workspace.patch"})
        or (fixed_workspace and fixed_workspace == manifest.get("workspace_root")
            and manifest.keys() == _FIXED_GIT_MANIFEST and manifest["schema_version"] == 1
            and manifest["manifest_name"] == pointer)
    )
    if manifest.get("capture_kind") == "directory_direct":
        if status != "ready" or manifest.get("apply_state") != "already_applied":
            raise ValueError("direct folder capture is not ready")
    else:
        size = manifest.get("patch_size")
        if status == "ready" and not old_ready:
            raise ValueError("Git capture with ready status lacks its historical fixed patch and manifest")
        if type(size) is not int or size < 0 or bool(size or old_ready) != bool(manifest.get("sha256")):
            raise ValueError("workspace patch lacks a consistent size and digest")
    if manifest.get("patch_size") or old_ready:
        patch = str(folder / "workspace.patch")
        dependencies[patch] = (manifest["sha256"], manifest["patch_size"])
        if old_ready:
            view["status"] = "ready_with_changes" if manifest["patch_size"] else "ready_no_changes"
    files = dict(files)
    for key in ("file_outputs", "registered_outputs"):
        for item in manifest.get(key) or []:
            name = item["name"]
            if not isinstance(name, str) or not name or Path(name).name != name or name in (".", "..") or "\\" in name:
                raise ValueError("invalid capture file name")
            address = str(folder / name)
            if key == "registered_outputs":
                if manifest.get("capture_kind") != "directory_direct":
                    raise ValueError("registered output requires a direct folder capture")
                address = _registered_address(item, folder, publication, manifest_row, files)
                files.setdefault(address, item["sha256"])  # old direct registration beside the manifest
                if registered_addresses is not None:
                    registered_addresses[name] = address
            if address == pointer or address in dependencies:
                raise ValueError(f"duplicate capture dependency {address!r}")
            dependencies[address] = (item["sha256"], item["size"])
    applicable = bool(dependencies or manifest.get("file_output_changes"))
    for item in unapplied_file_artifacts(manifest):
        address = str(folder / item["name"])
        if address in dependencies:
            raise ValueError(f"duplicate capture dependency {address!r}")
        dependencies[address] = (item["sha256"], item["size"])
    if files.keys() != {pointer, *dependencies}:
        raise ValueError("current capture files disagree with the manifest: " +
                         ", ".join(sorted(files.keys() ^ {pointer, *dependencies})))
    view["other_artifact_faults"] = [row for address, row in others if address not in dependencies]

    if status == "ready" and patch and not old_ready:
        raise ValueError("capture reports no text changes but declares a patch")
    if status == "ready_no_changes" and applicable:
        raise ValueError("capture reports no changes but declares changed files")
    if status == "ready_with_changes" and not (patch or manifest.get("file_output_changes")):
        raise ValueError("capture with changes contains neither a patch nor file changes")
    patch_row = None
    for address, expected in dependencies.items():
        row = recorded(address)
        if (row["sha256"], row["size"]) != expected:
            raise ValueError(f"{address} manifest and registered identities disagree")
        verify_file(row, address == patch)
        if address == patch:
            patch_row = row
    return patch_row if patch and manifest["patch_size"] else None


def local_capture(root, task_id, result, manifest_path, *, store_row):
    """Read the published generation, or the fixed-name manifest of a legacy unversioned result."""
    from ouroboros.artifacts import stream_artifact_file
    from ouroboros.workspace_file_outputs import file_output_changes, verify_unapplied_file_artifacts

    view = {}
    file_locations = None
    registered_locations = {}
    folder = manifest_path.parent
    patch = folder / "workspace.patch"
    try:
        if "workspace_capture" in result:
            spellings = restored_store_spellings(root)
            stores = _capture_stores(root, task_id, store_row, spellings)
            paths = {}

            def read(row, *, manifest=False):
                address = _store_address(stores, row["path"], spellings)
                if not address or address != _address(row):
                    raise ValueError(f"{_address(row)} is outside its recorded capture")
                path = physical_path(spellings, row["path"])
                paths[address] = path
                with confined_directory(spellings[0], path.parent.relative_to(spellings[0]).parts) as held:
                    with held.open_for_read(path.name)[0] as handle:
                        if manifest:
                            return handle.read()
                        stream_artifact_file(handle, expected=row)

            def verify(row, is_patch):
                try:
                    read(row)
                except OSError as exc:
                    if is_patch:
                        view["capture_error_code"] = "INTEGRATE_PATCH_CORRUPT"
                    raise ValueError(f"{_address(row)}: {exc}") from exc

            registered = {}
            patch_row = checked_capture(result, lambda row: read(row, manifest=True), verify, view,
                                        registered_addresses=registered)
            pointer = result["workspace_capture"]["manifest"]
            manifest_path = paths[pointer]
            prefix, folder = PurePosixPath(pointer).parent, manifest_path.parent
            patch = paths[_address(patch_row)] if patch_row else folder / "workspace.patch"
            file_locations = {item["name"]: paths[str(prefix / item["name"])] for item in view.get("file_outputs") or []}
            registered_locations = {name: str(paths[address]) for name, address in registered.items()}
            if patch_row is None and patch.exists() and patch.stat().st_size:
                raise ValueError("unpublished workspace.patch beside the current manifest")
        else:
            if result.get("native_capture_pending") or result.get("artifact_status") in {"failed", "missing", "finalizing", "pending"}:
                raise ValueError(result.get("artifact_error") or "No current verified workspace capture")
            manifest = json.loads(manifest_path.read_bytes())
            if not isinstance(manifest, dict) or manifest.get("patch_name", "workspace.patch") != "workspace.patch":
                raise ValueError("invalid workspace patch manifest")
            view.update(manifest, manifest_verified=True)
            for key in ("file_results_carried", "other_artifact_faults", "file_results_unverified", "capture_error_code"):
                view.pop(key, None)
            if view.get("status") not in ARTIFACT_READY_STATUSES or view.get("errors"):
                raise ValueError("; ".join(str(e.get("message") or e) for e in view.get("errors") or []) or
                                 f"workspace capture status {view.get('status')!r}")
            if patch.is_file() and patch.stat().st_size:
                try:
                    stream_artifact_file(patch, expected={"immutable": True, "sha256": view.get("sha256"),
                                                          "size": view.get("patch_size", patch.stat().st_size)})
                except OSError:
                    view["capture_error_code"] = "INTEGRATE_PATCH_CORRUPT"
                    raise
            elif view.get("patch_size") or view.get("status") == "ready_with_changes" and not view.get("file_output_changes"):
                raise ValueError("workspace patch is missing")
            verify_unapplied_file_artifacts(view, folder)
        try:
            file_rows = file_output_changes(view, folder, locations=file_locations)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, zipfile.BadZipFile) as exc:
            view.update(capture_error_code="INTEGRATE_FILE_OUTPUTS_UNAVAILABLE", file_results_unverified=str(exc))
            raise
        view["verified_manifest_path"] = str(manifest_path)
        view["verified_registered_paths"] = registered_locations
        view["verified_file_rows"] = file_rows
        view["file_results_carried"] = [row["path"] for row in file_rows]
    except (OSError, ValueError, TypeError, KeyError, zipfile.BadZipFile) as exc:
        view.pop("verified_file_rows", None)
        view.update(status="failed", note=str(exc))
    return patch, view, result


@contextmanager
def patch_for_decision(source, manifest):
    """Give Git the same private bytes for its path check, apply and rollback, even if a publication changes."""
    from ouroboros.artifact_storage import sparse_file_sink, stream_artifact_file

    with tempfile.TemporaryDirectory(prefix="ouro-workspace-patch-") as temporary:
        patch = Path(temporary) / "workspace.patch"
        if digest := manifest.get("sha256"):
            with patch.open("xb") as sink, sparse_file_sink(sink) as output:
                stream_artifact_file(source, output, expected={"sha256": digest, "size": manifest.get("patch_size")})
        yield patch
