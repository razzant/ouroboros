"""Who chooses a store file's SQLite journal, and when (``state/current.sqlite``, ``state/usage.sqlite``,
``state/dialog.sqlite``, the evidence index).

``store._journal_mode`` is this runtime's eligibility: WAL only with a SQLite that carries the WAL-reset
fix (3.51.3, or the 3.50.7 and 3.44.6 backports; the bug is a race between two connections, in threads
or processes, writing or checkpointing the same WAL file at once: sqlite.org/wal.html §11), on the
enforced lock tier and a proven local filesystem; otherwise the rollback journal. The gate is a
compatibility fact about this runtime, not evidence that any file was damaged.

Three owners act on that choice, each at a lifecycle boundary:

* a private build (``store.connect(create=True)``) is created in it and published by rename with its
  header (WAL survives the rename; its log and index do not, ``store._StoreConnection.close``);
* the boot brings an existing file to it before its producers start (``configure_journal``): the
  main root's ``store_import`` boot preparation, ``usage_store.migrate_from_journal`` and the
  dialogue cutover, each with explicit ``initialize_journal``; the same boot demotes incompatible
  evidence indexes on the root and child-header pass. Body stamps and revivals grant no authority;
* an export/switch seam, a lock-tier change or a boot leaving WAL makes a standalone DELETE file
  (``store.prepare_handoff``), under the tier the file is still used with before a new one is published.

Every other open (``open_store``, ``dialogue_store.transaction``, ``usage_store.hold``, the evidence
index; ``write=False`` too, which is still ``mode=rw`` and may write SQLite's own journal files) keeps
the file's WAL/rollback boundary (``store._kept_journal``): connection-local PERSIST on a rollback file,
WAL left as it is, and a WAL file this runtime must not share refused typed, never used or converted.
A helper using this core cannot switch the file into WAL; an incompatible app open refuses rather
than attempting a competing journal conversion.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import pathlib
import sqlite3
import time
from typing import Optional

from ouroboros import store

log = logging.getLogger(__name__)
CHILDREN_MARK = "child_drives_prepared"  # in ``state/migrations.json``: what the last whole ``prepare_children`` was for


def configure_journal(path: pathlib.Path, tier: str, *, wait_sec: float = store.STORE_WAIT_SEC) -> bool:
    """The boot's choice for an existing file, before its producers; True when the file now has it.

    Leaving WAL is required compatibility: the file is handed off (``prepare_handoff``, ``seam=False``),
    retrying only contention within ``wait_sec``; exhaustion raises retryable ``StoreBusy`` and
    ordinary opens still refuse the file. No failed conversion publishes a new tier. Entering WAL is
    optional tuning: an early reader's lease, a writer that outlasts ``wait_sec`` or SQLite declining
    WAL defers it with a warning and False while the rollback journal keeps serving, until a later boot.
    A name-tier caller holds its name lock.
    """
    wanted = store._journal_mode(path, tier) == "WAL"
    if store.wal_file(path) == wanted:
        return True
    if not wanted:
        deadline = time.monotonic() + max(0.0, wait_sec)
        while True:
            try:
                store.prepare_handoff(path, tier, wait_sec=max(0.0, deadline - time.monotonic()), seam=False)
                return True
            except (store.StoreBusy, sqlite3.OperationalError) as exc:
                if isinstance(exc, store.StoreBusy):
                    if exc.reason != "contention":
                        raise
                elif not store.busy(exc):
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise store.StoreBusy(f"Journal handoff unavailable: {path}", reason="contention") from exc
                time.sleep(min(0.05, remaining))
    try:
        store.close_connections(path)
        store.connect(path, tier, wait_sec=wait_sec, journal_mode="WAL").close()
    except (store.StoreBusy, sqlite3.OperationalError) as exc:
        log.warning("Journal selection for %s deferred; the rollback journal keeps serving: %s", path, exc)
        return False
    return True


def root_stores(root: pathlib.Path) -> tuple:
    """A root's three stores, each as (database path, its header's tier read when called, its name-tier lock)."""
    from ouroboros import dialogue_store, usage_store

    usage = root / usage_store.STORE_REL
    return ((store.store_path(root), lambda: store.probe(root)[1], store.LOCK_NAME),
            (dialogue_store.path(root), lambda: dialogue_store.header_tier(root), dialogue_store.LOCK_NAME),
            (usage, lambda: usage_store._header_tier(usage), usage_store.LOCK_REL.name))


def prepare_evidence_index(root: pathlib.Path, *, handoff: bool = False, tier: Optional[str] = None) -> None:
    """Demote only a known WAL index, under its own lock. A rebuildable cache never refuses a boot or a switch
    (Restore, Update, the rollback after a failed update, the safe-restart fallback): an index the switch could not
    hand off, like an incompatible one boot could not demote, is only marked owed (``DAMAGED_MARK``), never removed,
    and the maintenance job ``evidence_index`` rebuilds it once; the primary stores keep their own refusals. So is, at boot, an index whose
    header names another lock tier than the root's (``tier``, else ``packs.index_tier``: a move to another
    filesystem), whatever its journal: readers refuse it (``tier_mismatch``) and never mark it, so the boot, its
    canonical writer, owes the rebuild. Only this cache's expected failures (I/O, SQLite, the store's lock) are
    caught, each logged with its trace."""
    from ouroboros import evidence_packs as packs

    path = packs.packs_dir(root) / packs.INDEX_NAME
    incompatible = False
    try:
        if not handoff and (old := store.header_tier(path, packs._APPLICATION_ID)) is not None \
                and old != (tier or packs.index_tier(root)):
            incompatible = True  # the index job replaces it with its journals (``packs.ensure_index``)
            if not packs.owe_index(root):
                log.warning("Could not owe the rebuild of the evidence index %s from lock tier %s", path, old)
            return
        if not store.wal_file(path) or (tier := store.header_tier(path, packs._APPLICATION_ID)) is None:
            return  # missing or wrong header: the ordinary repair path owns this
        if not handoff and store._journal_mode(path, packs.index_tier(root)) == "WAL":
            return
        incompatible = True
        wait = store.bounded_wait(packs.INDEX_WAIT_SEC)
        with store.name_lock(root, packs.INDEX_LOCK_NAME, timeout_sec=wait):
            if store.header_tier(path, packs._APPLICATION_ID) != tier or not store.wal_file(path):
                return
            # Use the old header's tier for the handoff; the new runtime's tier
            # selected eligibility above and must not retag the old cache here.
            store.prepare_handoff(path, tier, wait_sec=wait, seam=handoff)
    except (OSError, sqlite3.Error, store.StoreError):
        if handoff or incompatible:
            # Here the boot or the switch, not an arbitrary reader, has determined the file is incompatible.
            # Defer to the index job (``evidence_index``); a root it cannot mark keeps the cache as an older body did.
            with contextlib.suppress(OSError):
                (path.parent / packs.DAMAGED_MARK).touch()
        log.warning("Could not prepare the evidence index %s: %s", "for a switch" if handoff else "at boot", path,
                    exc_info=True)


def prepare_archive(root: pathlib.Path, *, tier: Optional[str] = None) -> bool:
    """Boot's step for one root's evidence archive: its index's journal and lock tier (``tier``: the one the root's
    store was just opened with), then the two companion files of an archive already there
    (``evidence_packs.write_unpacker``). A switch runs under the older body before the checkout moves,
    so only the body that came up can install its own; a failed refresh never fails a boot and is tried at the next
    (``False``)."""
    from ouroboros import evidence_packs as packs

    prepare_evidence_index(root, tier=tier)
    try:
        packs.write_unpacker(root, create=False)
    except OSError:
        log.warning("Could not refresh the archive's unpacker at boot: %s", root, exc_info=True)
        return False
    return True


def _device(path: pathlib.Path) -> Optional[int]:
    try:
        return os.stat(path).st_dev
    except OSError:
        return None


def prepare_children_once(root: pathlib.Path) -> bool:
    """The boot's ``prepare_children``, done once where it is due once; whether this start walked.

    Every whole walk is marked with the lock tier and the unpacker's text it was for. Where this runtime may share WAL no
    child's journal is ever in the way: a walk only owes the rebuild of an index from another tier and brings an archive
    its unpacker, so an equal mark stands for it. Any other runtime walks at every start: a child in WAL is unreadable there."""
    from ouroboros import evidence_packs as packs
    from ouroboros.startup_migrations import stamp, watermarks

    tier, text = packs.index_tier(root), hashlib.sha256()
    with contextlib.suppress(OSError):  # an incomplete checkout: the walk logs it beside the archive that needs it
        for name in (packs._UNPACKER_SOURCE, packs._README_SOURCE):
            text.update(pathlib.Path(packs.__file__).with_name(name).read_bytes())
    known, now = watermarks(root).get(CHILDREN_MARK), {"tier": tier, "unpacker": text.hexdigest()}
    if known == now and store._journal_mode(store.store_path(root), tier) == "WAL":
        return False
    done = now if prepare_children(root) else None
    if done != known:
        with contextlib.suppress(OSError):  # a full disk fails no start: the next one walks again
            stamp(root, **{CHILDREN_MARK: done})
    return True


def prepare_children(root: pathlib.Path) -> bool:
    """Boot compatibility for existing child stores; no SQL or import for compatible/absent files. ``False``: a step of
    one drive failed and is logged.

    The custody walk uses drive directories only, without frozen result files. Only incompatible WAL
    is handed off; a lazy first build owns its journal, and ordinary opens gain no lifecycle authority.
    """
    from ouroboros import evidence_index_retry, evidence_packs as packs, store_import

    root_tier, device, whole = packs.index_tier(root), _device(root), True
    for drive in store_import.descendant_drives(root, scan_results=False):
        # A drive on the root's filesystem has the root's tier (no probe file is made in a drive without ``state/``),
        # never the header tier a store of an earlier drive was read with below.
        if prepare_archive(drive, tier=root_tier if device is not None and _device(drive) == device else None) is False:
            whole = False
        try:
            if packs.index_owed(drive):  # a child has no maintenance of its own: the root's job, at this address
                evidence_index_retry.owe_child_index(root, drive)
        except (OSError, store.StoreError):  # the child's own mark stays the debt; the next boot records it again
            log.warning("Could not record the owed evidence index of %s", drive, exc_info=True)
            whole = False
        for path, read_tier, lock in root_stores(drive):
            if not store.wal_file(path):
                continue
            tier = read_tier()
            if tier and store._journal_mode(path, tier) != "WAL":
                with store.process_lock(path), (store.name_lock(drive, lock, timeout_sec=store.STORE_WAIT_SEC)
                        if tier == store.TIER_NAME else contextlib.nullcontext()):
                    configure_journal(path, tier)
    return whole
