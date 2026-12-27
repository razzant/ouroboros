"""Starter skills: what a new install offers at first start, and the one-time installer.

The starter list is ``OUROBOROS_STARTER_SKILLS`` (catalog ids; an enterprise build ships its own). Its
default is the maintainer's recommended built-ins (for this host) and Official hub skills. Onboarding
defaults to off a voice provider without matching credentials and a release whose manifest no catalog read
fetched (a pointer's); an explicit tick still installs it, and the headless default list is unchanged.
Onboarding also offers configured ids from any source in their categories. An explicit [] selects none;
only absent/blank means defaults. Completing it installs once in the background; the build's
OUROBOROS_STARTER_SKILLS_TURN_ON (default true) decides first enablement. An install
that never shows onboarding (headless, Colab, a preset) runs the same installer at its first start with
the default list. ``state/skill_starter.json`` records the outcome so the installer never runs twice:
built-ins need no network but wait for unreadable local sources; deferred choices retry at a later start. A confirmed
Reset creates a new offer; the committed completion's choice survives an interrupted handoff to the installer. An
existing install that upgrades gets only the bundled default-on built-ins, once (``skill_builtin``);
Browse shows the recommended shelf instead. The marker's ``defaults_offered`` names the default-on
built-ins an install was already offered, by its starter (ticked or not) or at an update.
"""

from __future__ import annotations

import json
import logging
import pathlib
import threading
import time
from functools import partial
from typing import Any, Callable, Dict, List, Optional

from ouroboros.utils import atomic_write_json, read_json_dict, utc_now_iso

log = logging.getLogger(__name__)

STARTER_SETTING = "OUROBOROS_STARTER_SKILLS"
RESET_SELECTION_SETTING = "OUROBOROS_ONBOARDING_RESET_STARTERS"
MARKER_FILENAME = "skill_starter.json"
_RETRY_CODES = frozenset({"fetch_failed", "source_unread", "reset_changed", "landing_pending", "activation_unsettled"})
# A marker in one of these states has its starter list behind it: a completed setup's ticks change nothing there.
_LIST_RAN = frozenset({"done", "running", "pending", "upgrade"})
_LOCK = threading.Lock()
_MARKER_LOCK = threading.Lock()  # one read-merge-write of the marker at a time (the installer, the connection cards)
_THREADS_LOCK = threading.Lock()
_THREADS: set[threading.Thread] = set()


def marker_path(drive_root: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(drive_root) / "state" / MARKER_FILENAME


def read_marker(drive_root: pathlib.Path) -> Dict[str, Any]:
    return read_json_dict(marker_path(drive_root)) or {}


def strict_marker(drive_root: Any) -> Optional[Dict[str, Any]]:
    """The marker as written: ``{}`` only where no marker exists at all, None where one exists but cannot be read as
    an object (``read_marker`` reads both as ``{}``; a binding or a withdrawal must not). Its bytes stay as they are."""
    path = marker_path(pathlib.Path(drive_root))
    try:
        path.lstat()  # the name itself: only its true absence is "no marker", never a failure to look
    except FileNotFoundError:
        return {}
    except Exception:  # noqa: BLE001 — a folder on the way that cannot be searched, or anything else
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 — present but unreadable, a folder, a broken link or not JSON
        return None
    return value if isinstance(value, dict) else None


class MarkerUnreadable(RuntimeError):
    """A marker stands that cannot be read: nothing is written over its bytes and no outcome is reported."""


def _writable_marker(drive_root: pathlib.Path) -> Dict[str, Any]:
    """The marker a writer or a decision starts from: ``{}`` only where none exists, never in place of an unread one."""
    marker = strict_marker(drive_root)
    if marker is None:
        raise MarkerUnreadable(f"state/{MARKER_FILENAME} cannot be read; it was left as it is")
    return marker


def _publish_marker(drive_root: pathlib.Path, marker: Dict[str, Any], *, fsync: bool) -> Dict[str, Any]:
    payload = {**marker, "schema_version": 1, "updated_at": utc_now_iso()}
    atomic_write_json(marker_path(drive_root), payload, fsync=fsync)
    return payload


def _write_marker(drive_root: pathlib.Path, *, fsync: bool = False,
                  expected_reset_id: Optional[str] = None, **fields: Any) -> Dict[str, Any]:
    with _MARKER_LOCK:
        current = _writable_marker(drive_root)
        if expected_reset_id is not None and current.get("reset_id", "") != expected_reset_id:
            return current
        return _publish_marker(drive_root, {**current, **_keep_withdrawn(current, fields)}, fsync=fsync)


write_marker = _write_marker  # the setup's connection cards keep their consent and outcome here too


def update_marker(drive_root: pathlib.Path, change: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]], *,
                  fsync: bool = False) -> Dict[str, Any]:
    """One read-change-write of the marker under its lock: ``change`` reads the current marker, returns fields to set."""
    with _MARKER_LOCK:
        current = _writable_marker(drive_root)
        fields = change(current)
        return _publish_marker(drive_root, {**current, **_keep_withdrawn(current, fields)},
                               fsync=fsync) if fields else current


def _current_settings() -> Dict[str, Any]:
    """The settings a choice is read from and dispatched with: a present document that cannot be read is unknown
    (``SettingsDocumentUnknown``), never the defaults, so nothing is chosen or installed from a guess."""
    from ouroboros.settings_integrity import skill_settings

    return skill_settings(strict=True)


def _offer(drive_root: pathlib.Path, rows: List[Dict[str, Any]], repo_dir: Optional[pathlib.Path],
           configured: Optional[set[str]] = None, *,
           snapshots: Optional[Dict[str, Optional[Dict[str, Any]]]] = None) -> List[Dict[str, Any]]:
    """Built-in/Official items and configured starters, from these snapshots if already read."""
    from ouroboros.skill_source_catalog import items_for, snapshot_for

    out: List[Dict[str, Any]] = []
    configured = configured or set()
    for row in rows:
        usual = row["kind"] == "builtin" or (row["kind"] == "hub" and row.get("part") == "official")
        if usual or any(item.startswith(row["id"] + "/") for item in configured):
            snapshot = snapshots.get(row["id"]) if snapshots is not None else snapshot_for(drive_root, row, repo_dir=repo_dir)[0]
            out.extend(item for item in items_for(row, snapshot)
                       if (usual and (row["kind"] == "builtin" or item["official"])) or item["id"] in configured)
    found = {item["id"] for item in out}
    for item_id in sorted(configured - found):
        source_id, _, name = item_id.partition("/")
        out.append({"id": item_id, "source_id": source_id, "name": name, "category": [],
                    "description": "Source details are not available yet."})
    return out


def default_starter_ids(drive_root: pathlib.Path, rows: Optional[List[Dict[str, Any]]] = None, *,
                        repo_dir: Optional[pathlib.Path] = None,
                        settings: Optional[Dict[str, Any]] = None) -> List[str]:
    if rows is None:
        from ouroboros.settings_integrity import skill_settings
        from ouroboros.skill_sources import load_sources

        rows = load_sources(skill_settings() if settings is None else settings)
    return [item["id"] for item in _offer(drive_root, rows, repo_dir) if item.get("recommended")]


def starter_ids(drive_root: pathlib.Path, settings: Optional[Dict[str, Any]] = None,
                rows: Optional[List[Dict[str, Any]]] = None, *, repo_dir: Optional[pathlib.Path] = None) -> List[str]:
    """Configured ids, including an empty list; only absent or blank selects the defaults."""
    if settings is None:
        from ouroboros.settings_integrity import skill_settings

        settings = skill_settings()
    raw = settings.get(STARTER_SETTING, "")
    if raw != "":
        try:
            value = json.loads(raw) if isinstance(raw, str) else raw
            if isinstance(value, list) and all(isinstance(item, str) for item in value):
                return list(dict.fromkeys(value))
        except ValueError:
            pass
        log.warning("%s is not a JSON list of catalog ids; no starter skills selected", STARTER_SETTING)
        return []
    return default_starter_ids(drive_root, rows, repo_dir=repo_dir, settings=settings)


def _voice_credential_sets(items: List[Dict[str, Any]], builtin_source_ids: set[str]) -> set[frozenset[str]]:
    """Compare with complete bundled declarations, not their union. A catalog cannot extend what we read."""
    return {frozenset(item["needs_keys"]) for item in items
            if item["source_id"] in builtin_source_ids and "realtime_provider" in (item.get("permissions") or [])
            and item.get("needs_keys")}


def _voice_default_keys(item: Dict[str, Any], settings: Dict[str, Any],
                        supported: set[frozenset[str]]) -> Optional[Dict[str, bool]]:
    """None for a read non-voice manifest; {} where no default is confirmed (a voice declaration no bundled one
    matches, or a manifest not read: ``permissions`` absent); otherwise matching presence only.

    `needs_keys` lists readable settings, not necessarily installation requirements. An unconfirmed item has no
    default, but never stops an explicit tick or supplies another setting to inspect.
    """
    permissions = item.get("permissions")
    if permissions is None:
        return {}
    if "realtime_provider" not in permissions:
        return None
    keys = item.get("needs_keys") or []
    if not keys or frozenset(keys) not in supported:
        return {}
    from ouroboros.provider_models import PROVIDER_KINDS, legacy_openai_base
    from ouroboros.secret_masking import looks_masked_settings_secret

    openai_key = PROVIDER_KINDS["openai"].flat_key("api_key")  # the kind table names the built-in OpenAI key

    def present(key: str) -> bool:
        value = settings.get(key)
        return (isinstance(value, str) and bool(value.strip()) and not looks_masked_settings_secret(key, value)
                and not (key == openai_key and legacy_openai_base(settings)))

    return {key: present(key) for key in keys}


def _voice_default_ticked(keys: Optional[Dict[str, bool]]) -> bool:
    return keys is None or (bool(keys) and all(keys.values()))


def starter_groups(drive_root: pathlib.Path, *, rows: Optional[List[Dict[str, Any]]] = None,
                   repo_dir: Optional[pathlib.Path] = None) -> Dict[str, Any]:
    """``GET /api/onboarding/starter-skills``: the offer grouped by category, ticks = starter list, and
    ``catalog_more``: how many skills of the catalog the step does not offer (owner 2026-11-21, 4A: «ещё N навыков в
    каталоге, после запуска»), counted from the source snapshots already read; ``None`` while none is read."""
    from ouroboros.skill_source_catalog import items_for, snapshot_for
    from ouroboros.skill_sources import load_sources
    from ouroboros.settings_integrity import skill_settings

    settings = skill_settings()
    rows = rows if rows is not None else load_sources(settings)
    builtin_source_ids = {row["id"] for row in rows if row["kind"] == "builtin"}
    defaults = settings.get(STARTER_SETTING, "") == ""
    configured = set() if defaults else set(starter_ids(drive_root, settings, rows, repo_dir=repo_dir))
    voice_defaults = defaults and starter_choice_open(drive_root, settings)
    labels: Dict[str, str] = {}
    order: List[str] = []
    statuses = []
    snapshots = {}
    catalog: List[Dict[str, Any]] = []  # every item of a read source beyond the built-ins
    read = False
    for row in rows:
        snapshot, status = snapshot_for(drive_root, row, repo_dir=repo_dir)
        snapshots[row["id"]] = snapshot
        if row["kind"] != "builtin" and snapshot is not None:
            read = True
            catalog.extend(items_for(row, snapshot))
        for category in (snapshot or {}).get("categories") or []:
            if category["id"] not in labels:
                labels[category["id"]] = category["label"]
                order.append(category["id"])
        if row["kind"] in {"builtin", "hub"} or any(i.startswith(row["id"] + "/") for i in configured):
            statuses.append({**row, **status})
    groups: Dict[str, List[Dict[str, Any]]] = {}
    from ouroboros.onboarding_connections import card_keys, starter_connection

    offer = _offer(drive_root, rows, repo_dir, configured, snapshots=snapshots)
    supported = _voice_credential_sets(offer, builtin_source_ids)
    from ouroboros.skill_sources import source_by_id, source_token

    for item in offer:
        category = (item.get("category") or ["other"])[0]
        builtin = item["source_id"] in builtin_source_ids
        card = starter_connection(item["name"]) if builtin else None  # a built-in skill's declared card, if any
        writes = set(card_keys(item["name"])[1:]) if card else set()  # the code the card writes is no prerequisite
        ticked = bool(item.get("recommended")) if defaults else item["id"] in configured
        default_keys = _voice_default_keys(item, settings, supported) if voice_defaults and ticked else None
        groups.setdefault(category, []).append({
            "id": item["id"], "source_view": source_token(source_by_id(rows, item["source_id"])),
            "name": item["name"], "title": item.get("title", ""), "pitch": item.get("pitch", ""),
            "needs": item.get("needs"), "mark": item.get("mark", ""), "description": item.get("description", ""),
            "icon": item.get("icon") or {},
            "official": bool(item.get("official")), "builtin": builtin,
            "recommended": ticked and _voice_default_ticked(default_keys),
            "needs_keys": [key for key in item.get("needs_keys") or [] if key not in writes],
            **({"default_with_keys": default_keys} if default_keys is not None else {}),
            **({"connection": card} if card else {}),
        })
    offered = {item["id"] for items in groups.values() for item in items}
    builtin_first = [cat for cat, items in groups.items() if any(i["builtin"] for i in items)]
    ranked = sorted(groups, key=lambda cat: (cat not in builtin_first,
                                             order.index(cat) if cat in order else len(order), cat))
    return {
        "groups": [{"category": cat, "label": labels.get(cat, cat.capitalize()),
                    "items": sorted(groups[cat], key=lambda i: (not i["builtin"], i["name"]))} for cat in ranked],
        "hub_rows": [{"id": row["id"], "name": row["name"], "trust": row["trust"], "part": row.get("part", "")}
                     for row in rows if row["kind"] == "hub" and row.get("part")],
        "sources": statuses,
        "catalog_more": len({item["id"] for item in catalog if item["id"] not in offered and not item.get("withdrawn")})
        if read else None,
    }


def record_defaults_offered(drive_root: pathlib.Path, names: List[str], *, reset_id: str) -> None:
    """Merge only completed offers under the writer; a failed save keeps the seed receipt owed."""
    def change(marker: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if marker.get("reset_id", "") != reset_id:
            raise MarkerUnreadable("The starter list changed during the built-in offer.")
        done = set(marker.get("defaults_offered") or [])
        return {"defaults_offered": sorted(done.union(names))} if set(names) - done else None

    if names:
        update_marker(drive_root, change, fsync=True)


def _presented_defaults(repo_dir: Optional[pathlib.Path]) -> List[str]:
    from ouroboros.skill_builtin import bundled_skills_dir, default_on_names

    return default_on_names(pathlib.Path(repo_dir) / "skills" if repo_dir is not None else bundled_skills_dir())


def reset_builtin_card_consented(marker: Dict[str, Any], name: str, reset_id: str) -> bool:
    """The owner explicitly chose this built-in's card even if Finish left the list to defaults."""
    cards = marker.get("connections")
    return bool(reset_id and name and isinstance(cards, list) and any(
        isinstance(card, dict) and card.get("skill") == name and card.get("reset_id") == reset_id for card in cards))


def _install_ticked(drive_root: pathlib.Path, item_id: str, rows: List[Dict[str, Any]],
                    repo_dir: Optional[pathlib.Path], turn_on: bool, reset_id: str = "",
                    name_check: Optional[Callable[[str, str], str]] = None) -> Dict[str, Any]:
    """One selected item in the install lane. An untouched switch may turn on; a recorded Off stays Off."""
    from ouroboros.skill_install_record import read_install_record, update_install_record
    from ouroboros.skill_loader import skill_state_dir_path
    from ouroboros.skill_source_install import SkillInstallError, accept_and_turn_on, install_item
    from ouroboros.skill_sources import BUILTIN_ID, load_sources, source_by_id, source_key
    from ouroboros.skill_uninstall_state import starter_uninstall_recorded

    marker = _writable_marker(drive_root)
    if (marker.get("reset_id", "") != reset_id
            or reset_id and (_confirmed_reset_id(drive_root, marker) != reset_id
                             or marker.get("state") != "running" or item_id not in (marker.get("requested") or []))):
        raise SkillInstallError("reset_changed", "This starter list no longer belongs to the confirmed Reset.")
    if name := _withdrawn_choice(marker, item_id):  # read inside the lane: a queued uninstall stands
        outcome = _uninstalled_outcome(name, marker["withdrawn"][item_id])
        raise SkillInstallError(outcome["code"], outcome["error"])
    source_id, _, entry = item_id.partition("/")
    selected = source_by_id(rows, source_id)
    try:
        current_rows = load_sources(_current_settings())
    except Exception as exc:  # an unreadable policy decides nothing: the item stays pending
        raise SkillInstallError("source_unread", "The settings could not be read; the starter waits.") from exc
    current = source_by_id(current_rows, source_id)
    key = source_key(current) if current else None
    if (reset_id or key == "builtin") and starter_uninstall_recorded(drive_root, item_id, reset_id, key):
        outcome = _uninstalled_outcome(entry)  # the marker's note may have been interrupted
        raise SkillInstallError(outcome["code"], outcome["error"])
    if (current or selected) and (not current or not selected or not source_key(selected)
                                  or source_key(current) != source_key(selected)
                                  or current.get("part") != selected.get("part")):
        raise SkillInstallError("source_unread", "The selected source changed while its starter list was being read.")
    if refused := _identity_refusal(marker.get("selected_sources") or {}, current_rows, item_id):
        raise SkillInstallError(refused["code"], refused["error"])  # never from a source view the owner did not tick
    consented = source_id == BUILTIN_ID and reset_builtin_card_consented(marker, entry, reset_id)
    explicit = bool(reset_id and ((marker.get("origin") == "onboarding" and marker.get("reset_reselect") is True)
                                  or consented))
    check_selected = None
    if current and current["kind"] == "builtin":
        from ouroboros.skill_builtin import automatic_name_check

        check_selected = partial(name_check or automatic_name_check(drive_root), source_id)
    result = install_item(drive_root, item_id, actor="owner", reason="starter skills", turn_on_when_ready=turn_on,
                          rows=current_rows, repo_dir=repo_dir, starter_reset_id=reset_id, starter_adopt=explicit,
                          starter_name_check=check_selected)
    name = str(result.get("name") or "")
    if reset_id:
        result = {**result, "starter_reset_id": reset_id}
    held = read_install_record(drive_root, name) or {} if result.get("already_installed") and reset_id else {}
    if held.get("converted_from") in {".ouroboroshub.json", ".seed-origin"}:
        # Defaults cannot turn a legacy sidecar into a post-Reset installation: the record stays as it is (its own
        # basis, never accepted or switched here), and the marker says so rather than "installed".
        return {**result, "not_adopted": True, "basis": str(held.get("basis") or "")}
    if result.get("already_installed") and turn_on and name \
            and not (skill_state_dir_path(drive_root, name) / "enabled.json").exists():
        update_install_record(drive_root, name, turn_on_when_ready=True)
        result = {**result, "turn_on": accept_and_turn_on(drive_root, name, repo_dir=repo_dir).get("turn_on", "")}
    return result


def _install_one(drive_root: pathlib.Path, item_id: str, rows: List[Dict[str, Any]],
                 repo_dir: Optional[pathlib.Path], reset_id: str = "",
                 name_check: Optional[Callable[[str, str], str]] = None) -> Dict[str, Any]:
    from ouroboros.config import get_starter_skills_turn_on
    from ouroboros.skill_source_install import SkillInstallError, run_in_lane, start_review

    try:
        result = run_in_lane(drive_root, "install", item_id, lambda: _install_ticked(
            drive_root, item_id, rows, repo_dir, get_starter_skills_turn_on(), reset_id, name_check),
            message=f"Installing starter skill {item_id}")
    except SkillInstallError as exc:
        status = ("pending" if exc.code in _RETRY_CODES
                  else "skipped" if exc.code in {"name_taken", "owner_uninstalled", "uninstall_source_unknown"}
                  else "failed")
        return {"status": status, "code": exc.code, "error": str(exc)[:300]}
    except Exception as exc:
        return {"status": "pending", "code": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}
    name = str(result.get("name") or "")
    if result.get("not_adopted"):
        return {"status": "skipped", "code": "retained_not_adopted", "name": name, "basis": result.get("basis", ""),
                "error": "A copy kept from before the Reset was left as it is; nothing was accepted or turned on."}
    if result.get("needs_review"):
        digest = str(result.get("digest") or "")
        thread = start_review(drive_root, name, digest=digest, repo_dir=repo_dir,
                              expected_update=result.get("pending_update"))
        # A Reset landing is done only once its review job is durably recorded for exactly this release; a stop
        # before that leaves the item pending, and the next start resumes the landing instead of skipping review.
        if result.get("starter_reset_id") and not _review_recorded(drive_root, name, digest, thread):
            return {"status": "pending", "code": "review_handoff", "name": name, "basis": result.get("basis", ""),
                    "error": "The review of this release has not been recorded yet; a later start continues it."}
    return {"status": "installed", "name": name, "basis": result.get("basis", "")}


def _uninstalled_outcome(name: str, fact: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if (fact or {}).get("unproven"):  # an uninstalled copy's slug, its registry unrecorded: never guessed either way
        return {"status": "skipped", "code": "uninstall_source_unknown", "name": name,
                "error": "A copy of this skill was uninstalled during setup and its source was not recorded, so it is "
                         "not installed automatically. Install it from Extensions › Skills if you want it."}
    return {"status": "skipped", "code": "owner_uninstalled", "name": name,
            "error": "The owner uninstalled this skill; setup will not install it again."}


def _withdrawn_choice(marker: Dict[str, Any], item_id: str) -> str:
    """The folder name whose owner uninstall withdrew the current starter's choice, else empty."""
    fact = (marker.get("withdrawn") or {}).get(item_id)
    return str(fact.get("name") or item_id) if isinstance(fact, dict) and fact.get("reset_id") == marker.get(
        "reset_id", "") else ""


def _keep_withdrawn(current: Dict[str, Any], fields: Dict[str, Any]) -> Dict[str, Any]:
    """A results write (a run in flight saving its own copy) never revives a choice an uninstall withdrew."""
    if not isinstance(fields.get("results"), dict) or not current.get("withdrawn"):
        return fields
    merged = {**current, **fields}
    kept = {item: _uninstalled_outcome(name, merged["withdrawn"][item]) for item in merged["withdrawn"] or {}
            if (name := _withdrawn_choice(merged, item))}
    return {**fields, "results": {**fields["results"], **kept}} if kept else fields


def _withdrawn_kept(marker: Dict[str, Any]) -> Dict[str, Any]:
    """What a newly queued list of the same Reset starts from: the choices an owner uninstall already withdrew stay
    withdrawn (and settled as such), never reset to an empty note; another Reset's facts are dropped."""
    kept = {item: dict(marker["withdrawn"][item]) for item in marker.get("withdrawn") or {}
            if _withdrawn_choice(marker, item)}
    return {"withdrawn": kept,
            "results": {item: _uninstalled_outcome(_withdrawn_choice(marker, item), kept[item]) for item in kept}}


def _choices_removed(marker: Dict[str, Any], name: str, removed: Optional[Dict[str, Any]],
                     rows: List[Dict[str, Any]], selection: Optional[Dict[str, Any]] = None,
                     *, configured: Optional[List[str]] = None) -> tuple:
    """This Reset's unsettled choices an owner uninstall of folder ``name`` removes: the item its removed record
    names (also before its first outcome), a default of its source and entry before the list was read (an Official
    item also for a Community record of the same view), one whose outcome named that folder,
    and that folder's or the removed record's entry from the same source in another view (Community for Official: one
    ``source_key``; a registry slug whatever folder it landed in).
    A namesake from another source stays chosen, also under the same id or folder name: one whose bound source is known
    and differs from the removed record's (``proven_other``). ``selection`` is the choice a Finish committed while the
    marker is still fresh (not yet queued): its ids and views stand for the list. A removed record that proves its
    registry matches exactly its slug from that registry, never another slug that only shares the folder's name.
    Returns ``(items, deferred)``: ``deferred`` are the choices of an ``unproven`` copy's entry that may be that copy
    (``removed_identity``): of its kind of source or an unknown one, never one whose source is proven to be of another
    kind or repository address."""
    from ouroboros.skill_sources import BUILTIN_ID, source_by_id, source_key
    from ouroboros.skill_uninstall_state import removed_starter_view, repository_key

    named, key = removed_starter_view(removed)
    results, views = marker.get("results") or {}, marker.get("selected_sources") or {}
    requested, resolve = marker.get("requested") or [], marker.get("resolve_default")
    if selection is not None:
        requested, resolve, views = selection["ids"] or [], selection["ids"] is None, selection.get("sources") or {}

    def bound_key(item: str) -> Optional[str]:
        view = views.get(item.partition("/")[0])
        row = source_by_id(rows, item.partition("/")[0]) if not isinstance(view, dict) else None
        return (view.get("key") or None) if isinstance(view, dict) else source_key(row) if row else None

    def proven_other(item: str) -> bool:
        return bool(key and bound_key(item) and bound_key(item) != key)

    native_target = str((removed or {}).get("native_target") or "")
    entry = str((removed or {}).get("entry") or native_target)
    registry = bool(key) and ((removed or {}).get("source") or {}).get("kind") == "registry" and bool(entry)
    # A proven registry's slug is not its folder, and a choice may name it without its author.
    entries = {entry, entry.rpartition("/")[2]} if registry else {name, entry} - {""}
    unproven = (removed or {}).get("unproven") or {}
    repo = repository_key(unproven)
    kind = {"registry": "registry:", "hub": "git:", "git": "git:"}.get(str(unproven.get("kind"))) if entry else None

    def same_view(item: str) -> bool:
        return bool(key) and item.partition("/")[2] in entries and bound_key(item) == key

    def may_be(item: str) -> bool:
        bound = bound_key(item)
        return not bound or bound.startswith(str(kind)) and not (repo and any(
            repository_key(row) not in (None, repo) and source_key(row) == bound for row in rows))

    early = []
    if resolve:  # chosen by settings, or any default source's item of this entry, before the worker writes requested
        early = configured if configured is not None else [f"{row['id']}/{entry}" for row in rows if entry and (
            row["kind"] == "builtin" or row.get("part") == "official")]
    unsettled = [item for item in dict.fromkeys([*requested, *results, *early])
                 if (results.get(item) or {}).get("status") not in {"installed", "skipped", "failed"}]
    if native_target:
        builtin_key = source_key({"kind": "builtin"})
        return [item for item in unsettled if item.partition("/")[2] == native_target and (
            bound_key(item) == builtin_key or item == f"{BUILTIN_ID}/{native_target}" and bound_key(item) is None)], []
    items = [item for item in unsettled if not proven_other(item) and (
        item == named or same_view(item) or not (registry or kind) and (results.get(item) or {}).get("name") == name)]
    deferred = [item for item in unsettled
                if kind and item not in items and item.partition("/")[2] == entry and may_be(item)]
    return items, deferred


def _uninstall_reads(drive_root: pathlib.Path, removed: Optional[Dict[str, Any]]) -> tuple:
    """Read source views before locking the marker when a Reset or a pending built-in list can withdraw a choice."""
    from ouroboros.skill_sources import WHOLE_LIST_ID, load_sources, unusable_sources
    from ouroboros.skill_uninstall_state import removed_starter_view

    try:
        marker = read_marker(drive_root)
        if not marker.get("reset_id") and not (marker.get("state") in {"pending", "running"} and (
                (removed or {}).get("native_target") or removed_starter_view(removed)[1] == "builtin")):
            return [], None  # a newly opened choice the locked read finds was not read for: unknown

        settings = _current_settings()
        if any(row["id"] == WHOLE_LIST_ID for row in unusable_sources(settings)):
            return [], None  # no withdrawal by a source list nobody can read
        return (load_sources(settings) if removed else []), settings
    except Exception:  # noqa: BLE001
        return [], None


def _fresh_choice(drive_root: pathlib.Path, marker: Dict[str, Any],
                  settings: Optional[Dict[str, Any]]) -> tuple:
    """A fresh confirmed Reset offer's committed choice and whether it is known: ``(selection, True)``, ``(None,
    True)`` where nothing of this Reset is committed (none, or another Reset's), ``(None, False)`` where the settings
    or the choice they hold for this Reset cannot be read. An offer no Reset confirmed installs nothing."""
    reset_id = marker.get("reset_id")
    if not reset_id or marker.get("state") != "fresh" or not _confirmed_reset_id(drive_root, marker):
        return None, True
    if settings is None:
        return None, False
    raw = settings.get(RESET_SELECTION_SETTING)
    if not raw:
        return None, True
    if selection := _committed_selection(settings, reset_id):
        return selection, True
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else None
    except ValueError:
        parsed = None
    other = isinstance(parsed, dict) and isinstance(parsed.get("reset_id"), str) and parsed["reset_id"] != reset_id
    return None, other


def _withdrawal(drive_root: pathlib.Path, marker: Dict[str, Any], name: str, removed: Optional[Dict[str, Any]],
                rows: List[Dict[str, Any]], settings: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The scope and withdrawn items for an owner uninstall. Outside Reset this only covers pending built-ins.
    Under Reset it also covers a choice Finish committed while the marker is fresh. An unproven choice waits for the owner's own install;
    ``{"unknown": True}`` means the choice could not be read, not that there was none."""
    reset_id, state = marker.get("reset_id"), marker.get("state")
    if not reset_id:
        from ouroboros.skill_uninstall_state import removed_starter_view

        scope = {"scope": ("", False)}
        if state not in {"pending", "running"} or not (
                (removed or {}).get("native_target") or removed_starter_view(removed)[1] == "builtin"):
            return scope
        if settings is None:
            return {"unknown": True}
        configured = starter_ids(drive_root, settings) if settings.get(STARTER_SETTING, "") != "" else None
        items, _ = _choices_removed(marker, name, removed, rows, configured=configured)
        if items:
            scope.update(items=items, withdrawn={**_withdrawn_kept(marker)["withdrawn"],
                                                **dict.fromkeys(items, {"name": name, "reset_id": ""})})
        return scope
    selection, known = _fresh_choice(drive_root, marker, settings)
    if not known or (reset_id and state in {"pending", "running"} and settings is None):
        return {"unknown": True}  # an unread choice, including configured defaults, cannot be withdrawn safely
    scope = (str(reset_id or ""), bool(reset_id and state == "fresh" and selection is None))
    if state not in {"pending", "running"} and selection is None:
        return {"scope": scope}
    configured = (starter_ids(drive_root, settings)
                  if settings is not None and settings.get(STARTER_SETTING, "") != "" else None)
    items, deferred = _choices_removed(marker, name, removed, rows, selection, configured=configured)
    if not items and not deferred:
        return {"scope": scope}
    fact = {"name": name, "reset_id": reset_id}  # another Reset's facts are dropped, never grown
    return {"scope": scope, "items": [*items, *deferred],
            "withdrawn": {**{item: {**fact, "unproven": True} for item in deferred},  # an earlier fact stands
                          **_withdrawn_kept(marker)["withdrawn"], **{item: fact for item in items}}}


def withdraw_before_uninstall(drive_root: pathlib.Path, name: str,
                              removed: Optional[Dict[str, Any]] = None) -> Optional[tuple[str, bool]]:
    """Before any file goes, withdraw matching starter choices with a fsynced marker write. A stop before
    ``write_uninstall_tombstone`` (which records only confirmed removal) cannot revive a withdrawn choice.
    ``removed``: what names the copy (``removed_identity``); the choices that may be an unproven
    one are deferred. Outcomes, cards and the mark wait for the removal (``after_owner_uninstall``).
    Returns ``(reset_id, before_choice)`` from this read (empty id outside a Reset), or ``None`` if the choice or
    its durable withdrawal could not be established. In that case the caller removes nothing. An interrupted
    removal leaves the choice withdrawn but records no payload removal. Never raises."""
    try:
        from ouroboros.skill_uninstall_state import removed_starter_view

        rows, settings = _uninstall_reads(drive_root, removed)  # before the marker's lock, as every writer
        with _MARKER_LOCK:
            marker = strict_marker(drive_root)
            if marker is None:  # a pending built-in choice or Reset may still stand; do not remove first
                needs_choice = (removed or {}).get("native_target") or removed_starter_view(removed)[1] == "builtin"
                return None if needs_choice or _earlier_reset(pathlib.Path(drive_root)) else ("", False)
            withdrawal = _withdrawal(drive_root, marker, name, removed, rows, settings)
            if withdrawal.get("unknown"):
                return None
            if withdrawal.get("withdrawn"):
                _publish_marker(drive_root, {**marker, "withdrawn": withdrawal["withdrawn"]}, fsync=True)
            return withdrawal["scope"]
    except Exception:  # noqa: BLE001 — an unfinished decision proves nothing: nothing is removed
        log.warning("The starter list could not withdraw %s before its uninstall", name, exc_info=True)
        return None


def after_owner_uninstall(drive_root: pathlib.Path, name: str, removed: Optional[Dict[str, Any]] = None, *,
                          bucket: str = "", starter_scope: Optional[tuple[str, bool]] = None) -> None:
    """Settle a confirmed uninstall's withdrawals and retire its cards. A captured scope never withdraws a choice
    again or alters a later Finish or another Reset. Without it, keep the existing direct-call behavior. Never raises."""
    from ouroboros.onboarding_connections import cancel_unsaved_draft, retire_uninstalled_cards

    rows, settings = _uninstall_reads(drive_root, removed) if starter_scope is None else ([], None)

    def in_scope(marker: Dict[str, Any]) -> bool:
        return starter_scope is None or starter_scope == (marker.get("reset_id") or "", False)

    def change(marker: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not in_scope(marker):
            return None
        withdrawal = (_withdrawal(drive_root, marker, name, removed, rows, settings)
                      if starter_scope is None else {})
        withdrawn = withdrawal.get("withdrawn") or marker.get("withdrawn") or {}
        fields = retire_uninstalled_cards(marker, name, removed, withdrawn, bucket=bucket)
        if withdrawal.get("withdrawn"):
            fields["withdrawn"] = withdrawn
        # An item already withdrawn before removal must also get its terminal outcome.
        settle = [*(withdrawal.get("items") or []),
                  *(item for item in withdrawn if _withdrawn_choice({**marker, "withdrawn": withdrawn}, item) == name
                    and ((marker.get("results") or {}).get(item) or {}).get("status") not in {
                        "installed", "skipped", "failed"})]
        if settle and marker.get("state") in {"pending", "running"}:
            fields["results"] = {**(marker.get("results") or {}),
                                 **{item: _uninstalled_outcome(name, withdrawn[item]) for item in settle}}
        return fields or None

    try:
        noted = update_marker(drive_root, change, fsync=True)
        if in_scope(noted) and noted.get("pending_connections") is not None:
            cancel_unsaved_draft(drive_root)  # one no Finish saved demands no link of the owner's own later install
    except Exception:  # noqa: BLE001
        log.warning("The starter list could not note the uninstall of %s", name, exc_info=True)


_REVIEW_HANDOFF_WAIT_SEC = 120.0


def _review_recorded(drive_root: pathlib.Path, name: str, digest: str, thread: threading.Thread) -> bool:
    """Wait for durable handoff while the review worker can still record it."""
    from ouroboros.skill_review_runner import review_job_recorded

    deadline = time.monotonic() + _REVIEW_HANDOFF_WAIT_SEC
    while thread.is_alive():
        if review_job_recorded(drive_root, name, digest):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        thread.join(min(remaining, 0.25))
    return review_job_recorded(drive_root, name, digest)


def _builtin_choice_views(ids: List[str], builtin_ids: set[str]) -> Dict[str, Any]:
    return {source_id: {"key": "builtin", "part": ""} for item in ids
            if (source_id := item.partition("/")[0]) in builtin_ids}


def _identity_refusal(views: Dict[str, Any], rows: List[Dict[str, Any]], item_id: str) -> Optional[Dict[str, Any]]:
    """The outcome of a chosen item whose source is not the view Finish bound (``selected_sources``), else None."""
    from ouroboros.skill_sources import source_by_id, source_key

    view, row = views.get(item_id.partition("/")[0]), source_by_id(rows, item_id.partition("/")[0])
    if isinstance(view, dict) and view.get("unverified"):
        return {"status": "failed", "code": "source_unverified", "error": "The setup page that chose this skill did "
                "not say which source it showed; it is not installed automatically. Install it from Extensions › "
                "Skills."}
    if not isinstance(view, dict) or (row and not view.get("unresolved") and view.get("key") == source_key(row)
                                      and view.get("part", "") == (row.get("part") or "")):
        return None
    if view.get("key") == "builtin":
        return {"status": "pending", "code": "source_unread",
                "error": "The selected built-in source is unavailable; the starter waits."}
    return {"status": "failed", "code": "source_unresolved", "error": "No source had this id when the skill was chosen "
            "at Finish; it is not installed automatically."} if view.get("unresolved") else {
        "status": "failed", "code": "source_changed", "error": "The source this skill was chosen from has changed."}


def _onboarding_defaults(offer: List[Dict[str, Any]], settings: Dict[str, Any], supported: set[frozenset[str]],
                         requested: set[str], skipped: set[str]) -> List[str]:
    """Resolve only new choices; a previously unticked voice is not an unread Hub row."""
    chosen = []
    for item in offer:
        item_id = item["id"]
        if not item.get("recommended") or item_id in skipped:
            continue
        if item_id in requested or _voice_default_ticked(_voice_default_keys(item, settings, supported)):
            chosen.append(item_id)
        else:
            skipped.add(item_id)
    return chosen


def run_starter(drive_root: pathlib.Path, ids: Optional[List[str]], *, origin: str,
                repo_dir: Optional[pathlib.Path] = None, expected_reset_id: Optional[str] = None) -> Dict[str, Any]:
    """Install ``ids`` once (blocking; callers run it in the background). Returns the marker.

    ``None`` uses the configured list or resolves defaults as sources are read. A missing source leaves
    the run pending so a later start can add newly read defaults without revisiting settled voice choices.
    """
    from ouroboros.skill_builtin import automatic_name_check
    from ouroboros.skill_source_catalog import read_snapshot, refresh_source
    from ouroboros.skill_sources import load_sources, source_by_id

    with _LOCK:
        prior = _writable_marker(drive_root)
        opened = prior
        reset_id = prior.get("reset_id", "")
        if expected_reset_id is not None and reset_id != expected_reset_id:
            return prior
        retrying = _start_state(drive_root, prior) in {"running", "pending"}
        if reset_id and not retrying:
            return prior
        if retrying and (reset_id or "requested" in prior):
            ids = None if prior.get("resolve_default") else list(prior.get("requested") or [])
            origin = str(prior.get("origin") or origin)

        def begin(**fields: Any) -> tuple[Dict[str, Any], bool]:
            wrote = False

            def change(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
                nonlocal wrote
                keys = ("state", "reset_id", "origin", "requested", "resolve_default")
                if any(current.get(key) != opened.get(key) for key in keys):
                    return None  # Finish or another setup generation chose while the settings were being read
                if "defaults_offered" in fields:
                    fields["defaults_offered"] = sorted(set(current.get("defaults_offered") or [])
                                                        .union(fields["defaults_offered"]))
                wrote = True
                return fields

            marker = update_marker(drive_root, change, fsync=True)
            return marker, wrote

        try:
            settings = _current_settings()
        except Exception:  # an unreadable policy: nothing is chosen from defaults; a later start reads it again
            log.warning("Starter skills wait: the settings could not be read", exc_info=True)
            if retrying:
                return begin(state="pending")[0]
            return begin(state="pending", origin=origin, requested=list(ids or []), resolve_default=ids is None,
                         defaults_offered=_presented_defaults(repo_dir))[0]
        rows = load_sources(settings)
        prior_offers = prior.get("defaults_offered")
        defaults = ids is None and settings.get(STARTER_SETTING, "") == ""
        builtin_rows = [row for row in rows if row["kind"] == "builtin"]
        voice_defaults = defaults and origin == "onboarding"
        if voice_defaults:
            if (prior.get("origin") != origin or prior.get("state") not in {"running", "pending"}
                    or not prior.get("resolve_default")):
                prior = {}
            retained = dict.fromkeys(prior.get("requested") or [])
            skipped = set(prior.get("voice_defaults_skipped") or [])
            offer = _offer(drive_root, builtin_rows, repo_dir)
            supported = _voice_credential_sets(offer, {row["id"] for row in builtin_rows})
            chosen = _onboarding_defaults(offer, settings, supported, set(retained), skipped)
        else:
            chosen = list(ids) if ids is not None else starter_ids(drive_root, settings, builtin_rows, repo_dir=repo_dir)

        def save(**fields: Any) -> Dict[str, Any]:
            return _write_marker(drive_root, expected_reset_id=reset_id, **fields)

        # A frozen list only speaks for the bundle represented when it was chosen, never the bundle at retry.
        offer = {}
        if defaults or prior_offers is None:
            presented = _presented_defaults(repo_dir)
            if retrying and not defaults:  # an old frozen marker lacking an offer can prove only its own ticks
                presented = [name for name in presented if f"builtin/{name}" in chosen]
            offer = {"defaults_offered": sorted(set(prior_offers or []).union(presented))}
        # Until the refresh finishes, keep the prior defaults so a crash preserves outstanding choices.
        requested = list(dict.fromkeys([*chosen, *(prior.get("requested") or [])])) if defaults else chosen
        builtin_ids = {row["id"] for row in builtin_rows}
        views = _builtin_choice_views(requested, builtin_ids) if not defaults else {}
        views.update(prior.get("selected_sources") or {})
        if views:
            offer["selected_sources"] = views
        marker, began = begin(**offer, state="running", origin=origin, requested=requested, resolve_default=defaults,
                              **({"voice_defaults_skipped": sorted(skipped)} if voice_defaults else {}))
        if not began:
            return marker
        results = dict(marker.get("results") or {})
        views = marker.get("selected_sources") or {}
        for item_id in chosen:  # before any refresh: a source Finish never saw is neither read nor installed from
            if (results.get(item_id) or {}).get("status") not in {"installed", "skipped", "failed"} \
                    and (refused := _identity_refusal(views, rows, item_id)):
                results[item_id] = refused
        builtin_ids.update(source_id for source_id, view in views.items()
                           if isinstance(view, dict) and view.get("key") == "builtin")
        check_name = automatic_name_check(drive_root)

        def install(item_id: str) -> None:
            if (results.get(item_id) or {}).get("status") not in {"installed", "skipped", "failed"}:
                results[item_id] = _install_one(drive_root, item_id, rows, repo_dir, reset_id,
                                                check_name if item_id.partition("/")[0] in builtin_ids else None)
                save(results=results)

        for item_id in chosen:
            if item_id.partition("/")[0] in builtin_ids:
                install(item_id)
        fetched = {}
        outstanding = [item for item in chosen
                       if item.partition("/")[0] not in builtin_ids
                       and (results.get(item) or {}).get("status") not in {"installed", "skipped", "failed"}]
        for row in rows:
            # Only a row that can give a default (an Official Hub part) or holds a choice still to install is read.
            gives_default = defaults and row["kind"] == "hub" and row.get("part") == "official"
            if row["kind"] in {"hub", "git"} and (
                    gives_default or any(i.startswith(row["id"] + "/") for i in outstanding)):
                meta = refresh_source(drive_root, row)
                # A failed or busy refresh (``update_clone``: ``error`` or ``busy``) leaves an older snapshot
                # behind: never admit from it; anything but a fetched meta counts as unread and retries later.
                fresh = isinstance(meta, dict) and not meta.get("busy") and not meta.get("error")
                fetched[row["id"]] = read_snapshot(drive_root, row) if fresh else None
        unread = {row_id for row_id, snapshot in fetched.items() if snapshot is None}
        if defaults:
            remote = _offer(drive_root, [row for row in rows if row["id"] in fetched], repo_dir, snapshots=fetched)
            if voice_defaults:
                chosen += _onboarding_defaults(remote, settings, supported, set(retained), skipped)
            else:
                chosen.extend(item["id"] for item in remote if item.get("recommended"))
            # Preserve decisions about successfully installed items and prior choices from unread sources.
            # Once a successful read drops a recommendation, its unfinished default no longer needs a retry.
            chosen.extend(item for item in prior.get("requested") or []
                          if (results.get(item) or {}).get("status") in {"installed", "skipped", "failed"}
                          or item.partition("/")[0] in unread)
            chosen = list(dict.fromkeys(chosen))
            results = {item: result for item, result in results.items()
                       if item in chosen or result.get("status") != "pending" or item.partition("/")[0] in unread}
        saved = save(requested=chosen, results=results,
                     **({"voice_defaults_skipped": sorted(skipped)} if voice_defaults else {}))
        if saved.get("reset_id", "") != reset_id:
            return saved
        for item_id in chosen:
            if (results.get(item_id) or {}).get("status") in {"installed", "skipped", "failed"}:
                continue
            if item_id.partition("/")[0] in builtin_ids:
                continue  # these were already read/attempted before the network pass; pending means next retry
            row = source_by_id(rows, item_id.partition("/")[0])
            if row is not None and row["id"] in unread:
                results[item_id] = {"status": "pending", "code": "source_unread",
                                    "error": f"{row['name']} could not be read yet"}
                continue
            install(item_id)
        saved = save(results=results)
        if saved.get("reset_id", "") != reset_id:
            return saved
        results = dict(saved.get("results") or {})  # an uninstall meanwhile settled its withdrawn choice
        pending = [item for item, value in results.items() if value.get("status") == "pending"]
        waiting = bool(pending) or (defaults and bool(unread))
        return save(state="pending" if waiting else "done", results=results)


def schedule_starter(drive_root: pathlib.Path, ids: Optional[List[str]], *, origin: str,
                     repo_dir: Optional[pathlib.Path] = None, expected_reset_id: str = "") -> threading.Thread:

    def _run() -> None:
        try:
            run_starter(drive_root, ids, origin=origin, repo_dir=repo_dir, expected_reset_id=expected_reset_id)
        except Exception:
            log.warning("Starter skill installation failed", exc_info=True)
        from ouroboros.onboarding_connections import settle

        settle(drive_root)  # a card whose skill is now installed: its one post (never raises)

    thread = threading.Thread(target=_run, daemon=True, name="starter-skills")
    with _THREADS_LOCK:
        _THREADS.difference_update([old for old in _THREADS if not old.is_alive()])
        _THREADS.add(thread)
        try:
            thread.start()
        except Exception:
            _THREADS.discard(thread)
            raise
    return thread


def join_starters(timeout: float = 60.0) -> bool:
    """Join scheduled starters within one deadline; return whether this owner is idle."""
    deadline = time.monotonic() + timeout
    with _THREADS_LOCK:
        threads = list(_THREADS)
    for thread in threads:
        thread.join(max(0.0, deadline - time.monotonic()))
    with _THREADS_LOCK:
        _THREADS.difference_update([thread for thread in _THREADS if not thread.is_alive()])
        return not _THREADS


def _existing_install(drive_root: pathlib.Path, settings: Dict[str, Any]) -> bool:
    """Evidence this data root ran before starter skills existed (an upgrade)."""
    root = pathlib.Path(drive_root)
    if str(settings.get("OUROBOROS_ONBOARDING_COMPLETED_AT") or "").strip():
        return True
    if (root / "skills" / "native" / ".bootstrap-seed-complete").exists():
        return True
    state_skills = root / "state" / "skills"
    return (state_skills.is_dir() and any(state_skills.iterdir())) or _earlier_reset(root)


def _earlier_reset(drive_root: pathlib.Path) -> bool:
    """A completed owner Reset's receipt: this root lived before, even when the Reset cleared every other trace.
    Only a Reset that wrote its own offer marker opens a new choice (``_confirmed_reset_id``)."""
    from supervisor.state_initialization import reset_status

    return reset_status(drive_root).get("status") == "complete"


def _confirmed_reset_id(drive_root: pathlib.Path, marker: Dict[str, Any]) -> str:
    """Require an offer minted by this Reset and positive proof that its cleanup finished."""
    from ouroboros.launch_roots import read_witness, reset_receipt

    reset_id = marker.get("reset_id")
    if not isinstance(reset_id, str) or not reset_id:
        return ""
    status, witness = read_witness(drive_root)
    return reset_id if (status == "ok" and witness.get("origin") == "owner_reset"
                        and witness.get("initialization_id") == reset_id and reset_receipt(witness)) else ""


def _start_state(drive_root: pathlib.Path, marker: Dict[str, Any]) -> str:
    if marker.get("reset_id") and not _confirmed_reset_id(drive_root, marker):
        return "upgrade"  # a prepared marker alone (interrupted Reset) opens no choice
    return str(marker.get("state") or "")


def reset_selection_for_completion(drive_root: pathlib.Path, old_settings: Dict[str, Any],
                                   ids: Optional[List[str]], *, settings: Optional[Dict[str, Any]] = None,
                                   shown: Optional[Dict[str, str]] = None) -> str:
    """The first setup after this Reset binds its choice in the existing settings transaction; the first committed
    selection wins over any later completion. An explicit choice keeps the exact source view of each ticked item
    (its ``source_key`` and part, from the document this write commits: ``settings``); trust is read at install.
    ``shown`` is the view the page showed for each tick (``starter_sources``; the caller refused a changed one, so it
    equals the bound view). A page that sent none (an older page) cannot say which source it showed: a built-in tick
    binds the one fixed built-in source, any other tick is bound ``unverified`` and never installed automatically."""
    from ouroboros.skill_sources import BUILTIN_ID, load_sources, source_by_id, source_key

    if committed := str(old_settings.get(RESET_SELECTION_SETTING) or ""):
        return committed
    marker = read_marker(drive_root)
    if (marker.get("state") == "fresh" and not old_settings.get("OUROBOROS_ONBOARDING_COMPLETED_AT")
            and (reset_id := _confirmed_reset_id(drive_root, marker))):
        chosen: Dict[str, Any] = {"reset_id": reset_id, "ids": ids}
        if ids:
            rows = load_sources(settings if settings is not None else old_settings)
            views = {}
            for source_id in dict.fromkeys(item.partition("/")[0] for item in ids):
                row = source_by_id(rows, source_id)
                # An id no source row resolves at Finish is bound as unresolved: a source added later under that id
                # never installs it automatically. A known source that is merely offline keeps its key and retries.
                views[source_id] = ({"key": source_key(row), "part": row.get("part") or ""} if row is not None
                                    else {"key": "", "part": "", "unresolved": True})
                if shown is None and row is not None and source_id != BUILTIN_ID:
                    views[source_id]["unverified"] = True  # the page did not say this was the source it showed
            chosen["sources"] = views
        return json.dumps(chosen, ensure_ascii=False, separators=(",", ":"))
    return ""


def reset_governs(drive_root: pathlib.Path, settings: Optional[Dict[str, Any]] = None) -> bool:
    """Whether a Reset decides this root's starter choice and cards: its offer marker, or (when that marker was
    lost) the durable Reset receipt or a committed Reset selection. Never the ordinary first-setup branch then."""
    try:
        if read_marker(drive_root).get("reset_id"):
            return True
    except Exception:  # noqa: BLE001 — an unreadable marker proves nothing ordinary
        return True
    return bool((settings or {}).get(RESET_SELECTION_SETTING)) or _earlier_reset(pathlib.Path(drive_root))


def _committed_selection(settings: Dict[str, Any], reset_id: str) -> Optional[Dict[str, Any]]:
    try:
        selection = json.loads(settings.get(RESET_SELECTION_SETTING) or "null")
    except (TypeError, ValueError):
        return None
    if not isinstance(selection, dict) or selection.get("reset_id") != reset_id or "ids" not in selection:
        return None
    ids, views = selection["ids"], selection.get("sources")
    if views is not None and not (isinstance(views, dict) and all(
            isinstance(view, dict) for view in views.values())):
        return None  # a malformed view decides nothing: read as unknown, never as no view
    return selection if ids is None or isinstance(ids, list) and all(isinstance(i, str) for i in ids) else None


def _queue_reset_selection(drive_root: pathlib.Path, settings: Dict[str, Any],
                           repo_dir: Optional[pathlib.Path]) -> str:
    """Use only the exact choice the completion committed, not its draft or the Reset's origin alone. The staged cards
    are activated where ``settings`` names their receipt; they are dropped only by ``cancel_unsaved_draft``."""
    from ouroboros.onboarding_connections import cancel_unsaved_draft, committed_reset_cards

    with _MARKER_LOCK:
        marker = _writable_marker(drive_root)
        state = _start_state(drive_root, marker)
        if state != "fresh" or not marker.get("reset_id") or not settings.get("OUROBOROS_ONBOARDING_COMPLETED_AT"):
            return state
        selection = _committed_selection(settings, marker["reset_id"])
        if selection is None:
            return state
        ids = selection["ids"]
        cards = committed_reset_cards(marker, selection)
        cards = cards if "connections" in cards else {}
        state = "done" if ids == [] else "pending"
        # Presenting these built-ins consumes their default offer, including when all were unticked.
        offered = sorted(set(marker.get("defaults_offered") or []) | set(_presented_defaults(repo_dir)))
        _publish_marker(drive_root, {**marker, **cards,
                                     "state": state, "origin": "onboarding", "requested": ids or [],
                                     "resolve_default": ids is None, "reset_reselect": ids is not None,
                                     "selected_sources": selection.get("sources") or {},
                                     "defaults_offered": offered, **_withdrawn_kept(marker)}, fsync=True)
    if marker.get("pending_connections") is not None and not cards:
        cancel_unsaved_draft(drive_root)
    if state == "done":
        return state
    schedule_starter(drive_root, ids, origin="onboarding", repo_dir=repo_dir, expected_reset_id=marker["reset_id"])
    return "scheduled"


def classify_first_start(drive_root: pathlib.Path, settings: Dict[str, Any], *, expected_reset_id: Optional[str] = None) -> str:
    """Record whether this data root is new or an upgrade; call before the built-in startup work. Never raises: a
    marker that stands unread is "error", nothing written over it."""
    try:
        with _MARKER_LOCK:
            marker = _writable_marker(drive_root)
            state = _start_state(drive_root, marker)
            if expected_reset_id is not None and expected_reset_id != marker.get("reset_id", ""):
                return state
            if (state == "fresh" and marker.get("reset_id") and settings.get("OUROBOROS_ONBOARDING_COMPLETED_AT")
                    and _committed_selection(settings, marker["reset_id"]) is None):
                state = "upgrade"  # completed setup in retained settings never chose for this Reset
            elif state:
                return state
            else:
                state = "upgrade" if _existing_install(drive_root, settings) else "fresh"
            _publish_marker(drive_root, {**marker, "state": state}, fsync=True)
            return state
    except Exception:
        log.warning("Starter skill first-start classification failed", exc_info=True)
        return "error"


def at_startup(drive_root: pathlib.Path, settings: Dict[str, Any], *, provider_ready: bool,
               repo_dir: Optional[pathlib.Path] = None) -> str:
    """Startup work of skill sources after the built-in startup work: convert sidecar-era install records, then run
    the starter installer for a new install that skips onboarding, or retry what could not be fetched.
    Never raises."""
    try:
        from ouroboros.onboarding_connections import cancel_unsaved_draft, retire_marked_uninstalls
        from ouroboros.skill_install_record import convert_legacy_records
        from ouroboros.skill_source_install import settle_pending_updates_at_startup

        convert_legacy_records(drive_root)
        threading.Thread(target=settle_pending_updates_at_startup, args=(drive_root,),
                         daemon=True, name="skill-update-settle").start()
        retire_marked_uninstalls(drive_root)  # before a staged card is activated
        marker = _writable_marker(drive_root)
        if marker.get("pending_connections") is not None:
            cancel_unsaved_draft(drive_root)  # judged on the document as it stands now, never on this boot's snapshot
            marker = _writable_marker(drive_root)
        reset_id = marker.get("reset_id", "")
        state = _start_state(drive_root, marker)
        onboarded = bool(str(settings.get("OUROBOROS_ONBOARDING_COMPLETED_AT") or "").strip())
        if state == "fresh" and marker.get("reset_id") and onboarded:
            state = _queue_reset_selection(drive_root, settings, repo_dir)
            if state == "scheduled":
                return state
            if state == "fresh":
                state = classify_first_start(drive_root, settings, expected_reset_id=reset_id)
        if state == "fresh" and provider_ready and not onboarded:
            if reset_id:
                state = _claim_headless_reset(drive_root, reset_id, repo_dir)
                if state != "claimed":
                    return state
                schedule_starter(drive_root, None, origin="first_start", repo_dir=repo_dir, expected_reset_id=reset_id)
            else:
                schedule_starter(drive_root, None, origin="first_start", repo_dir=repo_dir)
            return "scheduled"
        if state in {"pending", "running"}:
            # The list and origin come from one locked read: a Finish that queued its choice after the first read
            # is retried as that choice, never as an earlier read's empty list.
            with _MARKER_LOCK:
                marker = _writable_marker(drive_root)
                state = _start_state(drive_root, marker)
            if marker.get("reset_id", "") != reset_id:
                return state
            if state in {"pending", "running"}:
                retry = None if marker.get("resolve_default") else list(marker.get("requested") or [])
                schedule_starter(drive_root, retry, origin=str(marker.get("origin") or "retry"), repo_dir=repo_dir,
                                 expected_reset_id=reset_id)
                return "retrying"
        from ouroboros.onboarding_connections import settle_later

        settle_later(drive_root)  # a card's post a stop interrupted
        return state
    except Exception:
        log.warning("Starter skill startup work failed", exc_info=True)
        return "error"


def _claim_headless_reset(drive_root: pathlib.Path, reset_id: str, repo_dir: Optional[pathlib.Path]) -> str:
    """The headless default claims a Reset's offer only under the settings writer, against the document as it is
    committed now: a Finish that committed its choice first wins (its selection is queued instead), and a Finish
    that comes later refuses its stale choice inside the same lock (``reset_claim_refusal``). "claimed" when the
    claim was published (the caller dispatches it); else the state that stands."""
    from ouroboros.config import load_settings_lock_held
    from ouroboros.gateway.owner_settings import settings_document_mutation
    from ouroboros.onboarding_connections import uncommitted_reset_draft

    try:
        with settings_document_mutation():
            try:
                committed = load_settings_lock_held(strict=True, persist_upgrades=False)
            except Exception:  # an unreadable document: nothing is claimed from a guess; the next start reads it
                log.warning("The Reset's headless starter waits: the settings could not be read", exc_info=True)
                return "fresh"
            if not str(committed.get("OUROBOROS_ONBOARDING_COMPLETED_AT") or "").strip():
                with _MARKER_LOCK:
                    current = _writable_marker(drive_root)
                    state = _start_state(drive_root, current)
                    if state != "fresh" or current.get("reset_id") != reset_id:
                        return state
                    offered = sorted(set(current.get("defaults_offered") or []) | set(_presented_defaults(repo_dir)))
                    _publish_marker(drive_root, {**current, **uncommitted_reset_draft(current, committed),
                                                "state": "pending", "origin": "first_start",
                                                "requested": [], "resolve_default": True, "reset_reselect": False,
                                                "defaults_offered": offered, **_withdrawn_kept(current)},
                                    fsync=True)
                return "claimed"
    except Exception:  # the writer stayed busy: the next start decides
        log.warning("The Reset's headless starter waits for the settings writer", exc_info=True)
        return "fresh"
    # A Finish committed first: its own choice runs (outside the writer), or none was made for this Reset.
    state = _queue_reset_selection(drive_root, committed, repo_dir)
    return classify_first_start(drive_root, committed, expected_reset_id=reset_id) if state == "fresh" else state


def reset_claim_refusal(drive_root: pathlib.Path, selection: str, old_settings: Dict[str, Any], *,
                        explicit: bool = False) -> str:
    """Inside the Finish's settings lock, read-only: a choice minted for this Reset needs the offer still open, and
    the owner's own ticks (``explicit``) that found it claimed by the headless default are refused every time, never
    applied or dropped in silence. A Finish without the Skills step's field (the reloaded wizard no longer offers the
    step) goes ahead. "" lets the write go ahead, else the refusal the completion answers with."""
    committed = str(old_settings.get(RESET_SELECTION_SETTING) or "")
    if selection and selection == committed:
        return ""
    marker = read_marker(drive_root)
    if not selection:
        claimed = (explicit and not committed and marker.get("reset_id") and marker.get("origin") == "first_start"
                   and _start_state(drive_root, marker) in {"pending", "running", "done"})
        return CLAIMED_REFUSAL if claimed else ""
    try:
        chosen = json.loads(selection)
    except ValueError:
        return ""
    if chosen.get("reset_id") == marker.get("reset_id") and _start_state(drive_root, marker) == "fresh":
        return ""
    return CLAIMED_REFUSAL


CLAIMED_REFUSAL = ("Ouroboros already started this Reset's default skills while setup was open, so the skills ticked "
                   "here cannot be applied and nothing was written. Reload this page to finish setup without the "
                   "Skills step; reloading clears what you entered in setup, so enter it again there. Add other "
                   "skills later in Extensions › Skills.")


def skills_startup(drive_root: pathlib.Path, settings: Dict[str, Any], *, provider_ready: bool) -> str:
    """The skills part of server startup: classify the data root (new install or upgrade) before the
    built-in source's startup work (identity conversion, re-seeding changed built-ins), then
    ``at_startup``."""
    from ouroboros.launcher_bootstrap import ensure_data_skills_seeded

    classify_first_start(drive_root, settings)
    ensure_data_skills_seeded()
    return at_startup(drive_root, settings, provider_ready=provider_ready)


def starter_choice_open(drive_root: pathlib.Path, settings: Dict[str, Any]) -> bool:
    """Whether a completed setup's starter ticks are honored here (``after_onboarding``): this data root's starter
    list never ran. Before startup classifies the root, the evidence ``classify_first_start`` reads decides. The
    setup's Skills step is offered only then (``settings_setup_contract.build_setup_bootstrap``). Never raises: a
    root whose evidence cannot be read offers no choice."""
    try:
        marker = _writable_marker(drive_root)  # one that stands unread is no "list never ran"
        state = _start_state(drive_root, marker)
        if marker.get("reset_id") and settings.get("OUROBOROS_ONBOARDING_COMPLETED_AT"):
            return False  # the settings write committed the choice; a worker need not have started yet
        return state not in _LIST_RAN if state else not _existing_install(drive_root, settings)
    except Exception:
        log.warning("Starter skill choice could not be judged", exc_info=True)
        return False


def after_onboarding(drive_root: pathlib.Path, ids: Optional[List[str]], *,
                     repo_dir: Optional[pathlib.Path] = None, reset_settings: Optional[Dict[str, Any]] = None) -> str:
    """Run the installer for the owner's ticks once onboarding completed (``None`` = the default list). A marker that
    stands unread raises (``MarkerUnreadable``): the completion reports the step, nothing is scheduled."""
    marker = _writable_marker(drive_root)
    if marker.get("reset_id"):
        return _queue_reset_selection(drive_root, reset_settings or {}, repo_dir)
    state = str(marker.get("state") or "")
    if state in _LIST_RAN:
        return state
    if not state and _earlier_reset(drive_root):
        return "upgrade"  # a Reset that minted no offer of its own (an older build's) opens none here either
    views = {}
    if ids and reset_settings is not None:
        from ouroboros.skill_sources import load_sources

        # Use Finish's source view, not the settings the background installer will see later.
        builtin_ids = {row["id"] for row in load_sources(reset_settings) if row["kind"] == "builtin"}
        views = _builtin_choice_views(ids, builtin_ids)
    with _MARKER_LOCK:
        marker = _writable_marker(drive_root)
        state = _start_state(drive_root, marker)
        if marker.get("reset_id") or state in _LIST_RAN:
            return state  # the owner or startup already bound a choice
        state = "done" if ids == [] else "pending"
        _publish_marker(drive_root, {**marker, "state": state, "origin": "onboarding", "requested": list(ids or []),
                                    "resolve_default": ids is None, "results": {},
                                    "defaults_offered": sorted(set(_presented_defaults(repo_dir))),
                                    **({"selected_sources": views} if views else {})}, fsync=True)
    if state == "done":
        return state
    schedule_starter(drive_root, list(ids) if ids is not None else None, origin="onboarding", repo_dir=repo_dir)
    return "scheduled"


def onboarding_skill_choices(body: Dict[str, Any], settings: Dict[str, Any]) -> Dict[str, str]:
    """Settings the wizard's starter and hub-trust choices add to the one completion write.

    ``skill_source_trust`` ({hub row id: trusted|review}) sets and confirms those rows, which writes the
    source list; ``starter_skills`` is checked here and used after the write. A malformed choice raises
    ``ValueError`` so the completion saves nothing.
    """
    from ouroboros.onboarding_connections import completion_settings

    starter = body.get("starter_skills")
    if starter is not None and (not isinstance(starter, list) or not all(isinstance(i, str) for i in starter)):
        raise ValueError("starter_skills must be a list of catalog ids.")
    shown = body.get("starter_sources")
    if shown is not None and (not isinstance(shown, dict) or not all(
            isinstance(key, str) and isinstance(value, str) for key, value in shown.items())):
        raise ValueError("starter_sources must map catalog ids to the source views the page showed.")
    cards = completion_settings(body)  # a connection card's token, in this same write (its code goes to the skill)
    trust = body.get("skill_source_trust")
    if trust in (None, {}):
        return cards
    if not isinstance(trust, dict) or any(value not in ("trusted", "review") for value in trust.values()):
        raise ValueError("skill_source_trust must map source ids to trusted or review.")
    from ouroboros.skill_sources import LOCAL_ID, SOURCES_SETTING, changed_sources, with_changed_source

    def chosen(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        for source_id, value in trust.items():
            rows = with_changed_source(rows, str(source_id), trust=value, confirmed=True)
        return rows

    return {**cards, SOURCES_SETTING: changed_sources(
        dict(settings), chosen, folder_edits=("trust", "confirmed") if LOCAL_ID in trust else ())[1]}


__all__ = [
    "CLAIMED_REFUSAL", "MARKER_FILENAME", "MarkerUnreadable", "RESET_SELECTION_SETTING", "STARTER_SETTING",
    "after_onboarding", "after_owner_uninstall", "at_startup", "classify_first_start", "default_starter_ids",
    "join_starters", "onboarding_skill_choices", "read_marker", "reset_builtin_card_consented", "reset_claim_refusal",
    "reset_governs", "reset_selection_for_completion",
    "run_starter", "schedule_starter", "skills_startup", "starter_choice_open", "starter_groups", "starter_ids",
    "strict_marker", "withdraw_before_uninstall", "write_marker",
]
