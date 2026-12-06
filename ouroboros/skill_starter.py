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
built-ins work offline, and a hub skill that could not be fetched yet is retried at a later start. A confirmed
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
from typing import Any, Callable, Dict, List, Optional

from ouroboros.utils import atomic_write_json, read_json_dict, utc_now_iso

log = logging.getLogger(__name__)

STARTER_SETTING = "OUROBOROS_STARTER_SKILLS"
RESET_SELECTION_SETTING = "OUROBOROS_ONBOARDING_RESET_STARTERS"
MARKER_FILENAME = "skill_starter.json"
_RETRY_CODES = frozenset({"fetch_failed", "source_unread", "reset_changed", "landing_pending"})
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


def _publish_marker(drive_root: pathlib.Path, marker: Dict[str, Any], *, fsync: bool) -> Dict[str, Any]:
    payload = {**marker, "schema_version": 1, "updated_at": utc_now_iso()}
    atomic_write_json(marker_path(drive_root), payload, fsync=fsync)
    return payload


def _write_marker(drive_root: pathlib.Path, *, fsync: bool = False,
                  expected_reset_id: Optional[str] = None, **fields: Any) -> Dict[str, Any]:
    with _MARKER_LOCK:
        current = read_marker(drive_root)
        if expected_reset_id is not None and current.get("reset_id", "") != expected_reset_id:
            return current
        return _publish_marker(drive_root, {**current, **_keep_withdrawn(current, fields)}, fsync=fsync)


write_marker = _write_marker  # the setup's connection cards keep their consent and outcome here too


def update_marker(drive_root: pathlib.Path, change: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]], *,
                  fsync: bool = False) -> Dict[str, Any]:
    """One read-change-write of the marker under its lock: ``change`` reads the current marker, returns fields to set."""
    with _MARKER_LOCK:
        current = read_marker(drive_root)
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
    from ouroboros.secret_masking import looks_masked_secret

    openai_key = PROVIDER_KINDS["openai"].flat_key("api_key")  # the kind table names the built-in OpenAI key

    def present(key: str) -> bool:
        value = settings.get(key)
        return (isinstance(value, str) and bool(value.strip()) and not looks_masked_secret(value)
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
    for item in offer:
        category = (item.get("category") or ["other"])[0]
        builtin = item["source_id"] in builtin_source_ids
        card = starter_connection(item["name"]) if builtin else None  # a built-in skill's declared card, if any
        writes = set(card_keys(item["name"])[1:]) if card else set()  # the code the card writes is no prerequisite
        ticked = bool(item.get("recommended")) if defaults else item["id"] in configured
        default_keys = _voice_default_keys(item, settings, supported) if voice_defaults and ticked else None
        groups.setdefault(category, []).append({
            "id": item["id"], "name": item["name"], "title": item.get("title", ""), "pitch": item.get("pitch", ""),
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


def record_defaults_offered(drive_root: pathlib.Path, names: List[str]) -> None:
    """Default-on built-ins this install was offered: no later start offers them again. Never raises."""
    try:
        done = set(read_marker(drive_root).get("defaults_offered") or [])
        if names and not set(names) <= done:
            _write_marker(drive_root, defaults_offered=sorted(done | set(names)))
    except Exception:
        log.warning("Starter skill default offer could not be recorded", exc_info=True)


def _presented_defaults(repo_dir: Optional[pathlib.Path]) -> List[str]:
    from ouroboros.skill_builtin import bundled_skills_dir, default_on_names

    return default_on_names(pathlib.Path(repo_dir) / "skills" if repo_dir is not None else bundled_skills_dir())


def _record_presented_defaults(drive_root: pathlib.Path, repo_dir: Optional[pathlib.Path]) -> None:
    """A starter choice presented the default-on built-ins (ticked by default); an untick stands."""
    record_defaults_offered(drive_root, _presented_defaults(repo_dir))


def _install_ticked(drive_root: pathlib.Path, item_id: str, rows: List[Dict[str, Any]],
                    repo_dir: Optional[pathlib.Path], turn_on: bool, reset_id: str = "") -> Dict[str, Any]:
    """One selected item in the install lane. An untouched switch may turn on; a recorded Off stays Off."""
    from ouroboros.skill_install_record import read_install_record, update_install_record
    from ouroboros.skill_loader import skill_state_dir_path
    from ouroboros.skill_source_install import SkillInstallError, accept_and_turn_on, install_item
    from ouroboros.skill_sources import BUILTIN_ID, load_sources, source_by_id, source_key
    from ouroboros.skill_uninstall_state import starter_uninstall_recorded

    marker = read_marker(drive_root)
    if (marker.get("reset_id", "") != reset_id
            or reset_id and (_confirmed_reset_id(drive_root, marker) != reset_id
                             or marker.get("state") != "running" or item_id not in (marker.get("requested") or []))):
        raise SkillInstallError("reset_changed", "This starter list no longer belongs to the confirmed Reset.")
    uninstalled = SkillInstallError("owner_uninstalled", "The owner uninstalled this skill; the Reset does not "
                                                         "install it again.")
    if reset_id and _withdrawn_choice(marker, item_id):  # read inside the lane: an uninstall queued first stands
        raise uninstalled
    source_id, _, entry = item_id.partition("/")
    selected = source_by_id(rows, source_id)
    try:
        current_rows = load_sources(_current_settings())
    except Exception as exc:  # an unreadable policy decides nothing: the item stays pending
        raise SkillInstallError("source_unread", "The settings could not be read; the starter waits.") from exc
    current = source_by_id(current_rows, source_id)
    if reset_id and starter_uninstall_recorded(drive_root, item_id, reset_id, source_key(current) if current else None):
        raise uninstalled  # its durable mark: the marker's note was cut short or predates this queued choice
    if (current or selected) and (not current or not selected or not source_key(selected)
                                  or source_key(current) != source_key(selected)
                                  or current.get("part") != selected.get("part")):
        raise SkillInstallError("source_unread", "The selected source changed while its starter list was being read.")
    if reset_id and (refused := _identity_refusal(marker.get("selected_sources") or {}, current_rows, item_id)):
        raise SkillInstallError(refused["code"], refused["error"])  # never from a source view the owner did not tick
    consented = bool(reset_id and source_id == BUILTIN_ID and any(
        isinstance(card, dict) and card.get("skill") == entry and card.get("reset_id") == reset_id
        for card in marker.get("connections") or []))  # the owner connected this built-in's card at Finish
    explicit = bool(reset_id and ((marker.get("origin") == "onboarding" and marker.get("reset_reselect") is True)
                                  or consented))
    result = install_item(drive_root, item_id, actor="owner", reason="starter skills", turn_on_when_ready=turn_on,
                          rows=current_rows, repo_dir=repo_dir, starter_reset_id=reset_id, starter_adopt=explicit)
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
                 repo_dir: Optional[pathlib.Path], reset_id: str = "") -> Dict[str, Any]:
    from ouroboros.config import get_starter_skills_turn_on
    from ouroboros.skill_source_install import SkillInstallError, run_in_lane, start_review

    try:
        result = run_in_lane(drive_root, "install", item_id, lambda: _install_ticked(
            drive_root, item_id, rows, repo_dir, get_starter_skills_turn_on(), reset_id),
            message=f"Installing starter skill {item_id}")
    except SkillInstallError as exc:
        status = ("pending" if exc.code in _RETRY_CODES
                  else "skipped" if exc.code in {"name_taken", "owner_uninstalled"} else "failed")
        return {"status": status, "code": exc.code, "error": str(exc)[:300]}
    except Exception as exc:
        return {"status": "pending", "code": "error", "error": f"{type(exc).__name__}: {exc}"[:300]}
    name = str(result.get("name") or "")
    if result.get("not_adopted"):
        return {"status": "skipped", "code": "retained_not_adopted", "name": name, "basis": result.get("basis", ""),
                "error": "A copy kept from before the Reset was left as it is; nothing was accepted or turned on."}
    if result.get("needs_review"):
        thread = start_review(drive_root, name, repo_dir=repo_dir)
        # A Reset landing is done only once its review job is durably recorded for exactly this release; a stop
        # before that leaves the item pending, and the next start resumes the landing instead of skipping review.
        if result.get("starter_reset_id") and not _review_recorded(
                drive_root, name, str(result.get("digest") or ""), thread):
            return {"status": "pending", "code": "review_handoff", "name": name, "basis": result.get("basis", ""),
                    "error": "The review of this release has not been recorded yet; a later start continues it."}
    return {"status": "installed", "name": name, "basis": result.get("basis", "")}


def _uninstalled_outcome(name: str) -> Dict[str, Any]:
    return {"status": "skipped", "code": "owner_uninstalled", "name": name,
            "error": "The owner uninstalled this skill after setup; the Reset does not install it again."}


def _withdrawn_choice(marker: Dict[str, Any], item_id: str) -> str:
    """The folder name whose owner uninstall withdrew this Reset's unsettled choice ``item_id``, else ""."""
    fact = (marker.get("withdrawn") or {}).get(item_id)
    return str(fact.get("name") or item_id) if isinstance(fact, dict) and fact.get("reset_id") == marker.get(
        "reset_id") else ""


def _keep_withdrawn(current: Dict[str, Any], fields: Dict[str, Any]) -> Dict[str, Any]:
    """A results write (a run in flight saving its own copy) never revives a choice an uninstall withdrew."""
    if not isinstance(fields.get("results"), dict) or not current.get("withdrawn"):
        return fields
    merged = {**current, **fields}
    kept = {item: _uninstalled_outcome(name) for item in merged["withdrawn"] or {}
            if (name := _withdrawn_choice(merged, item))}
    return {**fields, "results": {**fields["results"], **kept}} if kept else fields


def _choices_removed(marker: Dict[str, Any], name: str, removed: Optional[Dict[str, Any]],
                     rows: List[Dict[str, Any]]) -> List[str]:
    """This Reset's unsettled choices an owner uninstall of folder ``name`` removes: the item its removed record
    names (also before its first outcome, and a default's before it was listed), one whose outcome named that folder,
    and that folder's item from the same repository in another view (Community for Official: one ``source_key``).
    A namesake from another source stays chosen."""
    from ouroboros.skill_sources import source_by_id, source_key
    from ouroboros.skill_uninstall_state import removed_starter_view

    named, key = removed_starter_view(removed)
    results, views = marker.get("results") or {}, marker.get("selected_sources") or {}

    def same_view(item: str) -> bool:
        source_id, _, entry = item.partition("/")
        if not key or entry != name:
            return False
        view = views.get(source_id)
        row = source_by_id(rows, source_id) if not isinstance(view, dict) else None
        return (view.get("key") if isinstance(view, dict) else source_key(row) if row else None) == key

    row = source_by_id(rows, named.partition("/")[0]) if named and marker.get("resolve_default") else None  # unlisted
    early = [named] if row and (row["kind"] == "builtin" or row.get("part") == "official") else []
    listed = [*(marker.get("requested") or []), *results, *early]
    return [item for item in dict.fromkeys(listed)
            if (results.get(item) or {}).get("status") not in {"installed", "skipped", "failed"}
            and (item == named or (results.get(item) or {}).get("name") == name or same_view(item))]


def after_owner_uninstall(drive_root: pathlib.Path, name: str, removed: Optional[Dict[str, Any]] = None) -> None:
    """A confirmed owner uninstall (after its durable mark ``write_uninstall_tombstone``), on every root: a card bound
    to the removed installation is retired with its code and digest; under a Reset's unfinished list the choice it
    removes is withdrawn (``withdrawn``, read by the install job in the lane with that mark; a results write keeps
    it). The owner's own install later is unaffected. Never raises: the uninstall itself already stands."""
    from ouroboros.onboarding_connections import retire_uninstalled_cards
    from ouroboros.skill_sources import load_sources

    try:  # read outside the marker's lock, and only where a Reset's list may hold that folder's choice
        governed = bool(read_marker(drive_root).get("reset_id") and (removed or {}).get("source"))
        rows: List[Dict[str, Any]] = load_sources(_current_settings()) if governed else []
    except Exception:  # noqa: BLE001 — unreadable: only the record's own item and the outcome's folder match
        rows = []

    def change(marker: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        fields: Dict[str, Any] = {}
        cards = retire_uninstalled_cards(marker, name, removed)
        if cards != (marker.get("connections") or []):
            fields["connections"] = cards
        reset_list = marker.get("reset_id") and marker.get("state") in {"pending", "running"}
        items = _choices_removed(marker, name, removed, rows) if reset_list else []
        if items:
            fact = {"name": name, "reset_id": marker["reset_id"]}
            kept = {item: dict(marker["withdrawn"][item]) for item in marker.get("withdrawn") or {}
                    if _withdrawn_choice(marker, item)}  # another Reset's facts are dropped, never grown
            fields["withdrawn"] = {**kept, **{item: fact for item in items}}
            fields["results"] = {**(marker.get("results") or {}),
                                 **{item: _uninstalled_outcome(name) for item in items}}
        return fields or None

    try:
        update_marker(drive_root, change, fsync=True)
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


def _identity_refusal(views: Dict[str, Any], rows: List[Dict[str, Any]], item_id: str) -> Optional[Dict[str, Any]]:
    """The outcome of a chosen item whose source is not the view Finish bound (``selected_sources``), else None."""
    from ouroboros.skill_sources import source_by_id, source_key

    view, row = views.get(item_id.partition("/")[0]), source_by_id(rows, item_id.partition("/")[0])
    if not isinstance(view, dict) or (row and not view.get("unresolved") and view.get("key") == source_key(row)
                                      and view.get("part", "") == (row.get("part") or "")):
        return None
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
    from ouroboros.skill_source_catalog import read_snapshot, refresh_source
    from ouroboros.skill_sources import load_sources, source_by_id

    with _LOCK:
        prior = read_marker(drive_root)
        reset_id = prior.get("reset_id", "")
        if expected_reset_id is not None and reset_id != expected_reset_id:
            return prior
        if reset_id:
            if _start_state(drive_root, prior) not in {"running", "pending"}:
                return prior
            ids = None if prior.get("resolve_default") else list(prior.get("requested") or [])
            origin = str(prior.get("origin") or origin)
        try:
            settings = _current_settings()
        except Exception:  # an unreadable policy: nothing is chosen from defaults; a later start reads it again
            log.warning("Starter skills wait: the settings could not be read", exc_info=True)
            if reset_id:
                return _write_marker(drive_root, expected_reset_id=reset_id, state="pending")
            return _write_marker(drive_root, state="pending", origin=origin, requested=list(ids or []),
                                 resolve_default=ids is None)
        rows = load_sources(settings)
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

        offered = sorted(set(prior.get("defaults_offered") or []) | set(_presented_defaults(repo_dir)))
        # Until the refresh finishes, keep the prior defaults so a crash preserves outstanding choices.
        requested = list(dict.fromkeys([*chosen, *(prior.get("requested") or [])])) if defaults else chosen
        marker = save(defaults_offered=offered, state="running", origin=origin, requested=requested,
                      resolve_default=defaults,
                      **({"voice_defaults_skipped": sorted(skipped)} if voice_defaults else {}))
        if marker.get("reset_id", "") != reset_id:
            return marker
        results = dict(marker.get("results") or {})
        views = marker.get("selected_sources") or {} if reset_id else {}
        for item_id in chosen:  # before any refresh: a source Finish never saw is neither read nor installed from
            if (results.get(item_id) or {}).get("status") not in {"installed", "skipped", "failed"} \
                    and (refused := _identity_refusal(views, rows, item_id)):
                results[item_id] = refused
        def install(item_id: str) -> None:
            if (results.get(item_id) or {}).get("status") not in {"installed", "skipped", "failed"}:
                results[item_id] = _install_one(drive_root, item_id, rows, repo_dir, reset_id)
                save(results=results)

        for item_id in chosen:
            if any(item_id.startswith(row["id"] + "/") for row in builtin_rows):
                install(item_id)
        fetched = {}
        outstanding = [item for item in chosen
                       if (results.get(item) or {}).get("status") not in {"installed", "skipped", "failed"}]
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
                                   ids: Optional[List[str]], *, settings: Optional[Dict[str, Any]] = None) -> str:
    """The first setup after this Reset binds its choice in the existing settings transaction; the first committed
    selection wins over any later completion. An explicit choice keeps the exact source view of each ticked item
    (its ``source_key`` and part, from the document this write commits: ``settings``); trust is read at install."""
    from ouroboros.skill_sources import load_sources, source_by_id, source_key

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
                # An id no source row resolves at Finish is bound as unresolved: a source added later under that
                # id never installs it automatically. A known source that is merely offline keeps its key and retries.
                # The wizard returns bare item ids, so which source the tab displayed is not known here: a source
                # removed and another added under the same id before Finish is the one bound (a known limit).
                views[source_id] = ({"key": source_key(row), "part": row.get("part") or ""} if row is not None
                                    else {"key": "", "part": "", "unresolved": True})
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
    ids = selection["ids"]
    return selection if ids is None or isinstance(ids, list) and all(isinstance(i, str) for i in ids) else None


def _queue_reset_selection(drive_root: pathlib.Path, settings: Dict[str, Any],
                           repo_dir: Optional[pathlib.Path]) -> str:
    """Use only the exact choice the completion committed, not its draft or the Reset's origin alone."""
    from ouroboros.onboarding_connections import committed_reset_cards

    with _MARKER_LOCK:
        marker = read_marker(drive_root)
        state = _start_state(drive_root, marker)
        if state != "fresh" or not marker.get("reset_id") or not settings.get("OUROBOROS_ONBOARDING_COMPLETED_AT"):
            return state
        selection = _committed_selection(settings, marker["reset_id"])
        if selection is None:
            return state
        ids = selection["ids"]
        state = "done" if ids == [] else "pending"
        # Presenting these built-ins consumes their default offer, including when all were unticked.
        offered = sorted(set(marker.get("defaults_offered") or []) | set(_presented_defaults(repo_dir)))
        _publish_marker(drive_root, {**marker, **committed_reset_cards(marker, selection),
                                     "state": state, "origin": "onboarding", "requested": ids or [],
                                     "resolve_default": ids is None, "reset_reselect": ids is not None,
                                     "selected_sources": selection.get("sources") or {},
                                     "defaults_offered": offered, "results": {}, "withdrawn": {}}, fsync=True)
    if state == "done":
        return state
    schedule_starter(drive_root, ids, origin="onboarding", repo_dir=repo_dir, expected_reset_id=marker["reset_id"])
    return "scheduled"


def classify_first_start(drive_root: pathlib.Path, settings: Dict[str, Any], *, expected_reset_id: Optional[str] = None) -> str:
    """Record whether this data root is new or an upgrade; call before the built-in startup work. Never raises."""
    try:
        with _MARKER_LOCK:
            marker = read_marker(drive_root)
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
        from ouroboros.skill_install_record import convert_legacy_records
        from ouroboros.skill_source_install import settle_pending_updates_at_startup

        convert_legacy_records(drive_root)
        threading.Thread(target=settle_pending_updates_at_startup, args=(drive_root,),
                         daemon=True, name="skill-update-settle").start()
        marker = read_marker(drive_root)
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
                marker = read_marker(drive_root)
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

    try:
        with settings_document_mutation():
            try:
                committed = load_settings_lock_held(strict=True, persist_upgrades=False)
            except Exception:  # an unreadable document: nothing is claimed from a guess; the next start reads it
                log.warning("The Reset's headless starter waits: the settings could not be read", exc_info=True)
                return "fresh"
            if not str(committed.get("OUROBOROS_ONBOARDING_COMPLETED_AT") or "").strip():
                with _MARKER_LOCK:
                    current = read_marker(drive_root)
                    state = _start_state(drive_root, current)
                    if state != "fresh" or current.get("reset_id") != reset_id:
                        return state
                    offered = sorted(set(current.get("defaults_offered") or []) | set(_presented_defaults(repo_dir)))
                    _publish_marker(drive_root, {**current, "state": "pending", "origin": "first_start",
                                                "requested": [], "resolve_default": True, "reset_reselect": False,
                                                "defaults_offered": offered, "results": {}, "withdrawn": {}},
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
        marker = read_marker(drive_root)
        state = _start_state(drive_root, marker)
        if marker.get("reset_id") and settings.get("OUROBOROS_ONBOARDING_COMPLETED_AT"):
            return False  # the settings write committed the choice; a worker need not have started yet
        return state not in _LIST_RAN if state else not _existing_install(drive_root, settings)
    except Exception:
        log.warning("Starter skill choice could not be judged", exc_info=True)
        return False


def after_onboarding(drive_root: pathlib.Path, ids: Optional[List[str]], *,
                     repo_dir: Optional[pathlib.Path] = None, reset_settings: Optional[Dict[str, Any]] = None) -> str:
    """Run the installer for the owner's ticks once onboarding completed (``None`` = the default list)."""
    marker = read_marker(drive_root)
    if marker.get("reset_id"):
        return _queue_reset_selection(drive_root, reset_settings or {}, repo_dir)
    state = str(marker.get("state") or "")
    if state in _LIST_RAN:
        return state
    if not state and _earlier_reset(drive_root):
        return "upgrade"  # a Reset that minted no offer of its own (an older build's) opens none here either
    if ids is not None and not ids:
        _write_marker(drive_root, state="done", origin="onboarding", requested=[], results={})
        _record_presented_defaults(drive_root, repo_dir)
        return "done"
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
    cards = completion_settings(body)  # a connection card's token, in this same write (its code goes to the skill)
    trust = body.get("skill_source_trust")
    if trust in (None, {}):
        return cards
    if not isinstance(trust, dict) or any(value not in ("trusted", "review") for value in trust.values()):
        raise ValueError("skill_source_trust must map source ids to trusted or review.")
    from ouroboros.skill_sources import SOURCES_SETTING, load_sources, with_changed_source

    rows = load_sources(dict(settings))
    for source_id, value in trust.items():
        rows = with_changed_source(rows, str(source_id), trust=value, confirmed=True)
    return {**cards, SOURCES_SETTING: json.dumps(rows, ensure_ascii=False, separators=(",", ":"))}


__all__ = [
    "CLAIMED_REFUSAL", "MARKER_FILENAME", "RESET_SELECTION_SETTING", "STARTER_SETTING", "after_onboarding",
    "after_owner_uninstall", "at_startup", "classify_first_start", "default_starter_ids", "join_starters",
    "onboarding_skill_choices", "read_marker", "reset_claim_refusal", "reset_governs", "reset_selection_for_completion",
    "run_starter", "schedule_starter", "skills_startup", "starter_choice_open", "starter_groups", "starter_ids",
    "write_marker",
]
