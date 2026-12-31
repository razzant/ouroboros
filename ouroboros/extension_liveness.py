"""The liveness authority for one extension: what it should be, and what it is.

Every gate an extension passes before it may run — manifest type, load error,
a deployment's trust in its code (``deployment_extensions.trust_gap``), enabled
flag, skill conflict, executable review freshness, owner grants,
isolated-dependency readiness — is answered once here, as a projection over the
discovered skill and the live registries. Callers decide what to do about it;
this module never loads or unloads anything.
"""

from __future__ import annotations

import copy
import logging
import pathlib
from typing import Any, Dict, List, Optional

from ouroboros.extension_registry_state import (
    _extensions, _load_failures, _lock, companion_process_names, live_publication,
)
from ouroboros.skill_loader import (
    LoadedSkill,
    _SkillLocationCandidate,
    _sanitize_skill_name,
    _skill_location_inventory,
    discover_skill_identity,
    grant_status_for_skill,
    skill_conflict_status,
)
from ouroboros.skill_grant_follow import installation_token, pending_fact
from ouroboros.skill_peer_inventory import discover_conflict_peers

log = logging.getLogger(__name__)


def _extension_runtime_state(
    skill: LoadedSkill,
    *,
    current_hash: str | None = None,
    drive_root: pathlib.Path | None = None,
    skills: Optional[List[LoadedSkill]] = None,
    repo_path: str | None = None,
) -> Dict[str, Any]:
    """Return the liveness authority for one extension."""
    from ouroboros.config import get_runtime_mode
    from ouroboros.deployment_extensions import TRUST_SENTENCES, UNTRUSTED_REASON, trust_gap

    hash_now = current_hash or skill.content_hash
    skill_dir_now = str(skill.skill_dir.resolve())
    untrusted = (trust_gap(skill.name, skill_dir_now, hash_now)
                 if skill.manifest.is_extension() and not skill.load_error else "")
    review_stale = skill.review.is_stale_for(hash_now)
    with _lock:
        live_bundle = _extensions.get(skill.name)
        live_loaded = bool(
            live_bundle
            and live_bundle.content_hash == hash_now
            and live_bundle.skill_dir == skill_dir_now
        )
        loaded_present = live_bundle is not None
        loaded_from = str(live_bundle.installation or "") if live_loaded else ""
        load_failure = _load_failures.get(skill.name)
        matched_failure = bool(
            load_failure
            and load_failure.content_hash == hash_now
            and load_failure.skill_dir == skill_dir_now
        )

    review_gate = skill.review.gate_for(hash_now)
    if drive_root is None:
        drive_root = pathlib.Path(skill.skill_dir).parent.parent.parent
    if loaded_from and _installed_anew(pathlib.Path(drive_root), skill.name, skill_dir_now, loaded_from):
        live_loaded = False  # reconcile and a worker's adoption load it again, from the installation that is here
    peers = list(skills) if skills is not None else list(discover_conflict_peers(
        pathlib.Path(drive_root), skill.name, repo_path=repo_path
    ))
    if not any(peer.name == skill.name for peer in peers):
        peers.append(skill)
    conflict = skill_conflict_status(skill, peers, drive_root=drive_root)
    grant_status = grant_status_for_skill(pathlib.Path(drive_root), skill)
    grants_usable = bool(grant_status.get("usable", True))
    reason = "ready"
    desired_live = True
    if not skill.manifest.is_extension():
        desired_live = False
        reason = "not_extension"
    elif skill.load_error:
        desired_live = False
        reason = "load_error"
    elif untrusted:  # an execution domain's service runs only the code of its trusted packages
        desired_live = False
        reason = UNTRUSTED_REASON
    elif not skill.enabled:
        desired_live = False
        reason = "disabled"
    elif conflict:
        desired_live = False
        reason = "skill_conflict"
    elif not review_gate["executable_review"]:
        desired_live = False
        reason = review_gate["blocking_reason"]
    elif not grants_usable:
        desired_live = False
        reason = "missing_grants"
    # Light mode allows reviewed skills; it only gates repo mutation/escalation.
    elif matched_failure:
        reason = "load_error"

    state = {
        "skill": skill.name,
        "type": skill.manifest.type,
        "runtime_mode": get_runtime_mode(),
        "enabled": skill.enabled,
        "review_status": skill.review.status,
        "review_stale": review_stale,
        "review_gate": review_gate,
        "executable_review": review_gate["executable_review"],
        "grant_status": grant_status,
        "grant_note": pending_fact(grant_status),  # a key saved but not granted: it was not passed
        "conflict": conflict,
        "load_error": skill.load_error or (TRUST_SENTENCES[untrusted] if untrusted else None)
        or (load_failure.error if matched_failure and load_failure else None),
        "desired_live": desired_live,
        "live_loaded": live_loaded,
        "loaded_present": loaded_present,
        "loaded_matches_current": live_loaded,
        "reason": reason,
        "process": _process_role(),
    }
    _observe_retained_companions(state, skill)
    return state


def _installed_anew(drive_root: pathlib.Path, name: str, skill_dir: str, loaded_from: str) -> bool:
    """Is the folder a publication loaded from another installation now? The same release uninstalled and installed
    again is the same bytes in the same folder, so only its installation token tells (``loaded_from`` is the one
    read at load). One that cannot be proven now changes nothing."""
    try:
        now = installation_token(drive_root, name, pathlib.Path(skill_dir))
    except Exception:  # noqa: BLE001 — unreadable proves no replacement
        return False
    return bool(now) and now != loaded_from


def _observe_retained_companions(state: Dict[str, Any], skill: Optional[LoadedSkill]) -> None:
    """The server's processes of this installed directory awaiting exit. Off, a load error or unready packages
    prove no exit, so every reason shows them; another directory's or a worker's state never does."""
    state.pop("retained_companions", None)
    if skill is not None and state.get("process") == "server" and not getattr(skill, "identity_collision", False):
        retained = retained_companions_for_directory(skill.name, str(skill.skill_dir.resolve()), process="server")
        if retained:
            state["retained_companions"] = retained


def retained_companions_for_directory(
    skill_name: str, resolved_skill_dir: str, *, process: str | None = None,
) -> Dict[str, str]:
    """Read exact-directory server custody, without a manifest or shared per-name skill state."""
    from ouroboros.extension_companion import get_global_supervisor

    if (process if process is not None else _process_role()) != "server":
        return {}
    supervisor = get_global_supervisor()
    return supervisor.retained_companions(skill_name, resolved_skill_dir) if supervisor is not None else {}


def left_running(skill_name: str, pending: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """List measured survivors and add unresolved listeners to this card's pending exits."""
    from ouroboros.extension_companion import get_global_supervisor

    supervisor = get_global_supervisor()
    return supervisor.left_running(skill_name, pending) if supervisor is not None else {}


def _process_role() -> str:
    """Which process observed this state: ``"server"`` or ``"worker"``.

    Read at call time from ``extension_companion``, which OWNS the answer, so a
    leaf that only projects liveness never has to import the loader it serves.
    The loader stamps the same key on its own reconcile receipts from the same
    owner, so the two can never disagree about who observed a state.
    """
    from ouroboros.extension_companion import is_server_process

    return "server" if is_server_process() else "worker"


def _deps_block_reason(drive_root: pathlib.Path, skill: LoadedSkill) -> str:
    """Return the dependency block reason, if live dispatch must refuse load."""
    try:
        from ouroboros.marketplace.install_specs import install_specs_hash
        from ouroboros.marketplace.isolated_deps import read_deps_state
        from ouroboros.skill_dependencies import (
            auto_install_specs_for_skill,
            declared_dependency_names,
            payload_declared_install_specs,
        )

        auto_specs = auto_install_specs_for_skill(drive_root, skill)
        if not auto_specs:
            return ""
        # 6.2=A (ABI-1): the EFFECTIVE dependency set must match the names
        # declared by hash-covered payload carriers — an unhashed state-plane
        # record can never widen (or swap) the dependency surface silently.
        if declared_dependency_names(auto_specs) != declared_dependency_names(
            payload_declared_install_specs(skill)
        ):
            return "deps_declaration_desync"
        deps_state = read_deps_state(drive_root, skill.name, skill.skill_dir)
        status = str(deps_state.get("status") or "")
        if status != "installed":
            if status == "stale":
                return "deps_stale"
            return "deps_failed" if status == "failed" else "deps_missing"
        if deps_state.get("specs_hash") != install_specs_hash(auto_specs):
            return "deps_stale"
        return ""
    except Exception:
        log.debug("extension deps readiness probe failed", exc_info=True)
        return ""


def _apply_deps_block(state: Dict[str, Any], drive_root: pathlib.Path, skill: LoadedSkill) -> Dict[str, Any]:
    """``reason`` keeps the typed code; ``load_error`` carries the owner's sentence for it."""
    if state.get("desired_live"):
        deps_reason = _deps_block_reason(pathlib.Path(drive_root), skill)
        if deps_reason:
            from ouroboros.skill_dependencies import dependency_sentence

            state.update(desired_live=False, reason=deps_reason, load_error=dependency_sentence(deps_reason))
    return state


def _publication_facts(skill_name: str, skill: Optional[LoadedSkill], *, settled: bool,
                       ) -> tuple[Optional[List[str]], str, bool]:
    """``(companions, directory, foreign)``: what the name's loaded publication says of ``skill``'s folder.

    Loaded from that folder (its bytes current or older, a reload waiting), its registered names (possibly none) and
    their observed starts speak for it. Loaded from another folder it is ``foreign``: its names, starts and the
    failures it left speak for that folder, never this one. Nothing loaded verifies none once a reconcile ``settled``
    it (the publication left, and its failures with it); otherwise, as for a shared name or none, nothing is known.
    A reconcile settling a shared name or none while a publication is held cannot place it in any folder: for that
    write it is ``foreign`` too, and the record its own folder left stays."""
    with _lock:
        bundle = _extensions.get(skill_name)
        if bundle is None:
            return ([] if settled else None), "", False
        if skill is None or getattr(skill, "identity_collision", False):
            return None, "", settled  # nothing known to a read; nothing a settled reconcile may write over
        if bundle.skill_dir == str(skill.skill_dir.resolve()):
            return companion_process_names(bundle), bundle.skill_dir, False
        return None, "", True


def _apply_durable_extension_health(
    state: Dict[str, Any], drive_root: pathlib.Path, skill: LoadedSkill
) -> Dict[str, Any]:
    from ouroboros.extension_health import apply_companion_failure_to_runtime_state

    companions, directory, foreign = None, "", False  # unknown until this server sees what it holds of the name
    if state.get("process") == "server" and state.get("loaded_present"):
        companions, directory, foreign = _publication_facts(skill.name, skill, settled=False)
    if foreign:  # this read's fact for the listing: none of the name's recorded health is this folder's, On or Off
        state["foreign_publication"] = True
    return apply_companion_failure_to_runtime_state(state, drive_root, skill.name, skill_dir=directory,
                                                   companions=companions, foreign=foreign)


def runtime_state_for_skill_name(
    skill_name: str,
    drive_root: pathlib.Path,
    *,
    repo_path: str | None = None,
    skills: Optional[List[LoadedSkill]] = None,
    selected_skill: LoadedSkill | None = None,
    locations: tuple[_SkillLocationCandidate, ...] | None = None,
) -> Dict[str, Any]:
    from ouroboros.config import get_skills_repo_path

    resolved_repo_path = get_skills_repo_path() if repo_path is None else repo_path
    # Share only this observation's directory inventory, not manifest/state bytes.
    if skills is None and locations is None:
        locations = _skill_location_inventory(drive_root, repo_path=resolved_repo_path)
    if selected_skill is not None:
        selected = [selected_skill]
    elif skills is not None:
        selected = list(skills)
    else:
        selected = discover_skill_identity(drive_root, skill_name, repo_path=resolved_repo_path, locations=locations)
    safe_name = _sanitize_skill_name(skill_name)
    skill = next((item for item in selected if item.name == safe_name), None)
    if skill is None:
        with _lock:
            live_loaded = skill_name in _extensions
        state = {
            "skill": skill_name,
            "type": "extension",
            "runtime_mode": "",
            "enabled": False,
            "review_status": "missing",
            "review_stale": True,
            "load_error": "skill not found",
            "desired_live": False,
            "live_loaded": live_loaded,
            "loaded_present": live_loaded,
            "loaded_matches_current": False,
            "reason": "missing",
        }
    else:
        peers = list(skills) if skills is not None else list(
            discover_conflict_peers(drive_root, safe_name, repo_path=resolved_repo_path, locations=locations)
        )
        state = _apply_durable_extension_health(
            _apply_deps_block(
                _extension_runtime_state(
                    skill,
                    drive_root=pathlib.Path(drive_root),
                    skills=peers,
                    repo_path=resolved_repo_path,
                ),
                pathlib.Path(drive_root),
                skill,
            ),
            pathlib.Path(drive_root),
            skill,
        )
    # Stamped on BOTH branches: a missing skill is still an observation, and the
    # receipt must say which process made it.
    state["process"] = _process_role()
    return state


def runtime_state_for_loaded_skill(
    skill: "LoadedSkill",
    drive_root: pathlib.Path | None = None,
    *,
    skills: Optional[List[LoadedSkill]] = None,
) -> Dict[str, Any]:
    """Runtime state for an already-discovered skill; avoids repeated FS walks."""
    state = _extension_runtime_state(
        skill,
        drive_root=pathlib.Path(drive_root) if drive_root is not None else None,
        skills=skills,
    )
    if drive_root is None:
        return state
    root = pathlib.Path(drive_root)
    return _apply_durable_extension_health(_apply_deps_block(state, root, skill), root, skill)


def is_extension_live(
    skill_name: str,
    drive_root: pathlib.Path,
    *,
    repo_path: str | None = None,
) -> bool:
    state = runtime_state_for_skill_name(skill_name, drive_root, repo_path=repo_path)
    return bool(state.get("desired_live")) and bool(state.get("live_loaded"))


def live_context_publishers(drive_root: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    """Published declarations using the existing readiness authority.

    Publication froze manifest/hash identity. Only enable/review/grant controls
    and the folder's installation identity are reread; no payload hashing or
    filesystem peer discovery on a prompt path. A worker observes its loaded
    generation, not an atomic cross-process view. Standard unload removes the
    declaration.
    """
    with _lock:
        published = [(name, bundle.loaded_skill, dict(bundle.context_snapshot), bundle.content_hash)
                     for name, bundle in _extensions.items()
                     if bundle.loaded_skill is not None and bundle.context_snapshot]
        peers = [bundle.loaded_skill for bundle in _extensions.values() if bundle.loaded_skill is not None]
    result = {}
    for name, skill, descriptor, revision in published:
        state = _published_skill_readiness(skill, drive_root, peers)
        result[name] = {**descriptor, "revision": str(revision or ""),
                        "eligible": bool(state["desired_live"] and state["live_loaded"]),
                        "reason": state["reason"]}
    return result


def live_providers(kind: str, drive_root: pathlib.Path, *, skill_name: str | None = None) -> Dict[str, Dict[str, Any]]:
    """Every skill publishing a ``provides: <kind>`` entry: that ``entry``, the skill's ``manifest``, its ``publication``
    and its readiness ``state``. One lock hold reads the first three, so an entry never meets another release's
    identity; readiness has the authority and price of ``live_context_publishers``."""
    with _lock:
        loaded = {name: bundle for name, bundle in _extensions.items() if bundle.loaded_skill is not None}
        selected = loaded if skill_name is None else {skill_name: loaded[skill_name]} if skill_name in loaded else {}
        published = [(name, copy.deepcopy(entry), bundle.loaded_skill, publication) for name, bundle in selected.items()
                     for entry in bundle.contributions if entry.get("provides") == kind
                     if (publication := live_publication(name)) is not None]
    peers = [bundle.loaded_skill for bundle in loaded.values()]
    return {name: {"entry": entry, "manifest": skill.manifest, "publication": publication,
                   "state": _published_skill_readiness(skill, drive_root, peers)}
            for name, entry, skill, publication in published}


def _published_skill_readiness(skill, drive_root, peers):
    """Refresh small authority controls against a captured identity, without rehashing payload bytes."""
    from dataclasses import replace

    from ouroboros.deployment_extensions import effective_enabled
    from ouroboros.skill_loader import load_enabled, load_review_state

    current = replace(skill, enabled=effective_enabled(skill.name, load_enabled(drive_root, skill.name), skill.skill_dir,
                                                       skill.content_hash),
                      review=load_review_state(drive_root, skill.name, skill_type="extension", skill_dir=skill.skill_dir))
    return _apply_durable_extension_health(_apply_deps_block(_extension_runtime_state(
        current, drive_root=drive_root, skills=peers), drive_root, current), drive_root, current)


def widget_publication_ready(skill_name: str, generation: str, drive_root: pathlib.Path) -> bool:
    """Leases use the same review, enablement, grants and health owner as live context publishers."""
    with _lock:
        bundle = _extensions.get(skill_name)
        if bundle is None or bundle.generation_digest != generation or bundle.loaded_skill is None:
            return False
        skill = bundle.loaded_skill
        peers = [item.loaded_skill for item in _extensions.values() if item.loaded_skill is not None]
    state = _published_skill_readiness(skill, drive_root, peers)
    return bool(state["desired_live"] and state["live_loaded"])


def _revert_enabled_after_load_error(
    revert: bool, drive_root: pathlib.Path, skill_name: str, state: Dict[str, Any]
) -> None:
    """Atomic first Enable: revert enabled.json to False when an enable-time load fails.

    Every path that turns on a skill saved Off asks for it (UI and agent toggle,
    turn-on-when-ready, post-review auto-enable). Enable on a skill already On is
    a repair and never asks: its failure is answered and the switch stays On.
    """
    if not revert:
        return
    try:
        from ouroboros.skill_loader import save_enabled

        save_enabled(pathlib.Path(drive_root), skill_name, False, actor="load_error_revert")
        state["reverted_enabled"] = True
    except Exception:
        log.debug("Failed to revert enabled for %s after load error", skill_name, exc_info=True)
