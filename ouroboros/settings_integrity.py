"""Pinned settings snapshots, private actor reads and live room choices.

Benchmark OUROBOROS_SETTINGS_SHA256 pins verify complete bytes and refuse
every writer. Public integrity names are re-exported by config.py.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import contextlib
import contextvars
import copy
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

from ouroboros.settings_launch_inputs import (
    PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV, _SHADOWED_CAP_INPUTS, _projection_record,
    _value_digest, env_digest, expose_inputs, launch_keys, note_launch_input, numeric_keys, operator_inputs,
    process_shadows, projected_proposals, record_launch_shadow, recorded_keys, set_process_shadows, text_keys,
)

log = logging.getLogger(__name__)

SETTINGS_INTEGRITY_ENV = "OUROBOROS_SETTINGS_SHA256"
_TASK_SETTINGS = contextvars.ContextVar("ouroboros_task_settings", default=None)
# The environment ``config.load_settings`` overlays on the keys its document leaves unset: the process's own,
# unless a read binds another (``settings_read_environ``: a skill read, an extension child's).
_READ_ENVIRON = contextvars.ContextVar("ouroboros_settings_read_environ", default=None)
# Only capture/projection holds this lock, never a task's execution lifetime.
SETTINGS_ENV_LOCK = threading.RLock()


@dataclass(frozen=True, repr=False)
class TaskSettingsSnapshot:
    """Private in-memory views; document values and env absence are distinct."""

    settings: Mapping
    environ: Mapping
    actor_scope: tuple[Path, Mapping] | None = None
    # Original task projection, before the first private cognition overlay.
    projected_environ: Mapping | None = None
    # Answers a work reads once from these settings and keeps for its whole life, in every thread and copied context;
    # the views ``replace`` derives from this one (its room, a restored cognition) share them
    # (``tool_policy.agent_sessions_configured``).
    answers: dict = field(default_factory=dict, compare=False)
    launch_shadows: Mapping = field(default_factory=dict)


def _next_task_setting(key: str) -> bool:
    from ouroboros.settings_scales import IMMEDIATE_SETTINGS, RESTART_REQUIRED_SETTINGS

    return key not in IMMEDIATE_SETTINGS and key not in RESTART_REQUIRED_SETTINGS and key != "OUROBOROS_RUNTIME_MODE"


def _projected_keys() -> set[str]:
    from ouroboros.settings_defaults import RETIRED_COMMA_LIST_SETTING_KEYS, settings_env_keys
    from ouroboros.model_slots import _LEGACY_SLOT_RENAMES

    return (set(settings_env_keys()) | set(RETIRED_COMMA_LIST_SETTING_KEYS)
            | {old for old, _new in _LEGACY_SLOT_RENAMES} | {PROJECTED_PROPOSALS_ENV, PROJECTED_SETTINGS_ENV})


NETWORK_PASSWORD_KEY = "OUROBOROS_NETWORK_PASSWORD"
LAUNCHER_RESET_PROTECTION_ENV = "OUROBOROS_LAUNCHER_RESET_PROTECTION"


def reset_operator_password(environ: Mapping) -> str | None:
    """Only independent launch input. A nonblank value of unknown origin is not proof."""
    password = (environ.get(NETWORK_PASSWORD_KEY) or "").strip()
    record = _projection_record(environ)
    if record is None:
        return "" if not password and PROJECTED_SETTINGS_ENV not in environ else None
    return None if password and NETWORK_PASSWORD_KEY in record else password


def reset_bind_protection(host: str, password: str) -> str:
    from ipaddress import ip_address

    try:
        local = ip_address(host).is_loopback
    except ValueError:
        return ""
    if password:
        return "local_password" if local else "network_password"
    return "local" if local else ""


def own_reset_settings(root: Path, document: Path, environ: Mapping) -> bool:
    """Prove the ordinary settings file that this profile's Reset clears."""
    import stat
    from ouroboros.deployment_policy import POLICY_ENV
    from ouroboros.installation_stop import confirm_absent

    own = Path(root) / "settings.json"
    if (not Path(root).is_absolute() or Path(document) != own
            or environ.get(SETTINGS_INTEGRITY_ENV) or environ.get(POLICY_ENV)):
        return False
    try:
        try:
            info = own.lstat()
        except FileNotFoundError:
            confirm_absent(own)
            return True
        return stat.S_ISREG(info.st_mode) and info.st_nlink == 1
    except OSError:
        return False



def projected_settings(environ: Mapping) -> dict:
    """Values this process tree last projected, by digest."""
    record = _projection_record(environ) or {}
    record.pop(_SHADOWED_CAP_INPUTS, None)
    return record


def drop_projection(environ) -> None:
    """Remove settings mirrors, not independent launch inputs."""
    with SETTINGS_ENV_LOCK:
        ours, echo = projected_settings(environ), projected_proposals(environ)
        if not ours and not echo:
            return
        inputs = operator_inputs(environ)
        for key, digest in ours.items():
            value = environ.get(key)
            if value is not None and _value_digest(value) == digest:
                del environ[key]
        environ.update(inputs)
        environ[PROJECTED_SETTINGS_ENV] = "{}"
        environ[PROJECTED_PROPOSALS_ENV] = json.dumps(
            {key: value for key, value in echo.items() if key not in inputs and environ.get(key) == value}, sort_keys=True)
        if environ is os.environ:
            set_process_shadows({})


def successor_settings_environ() -> dict[str, str]:
    """For the replacement launcher or server only, not a task's subprocesses."""
    with SETTINGS_ENV_LOCK:
        env = dict(os.environ)
        record = _projection_record(env) or {}
        shadows = process_shadows()
        restored = {key: shadows.get(key) for key in record.keys() & text_keys()
                    if record[key] == env_digest(env.get(key))}
        expose_inputs(env, record, restored)
        return env


def worker_launch_inputs() -> dict[str, str]:
    """The real spawner's inputs: Linux forkserver may hand the child older mirrors."""
    with SETTINGS_ENV_LOCK:
        return operator_inputs(os.environ)


def bind_worker_launch_inputs(inputs: Mapping[str, str]) -> None:
    """Bind the pool's private birth argument to the mirrors this child actually inherited.

    A missing key in this complete (ordinary settings only) argument is not a
    launch variable. Keep effective env values until the worker projects a task.
    """
    # At child entry before any threads start; do not take a lock a fork could have inherited held.
    record, echo = _projection_record(os.environ) or {}, projected_proposals(os.environ)
    record.pop(_SHADOWED_CAP_INPUTS, None)
    shadows = {}
    for key in launch_keys():
        value, original = os.environ.get(key), inputs.get(key)
        if value == original:
            record.pop(key, None)
            echo.pop(key, None)
        else:
            record[key] = env_digest(value)
            if key in recorded_keys():
                record_launch_shadow(record, key, original)
            elif original is not None:
                shadows[key] = original
    set_process_shadows(shadows)
    os.environ[PROJECTED_SETTINGS_ENV] = json.dumps(record, sort_keys=True)
    os.environ[PROJECTED_PROPOSALS_ENV] = json.dumps(echo, sort_keys=True)


def operator_variables(environ: Mapping, keys) -> dict:
    """``{key: value}`` of an operator's own variables in ``environ`` for proposal ``keys``: present, not blank and not
    this tree's projection — what the loader lets stand in for a key the document does not set."""
    keys = set(keys)
    ordinary = operator_inputs(environ, keys=frozenset(keys & text_keys()))
    echo = projected_proposals(environ)
    return {**{key: value for key, value in ordinary.items() if value},
            **{key: environ[key] for key in keys - text_keys() if environ.get(key) and environ[key] != echo.get(key)}}


def note_proposal_projection(environ, before: Mapping, settings: Mapping, *, keys=None) -> None:
    """Record the proposal-key values a projection of ``settings`` left in ``environ`` (``before``: their values
    before it), except where it kept or respelled an operator's own variable (``operator_variables`` of ``before``):
    our echo must never turn the operator's choice into a proposal the next read replaces.

    A proposal key no projection exports any more (the catalog: ``SETTINGS_KEYS_NOT_EXPORTED_TO_ENV``) keeps no echo:
    an earlier mirror leaves ``environ`` only while its value matches our echo or recorded projection digest.

    Every other projected value is ours by digest (``PROJECTED_SETTINGS_ENV``) unless it stays the operator's own
    variable (``_left_to_operator``). The record describes a variable as a projection found it: that text is ours
    again, while the operator's own re-spelling of it (an earlier default 2 set again as ``02``) is theirs. What the
    settings document sets (a launcher or an earlier release may have mirrored it there with no record), a fallback
    for a text naming no value and what the deployment policy supplied stay ours; ``true`` written ``True`` and the
    default spelled the operator's way stay theirs.

    A saved ordinary value shadows its independent launch input even when the two agree. Digests still travel;
    numbers and the tier map keep their normalized input in the record, other original inputs stay private
    (``settings_launch_inputs``). An endpoint projecting only ``keys`` leaves every other key's evidence untouched."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING
    from ouroboros.server_runtime import MODEL_SLOT_KEYS
    from ouroboros.settings_defaults import settings_env_keys

    proposals, exported = {*MODEL_SLOT_KEYS, SUBAGENTS_SETTING}, set(settings_env_keys())
    if keys is not None:
        proposals, exported = proposals & keys, exported & keys
    echo, operator = projected_proposals(environ), operator_variables(before, proposals)
    prior = _projection_record(before)
    ours = prior or {}
    for key in proposals:
        after = environ.get(key)
        if key not in exported and after is not None and (
                after == echo.get(key) or ours.get(key) == _value_digest(after)):
            environ.pop(key)
            after = None
        if after is None or key in operator or (after == before.get(key) and after != echo.get(key)):
            echo.pop(key, None)
        else:
            echo[key] = after
    document = _read_document()
    private = process_shadows() if environ is os.environ else {}
    selected = exported if keys is None else keys
    record = {} if keys is None else {k: v for k, v in ours.items() if k not in selected and k != _SHADOWED_CAP_INPUTS}
    kept = {} if keys is None else {k: v for k, v in private.items() if k not in selected}
    if keys is not None and isinstance(shadows := ours.get(_SHADOWED_CAP_INPUTS), dict):
        if untouched := {k: v for k, v in shadows.items() if k not in selected}:
            record[_SHADOWED_CAP_INPUTS] = untouched
    reading = {"private": private}
    launch = operator_inputs(before, record=prior, raw=document[0] if document else None, shadows=private,
                             keys=None if keys is None else frozenset(selected))
    documented = document[1] if document else set()
    for key in exported - recorded_keys():
        value = environ.get(key)
        if key in text_keys():
            original = launch.get(key)
            if original is not None:
                if key not in documented and (value == original or (
                        value is not None and _left_to_operator(key, value, original, before, settings, document, reading))):
                    echo.pop(key, None)  # an exposed launch model is no longer our proposal
                    continue
                kept[key] = original
            if value is not None or original is not None:
                record[key] = env_digest(value)
            continue
        if value is None:
            continue
        if key in documented and key in {"OUROBOROS_CONTEXT_MODE", "OUROBOROS_CONTEXT_MODE_AUTO_LOW"}:
            record[key] = _value_digest(value)  # committed Context, not provenance the operator can confer
            continue
        previous = before.get(key)
        # Unchanged and not held by a record that exists: the operator's, even where the document agrees.
        theirs = (previous is not None and ours.get(key) != _value_digest(previous)
                  and ((value == previous and prior is not None and key not in ours)
                       or _left_to_operator(key, value, previous, before, settings, document, reading)))
        if not theirs:
            record[key] = _value_digest(value)
    for key in recorded_keys() if keys is None else recorded_keys() & selected:
        # Older bodies can still recover a numeric input or a tier map from this existing record.
        note_launch_input(record, key, environ.get(key), launch.get(key), saved=key in documented)
    if environ is os.environ:
        set_process_shadows(kept)
    environ[PROJECTED_PROPOSALS_ENV] = json.dumps(echo, sort_keys=True)
    environ[PROJECTED_SETTINGS_ENV] = json.dumps(record, sort_keys=True)


def _left_to_operator(key: str, value: str, previous: str, before: Mapping, settings: Mapping, document,
                      reading: dict) -> bool:
    """Whether projected ``value`` leaves ``key`` to the operator's own variable ``previous`` from ``before``, which
    no record of ours describes. The loader is the authority: one read of the operator's own variables in ``before``
    (``reading``, once per projection) reports the valid choices it takes from them, before the deployment policy's
    overlay (``config.settings_of_document``'s ``sources_out``). An unchanged value stays theirs unless the
    document's value is in force; a changed one only where the env writer emitted exactly their choice in its own
    spelling, as read or as the route consumers respell it (``_emits_choice``). An unknown document leaves only an
    unchanged value; a read that fails proves nothing for the operator."""
    from ouroboros import config

    if document is None:
        return value == previous
    raw, documented = document
    if value == previous and key not in documented:
        return True
    try:
        if "choices" not in reading:
            taken: dict = {}
            with settings_read_environ(_without_our_mirrors(before, shadows=reading["private"])):
                config.settings_of_document(raw, present=raw is not None, sources_out=taken)
            reading["choices"] = taken
        choices = reading["choices"]
        return key in choices and (value == previous or _emits_choice(key, value, choices[key], settings))
    except Exception:  # the projection never fails on its record; an unproven value is ours
        return False


def _emits_choice(key: str, value: str, choice, settings: Mapping) -> bool:
    """Whether ``value`` is the operator's ``choice`` as the env writer spells it (``config.setting_env_text``), read
    as it is or as the route consumers respell it among ``settings`` (``apply_runtime_provider_defaults``)."""
    from ouroboros import config
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    routed = apply_runtime_provider_defaults({**settings, key: choice})[0].get(key)
    return value in (config.setting_env_text(key, choice), config.setting_env_text(key, routed))


def _read_document() -> tuple[dict | None, set[str]] | None:
    """``(raw, keys)``: the settings document as read (``None`` when absent) and the keys its normalized form holds;
    ``None`` when a present document cannot be read."""
    from ouroboros import config

    try:
        raw = read_settings_json_strict(config.SETTINGS_PATH)
        document = config.normalize_settings_raw(raw) if raw is not None else {}
    except Exception:
        return None
    return raw, set(document)


@contextlib.contextmanager
def task_settings_scope(snapshot):
    """Bind one task's settings in memory only; concurrent tasks keep their own view."""
    token = _TASK_SETTINGS.set(snapshot)
    try:
        yield
    finally:
        _TASK_SETTINGS.reset(token)


def copy_task_settings_context(context) -> None:
    """Carry settings through context transfers that intentionally omit Main call state."""
    context.run(_TASK_SETTINGS.set, _TASK_SETTINGS.get())


def runtime_setting(key: str, default=None):
    """Environment-shaped runtime read; absence in the snapshot stays absent.

    A route key (``route_choice.ROUTE_SETTING_KEYS``: model slots, accounts, provider keys) reads the
    settings document as it is now, in a task or not; every other next-task key keeps the task's snapshot.
    A deployment policy's managed key reads as the policy lets it, whatever the view held."""
    from ouroboros.deployment_policy import effective_value
    from ouroboros.route_choice import ROUTE_SETTING_KEYS, live_setting

    if key in ROUTE_SETTING_KEYS:
        served, value = live_setting(key, default)
        if served:
            return effective_value(key, value)
    return entry_setting(key, default)


def entry_setting(key: str, default=None, environ: Mapping | None = None):
    """The read a key keeps where no live view answers it: a next-task key from the task's snapshot, else the process
    environment, or ``environ`` (a copy taken earlier) for a rule that must read one moment. Deployment policy last.

    The task's snapshot outranks a scoped route reading's pinned environment just as it outranks the process's: every
    route key is a next-task key, so a reader handed one environment and a reader that finds the scope's own answer a
    task's key from the same place (``route_choice.live_reader``), and a later process projection cannot make the
    capture and the dispatch seam name different endpoints for one task."""
    from ouroboros.deployment_policy import effective_value
    from ouroboros.route_choice import ROUTE_SETTING_KEYS, pinned_route_environ

    snapshot = _TASK_SETTINGS.get()
    if snapshot is not None and _next_task_setting(key):
        return effective_value(key, snapshot.environ.get(key, default))
    if environ is None and key in ROUTE_SETTING_KEYS:
        pinned = pinned_route_environ()
        if pinned is not None:
            return effective_value(key, pinned.get(key, default))
    return effective_value(key, (os.environ if environ is None else environ).get(key, default))


def runtime_environ() -> dict[str, str]:
    """Explicit child environment with this task's next-task settings overlaid."""
    with SETTINGS_ENV_LOCK:
        env = dict(os.environ)
    # Launcher authority belongs only to the launcher-owned server process. A
    # child shell/server (including an external-workspace test fixture) must not
    # inherit it and gain permission to run destructive managed bootstrap
    # against its own checkout.
    env.pop("OUROBOROS_MANAGED_BY_LAUNCHER", None)
    env.pop("OUROBOROS_MANAGED_REPO_DIR", None)
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY as tiers

    live_record = _projection_record(env)
    # This process's launch map, beneath its own mirror: the route overlay below rewrites the variable.
    launch_tiers = operator_inputs(env, record=live_record, keys=frozenset({tiers})).get(tiers)
    snapshot = _TASK_SETTINGS.get()
    if snapshot is not None:
        for key in _projected_keys() | snapshot.settings.keys():
            if _next_task_setting(key):
                if key not in snapshot.environ:
                    env.pop(key, None)
                else:
                    env[key] = snapshot.environ[key]
        if live_record is not None:
            # An immediate or restart setting's string takes no task overlay: the provenance of its launch input
            # follows the live generation, a next-task setting's the task's.
            live = {key for key in numeric_keys() if not _next_task_setting(key)}
            task = _projection_record(env) or {}
            merged = {k: v for k, v in task.items() if k not in live and k != _SHADOWED_CAP_INPUTS}
            merged.update({k: live_record[k] for k in live if k in live_record})
            shadows = {k: v for source, own in ((task, False), (live_record, True))
                       if isinstance(source.get(_SHADOWED_CAP_INPUTS), dict)
                       for k, v in source[_SHADOWED_CAP_INPUTS].items() if (k in live) is own}
            if shadows:
                merged[_SHADOWED_CAP_INPUTS] = shadows
            env[PROJECTED_SETTINGS_ENV] = json.dumps(merged, sort_keys=True)
    from ouroboros.deployment_policy import effective_environ
    from ouroboros.route_choice import live_environ_overlay

    found = env.get(tiers)
    live_environ_overlay(env)  # a model call in a child (vision) uses the current model and key, never a cleared one
    # The OpenAI SDK uses its default endpoint only when the variable is absent.
    # Keep the effective blank inside Settings and omit it in the child's copy.
    empty_endpoint = env.get("OPENAI_BASE_URL") == ""
    if empty_endpoint:
        del env["OPENAI_BASE_URL"]
    if live_record is not None:
        # The tier map's provenance follows the string the child gets, as the task and then the live route overlay
        # left it, beside the launch map this process started with.
        record = _projection_record(env) or {}
        if empty_endpoint and "OPENAI_BASE_URL" in record:
            record["OPENAI_BASE_URL"] = env_digest(None)
        note_launch_input(record, tiers, env.get(tiers), launch_tiers)
        env[PROJECTED_SETTINGS_ENV] = json.dumps(record, sort_keys=True)
    elif env.get(tiers) != found:
        # Unrecorded, the live map would stand as the child's launch input. The map the task found, read with the
        # same document, gives the child this map, and nothing of a retained tier the document retires later.
        if found is None:
            env.pop(tiers, None)
        else:
            env[tiers] = found
    effective_environ(env)
    return env


def _actor_project(scope: tuple[Path, Mapping], *, scheduled_room: bool = False) -> str:
    """Current room from lineage or admitted facts, never a working directory."""
    from ouroboros.contracts.chat_id_policy import is_project_chat_id
    from ouroboros.project_admission import reserved_project_for_chat
    from ouroboros.projects_registry import RoomResolver, get_reserved_project

    root, actor = scope
    if actor.get("presence") and not scheduled_room:
        return ""
    chat = RoomResolver(root, strict=True)(actor.get("id"), actor.get("parent_task_id"), actor.get("root_task_id"))
    if chat:
        return reserved_project_for_chat(root, chat)["id"]
    project = get_reserved_project(root, actor.get("project_id"), strict=True)
    if project:
        return project["id"]
    # A chat outside the Project range names no Project room (``is_project_chat_id``): no registry read, and with it no
    # read of the bindings that prove a missing registry's history, in a turn's unstarted preparation.
    return reserved_project_for_chat(root, actor["chat_id"]).get("id", "") if is_project_chat_id(actor.get("chat_id")) else ""


def _with_cognition(snapshot: TaskSettingsSnapshot, cognition: Mapping) -> TaskSettingsSnapshot:
    from ouroboros.composer_cognition import cognition_overrides
    from ouroboros.context_mode_compat import VALID_CONTEXT_MODES
    from ouroboros.settings_scales import EFFORT_SCALE, effort_rank, VALID_SUBAGENTS_MODES

    effort = cognition.get("effort_range")
    if (cognition.get("subagents_mode", "auto") not in VALID_SUBAGENTS_MODES
            or cognition.get("context_mode") not in VALID_CONTEXT_MODES or not isinstance(effort, Mapping)
            or any(effort.get(key) not in EFFORT_SCALE for key in ("min", "recommended", "max"))
            or effort_rank(effort["min"]) > effort_rank(effort["max"])):
        raise ValueError("Saved actor cognition is invalid")
    values = cognition_overrides(cognition)
    values.pop("OUROBOROS_SUBAGENTS_MODE")  # this axis is live, never restored from an actor snapshot
    values["OUROBOROS_CONTEXT_MODE_AUTO_LOW"] = cognition.get("context_mode_auto_low", "false")
    projected = snapshot.environ if snapshot.projected_environ is None else snapshot.projected_environ
    return replace(snapshot, settings=MappingProxyType({**snapshot.settings, **values}),
                   environ=MappingProxyType({**snapshot.environ, **values}),
                   projected_environ=projected)


def _actor_scope(task: Mapping, drive_root: Path) -> tuple[Path, Mapping]:
    from ouroboros.consciousness_authority import is_consciousness_origin
    from ouroboros.dialogue_provenance import presence_metadata_binding, presence_record_metadata

    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    actor = {key: task.get(key) or metadata.get(key) for key in (
        "id", "parent_task_id", "root_task_id", "project_id", "chat_id")}
    # The record's own view (its owner door and lineage too): the owner's related work keeps its room.
    actor["presence"] = bool(task.get("_presence_turn")
                             or presence_metadata_binding(presence_record_metadata(task)) is not None)
    # Only the scheduler stamps this origin; descendants and Continue carry it by value. A time-born task follows
    # its room's Off regardless of author or place. Ordinary wakes, Presence and Evolve retain their own controls.
    actor["scheduled"] = bool(metadata.get("schedule_writer_kind"))
    actor["autonomous"] = not actor["scheduled"] and bool(
        task.get("type") == "evolution" or metadata.get("evolution_root_task_id") or metadata.get("evolution_transaction")
        or is_consciousness_origin(metadata) or metadata.get("work_kind") == "consciousness" or actor["presence"]
        or isinstance(metadata.get("peer_letter"), Mapping))  # a linked Ouroboros's letter, as a place's work
    return (Path(task.get("budget_drive_root") or metadata.get("budget_drive_root") or drive_root),
            MappingProxyType(actor))


def actor_settings_snapshot(snapshot: TaskSettingsSnapshot, task: Mapping, drive_root: Path) -> TaskSettingsSnapshot:
    """Capture this room privately; a new subordinate resolves its room again."""
    from ouroboros.composer_cognition import read_cognition

    scope = _actor_scope(task, drive_root)
    snapshot = replace(snapshot, actor_scope=scope)
    project_id = _actor_project(scope)
    if not project_id:
        return snapshot  # preserve Main's projected values and legacy Low provenance exactly
    return _with_cognition(snapshot, read_cognition(scope[0], project_id, settings=snapshot.environ))


def captured_cognition() -> dict | None:
    """Composer values and any legacy Low provenance, never credentials."""
    from ouroboros.composer_cognition import cognition_from_settings
    from ouroboros.context_mode_compat import owner_declared_low

    snapshot = _TASK_SETTINGS.get()
    if snapshot is None:
        return None
    raw_mode = snapshot.environ.get("OUROBOROS_CONTEXT_MODE") or snapshot.settings.get("OUROBOROS_CONTEXT_MODE", "max")
    cognition = cognition_from_settings({**snapshot.environ, "OUROBOROS_CONTEXT_MODE": raw_mode})
    cognition.pop("subagents_mode")
    marker = snapshot.environ.get(
        "OUROBOROS_CONTEXT_MODE_AUTO_LOW",
        "false" if not snapshot.environ.get("OUROBOROS_CONTEXT_MODE") else "",
    )
    if cognition["context_mode"] == "low" and not owner_declared_low(marker):
        cognition["context_mode_auto_low"] = marker
    return cognition


def restore_cognition(cognition: Mapping | None) -> None:
    """Replace the bound private view before rebuilding a returning actor's request.

    Legacy checkpoints have no choice recorded and retain their existing fallback.
    The enclosing task_settings_scope still resets the context at task exit.
    """
    snapshot = _TASK_SETTINGS.get()
    if cognition is not None and snapshot is not None:
        _TASK_SETTINGS.set(_with_cognition(snapshot, cognition))


def live_effort_range() -> dict[str, str]:
    """Current own-room bounds for a NEW review/delegate; the caller keeps its snapshot."""
    from ouroboros import config
    from ouroboros.composer_cognition import read_cognition
    from ouroboros.settings_scales import effort_range

    settings = config.load_settings()
    snapshot = _TASK_SETTINGS.get()
    if snapshot is None or snapshot.actor_scope is None:
        return effort_range(settings)
    root, _actor = snapshot.actor_scope
    return read_cognition(root, _actor_project(snapshot.actor_scope), settings=settings)["effort_range"]


def _schedule_capped(mode: str, actor: Mapping) -> str:
    """Work the clock started holds no Swarm request (owner 03.11): Auto, while the room's Off still stops it."""
    return "auto" if mode == "swarm" and actor.get("scheduled") else mode


def live_subagents_mode(*, task: Mapping | None = None, drive_root: Path | None = None,
                        settings: Mapping | None = None) -> str:
    """Live room choice from explicit or bound actor facts; autonomous work keeps its controls."""
    from ouroboros import config
    from ouroboros.composer_cognition import read_cognition

    settings = config.load_settings() if settings is None else settings
    snapshot = _TASK_SETTINGS.get()
    scope = _actor_scope(task, drive_root or config.DATA_DIR) if task is not None else (snapshot.actor_scope if snapshot else None)
    if scope is None:
        return config.normalize_subagents_mode(settings.get("OUROBOROS_SUBAGENTS_MODE"))
    if scope[1].get("autonomous"):
        return "auto"
    project = _actor_project(scope, scheduled_room=bool(scope[1].get("scheduled")))
    return _schedule_capped(read_cognition(scope[0], project, settings=settings)["subagents_mode"], scope[1])


def record_subagents_admission(task: dict, drive_root: Path, *, settings: Mapping | None = None,
                              project: Mapping | None = None) -> None:
    """Root telemetry. Queue callers supply settings and the admitted row (None for Main), without more IO."""
    if settings is not None:
        # Restate effective_subagents_mode from admitted facts, without IO under the queue lock.
        from ouroboros.settings_scales import normalize_subagents_mode
        from ouroboros.subagent_runtime import subagents_availability

        cognition = project.get("cognition") if project is not None else None
        mode = ((cognition if isinstance(cognition, Mapping) else {}).get("subagents_mode") if project is not None
                else settings.get("OUROBOROS_SUBAGENTS_MODE"))
        actor = _actor_scope(task, drive_root)[1]
        mode = "auto" if actor.get("autonomous") else _schedule_capped(normalize_subagents_mode(mode), actor)
        mode = mode if subagents_availability(settings) == "available" else "off"
    else:
        # Direct turns have no queue admission row. Resolve their accepted room,
        # excluding unstarted lineage so the pre-start storage wait retains ownership.
        lineage = {"id", "parent_task_id", "root_task_id"}
        room = {key: value for key, value in task.items() if key not in lineage}
        room["metadata"] = {key: value for key, value in (task.get("metadata") or {}).items() if key not in lineage}
        mode = effective_subagents_mode(task=room, drive_root=drive_root)
    task.setdefault("metadata", {})["subagents_mode"] = mode


def room_subagents_mode_applies() -> bool:
    """Consciousness, Presence and Evolve keep their own controls, including their descendants; scheduled work does not."""
    snapshot = _TASK_SETTINGS.get()
    return not (snapshot and snapshot.actor_scope and snapshot.actor_scope[1].get("autonomous"))


def actor_is_scheduled() -> bool:
    """Whether the bound actor is work the clock started, or carries on from it."""
    snapshot = _TASK_SETTINGS.get()
    return bool(snapshot and snapshot.actor_scope and snapshot.actor_scope[1].get("scheduled"))


def actor_subagents_availability() -> str | None:
    """Live Settings gate for a bound actor; pure catalog resolvers keep their supplied settings."""
    from ouroboros import config
    from ouroboros.subagent_runtime import subagents_availability

    snapshot = _TASK_SETTINGS.get()
    return subagents_availability(config.load_settings()) if snapshot and snapshot.actor_scope else None


def effective_subagents_mode(*, task: Mapping | None = None, drive_root: Path | None = None) -> str:
    """Settings can withhold the catalog without changing the saved room choice."""
    from ouroboros import config
    from ouroboros.subagent_runtime import subagents_availability

    if subagents_availability(config.load_settings()) != "available":
        return "off"
    return live_subagents_mode(task=task, drive_root=drive_root)


def read_environ() -> Mapping:
    """The environment ``config.load_settings`` overlays now: the process's, or the one a read binds."""
    environ = _READ_ENVIRON.get()
    return os.environ if environ is None else environ


@contextlib.contextmanager
def settings_read_environ(environ: Mapping):
    """Bind the environment the settings loader overlays for reads in this context only."""
    token = _READ_ENVIRON.set(environ)
    try:
        yield
    finally:
        _READ_ENVIRON.reset(token)


def skill_environ() -> dict:
    """The environment a skill read lets stand in for a key its document leaves unset: the task's own (or, outside
    a task, this process's) without the values this process tree mirrored there from its settings document
    (``projected_settings``) — the operator's own variables only."""
    snapshot = _TASK_SETTINGS.get()
    if snapshot is None:
        return process_settings_environ()
    source = snapshot.environ if snapshot.projected_environ is None else snapshot.projected_environ
    return _without_our_mirrors(source, shadows=snapshot.launch_shadows)


def process_settings_environ() -> dict:
    """Operator inputs for installation readers and the next task, never the current task's snapshot."""
    with SETTINGS_ENV_LOCK:
        return _without_our_mirrors(os.environ)


def process_launch_value(key: str, default=None):
    """One ordinary installation setting, with no task overlay or effective mirror."""
    with SETTINGS_ENV_LOCK:
        return operator_inputs(os.environ, keys=frozenset({key})).get(key, default)


def _without_our_mirrors(source: Mapping, *, shadows: Mapping | None = None) -> dict:
    """``source`` without the values its own projection record (``projected_settings``) names as this tree's."""
    ours = _projection_record(source) or {}
    clean = {key: value for key, value in source.items() if key not in ours or ours[key] != _value_digest(value)}
    removed = frozenset(ours) - clean.keys()
    inputs = operator_inputs(source, record=ours, shadows=shadows, keys=removed & launch_keys())
    expose_inputs(clean, ours, inputs)
    return clean


def skill_settings(settings_reader=None, *, strict: bool = False) -> dict:
    """What a skill reads: the settings document as it reads now, in a task or not (owner choice A, #1122).

    The one reader behind a skill's ``PluginAPI.get_settings``, its scripts' and companions' environment, the
    funded-credential disclosure of its handlers and an explicit ``env_from_settings`` selection of commands,
    scripts, verification and services; grants and the manifest allowlist filter a skill's view afterwards; the
    task's review reads keep its snapshot while its model, account and key reads share this view
    (``route_choice``, ``runtime_settings``). The loader lets the
    environment stand in for a key the document leaves unset, and a long-lived process still holds what earlier
    projections mirrored there — this task's start, an earlier task's, the server's it inherited — so a key the owner
    cleared or deleted since would come back. The read overlays ``skill_environ`` instead: our mirrored values never
    stand in, an operator's own variable still does. Nothing here touches the process environment.

    ``strict`` keeps these semantics but raises ``SettingsDocumentUnknown`` for a present document that cannot be
    read as one object, where the default read falls back to defaults. A reader that reads the document says so by
    accepting ``strict`` as ``config.load_settings`` does (an out-of-process child's reader, with its operator
    overlay, does too); one that does not (a fixed snapshot: a catalog's declared inputs, a test) has no document
    to be unknown and reads as given."""
    from ouroboros import config

    reader = settings_reader or config.load_settings
    with settings_read_environ(skill_environ()):
        return dict((reader(strict=True) if strict and _reads_strictly(reader) else reader()) or {})


def _reads_strictly(reader) -> bool:
    import inspect

    try:
        return "strict" in inspect.signature(reader).parameters
    except (TypeError, ValueError):
        return False


def selection_settings(*, settings_reader=None) -> dict:
    """Current effective Settings for an explicit process selection (#2915).

    Reuse the mirror-safe skill reader and the existing route overlay, without
    restoring task values. Defaults and operator variables keep their precedence;
    missing effective keys stay missing. Selection authority belongs to the caller.
    """
    from ouroboros.deployment_policy import effective_settings
    from ouroboros.route_choice import live_settings_overlay

    settings = skill_settings(settings_reader)
    live_settings_overlay(settings)
    return effective_settings(settings)


def runtime_settings(*, settings_reader=None) -> dict:
    """Task document view; explicit process refs instead read selection_settings."""
    from ouroboros import config

    settings = dict((settings_reader or config.load_settings)() or {})
    snapshot = _TASK_SETTINGS.get()
    if snapshot is not None:
        for key in settings.keys() | snapshot.settings.keys():
            if not _next_task_setting(key):
                continue
            if key not in snapshot.settings:
                settings.pop(key, None)
            else:
                settings[key] = copy.deepcopy(snapshot.settings[key])
    from ouroboros.deployment_policy import effective_settings
    from ouroboros.route_choice import live_settings_overlay

    live_settings_overlay(settings)  # route keys read the document as it is now (route_choice)
    return effective_settings(settings)  # an old snapshot never widens what the deployment manages


def runtime_catalog_settings(*, settings_reader=None) -> dict:
    """``runtime_settings`` for a reader of the subagent catalog, which rides no environment
    (``SETTINGS_KEYS_NOT_EXPORTED_TO_ENV``): the task's catalog where its snapshot holds one, else the document read
    strictly — a present document that cannot be read is ``SettingsDocumentUnknown``, for each reader to say in its
    terms, never defaults that read as a factory, empty or Main-only pool. A snapshot holds none after a failed
    task-start reload with no earlier catalog to keep (``subagent_runtime.apply_task_start_settings_or_disclose``)."""
    from ouroboros import config
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    snapshot = _TASK_SETTINGS.get()
    if snapshot is not None and SUBAGENTS_SETTING in snapshot.settings:
        return runtime_settings(settings_reader=settings_reader)
    reader = settings_reader or config.load_settings
    live = reader(strict=True) if _reads_strictly(reader) else reader()
    settings = runtime_settings(settings_reader=lambda: live)
    # Recover only the missing catalog; the task's other next-task choices stay frozen.
    if SUBAGENTS_SETTING in live:
        settings[SUBAGENTS_SETTING] = copy.deepcopy(live[SUBAGENTS_SETTING])
    return settings


def task_settings_snapshot(settings: dict, environ: dict, *, launch_shadows: Mapping | None = None) -> TaskSettingsSnapshot:
    """Keep document-only values and exact projected presence without serializing either."""
    return TaskSettingsSnapshot(
        MappingProxyType(copy.deepcopy(settings)), MappingProxyType(dict(environ)),
        launch_shadows=MappingProxyType(dict(launch_shadows or {})))


class SettingsIntegrityError(RuntimeError):
    """The settings snapshot changed or became unreadable under a strict pin."""


def guard_settings_snapshot_mutation() -> None:
    """Refuse every settings writer while a benchmark snapshot is pinned."""
    if os.environ.get(SETTINGS_INTEGRITY_ENV):
        raise SettingsIntegrityError("strict isolated settings snapshot is immutable")


def guard_live_settings_write(settings_path: Path, home: Path) -> None:
    """Every settings-write precondition: the snapshot pin, then the pytest
    guard on the LIVE settings file (an isolated test root passes through)."""
    guard_settings_snapshot_mutation()
    if os.environ.get("OUROBOROS_ALLOW_LIVE_DATA_TESTS") == "1":
        return
    try:
        live_settings = settings_path.resolve(strict=False) == (
            home / "Ouroboros" / "data" / "settings.json"
        ).resolve(strict=False)
    except OSError:
        live_settings = False
    if ("PYTEST_CURRENT_TEST" in os.environ or "pytest" in sys.modules) and live_settings:
        raise RuntimeError(
            "Refusing to write live Ouroboros settings.json from pytest. "
            "Set OUROBOROS_SETTINGS_PATH/OUROBOROS_DATA_DIR to a temp path, "
            "or OUROBOROS_ALLOW_LIVE_DATA_TESTS=1 for an explicit live-data test."
        )


def expected_settings_sha256() -> str:
    value = str(os.environ.get(SETTINGS_INTEGRITY_ENV, "") or "").strip().lower()
    if value and (len(value) != 64 or any(char not in "0123456789abcdef" for char in value)):
        raise SettingsIntegrityError("settings integrity digest is malformed")
    return value


def read_settings_bytes_verified(settings_path: Path) -> bytes | None:
    """Read one stable file descriptor and verify its complete byte stream."""
    expected = expected_settings_sha256()
    try:
        with settings_path.open("rb") as handle:
            raw = handle.read()
    except FileNotFoundError:
        if expected:
            raise SettingsIntegrityError("settings snapshot is missing") from None
        return None
    except OSError as exc:
        if expected:
            raise SettingsIntegrityError("settings snapshot is unreadable") from exc
        return None
    if expected and hashlib.sha256(raw).hexdigest() != expected:
        raise SettingsIntegrityError("settings snapshot changed")
    return raw


def read_settings_json_verified(settings_path: Path, *, behind_writer: bool = False):
    """Decode the verified snapshot; under a pin a decode failure is typed.

    Returns the parsed JSON value (any type) or ``None`` for an absent or —
    without a pin — unreadable/undecodable file. One helper so the two
    config.py read paths cannot drift apart in their pin semantics. Every
    writer replaces the document whole, except ``save_settings``' fallback for a
    filesystem that cannot rename, which truncates and writes in place under the
    settings lock: a prefix of one JSON object never decodes, so a lock-free read
    (``behind_writer``) that cannot decode reads once more behind that lock. So does
    one that cannot open a present file (Windows: an open meeting a writer's replace).
    """
    raw_bytes = read_settings_bytes_verified(settings_path)
    if raw_bytes is None:
        return _read_behind_the_writer(settings_path) if behind_writer and settings_path.exists() else None
    try:
        return json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        if expected_settings_sha256():
            raise SettingsIntegrityError("settings snapshot is unreadable") from exc
        return _read_behind_the_writer(settings_path) if behind_writer else None


class SettingsDocumentUnknown(RuntimeError):
    """A present settings document could not be read as one JSON object: its values are unknown, not absent."""


def read_settings_json_strict(settings_path: Path, *, behind_writer: bool = False) -> dict | None:
    """``read_settings_json_verified`` that tells absent from unknown: ``None`` only for a file that does not exist;
    an unreadable, undecodable or non-object document (JSON ``null`` included) raises ``SettingsDocumentUnknown``
    after the same single read behind the writer's lock. A pin keeps its typed ``SettingsIntegrityError``."""
    pinned = bool(expected_settings_sha256())
    if pinned:
        value = read_settings_json_verified(settings_path)  # under a pin an absent file is already typed
    else:
        try:
            with settings_path.open("rb") as handle:
                raw = handle.read()
        except FileNotFoundError:
            return None
        except OSError as exc:
            if behind_writer:
                return _strict_behind_the_writer(settings_path)
            raise SettingsDocumentUnknown("settings document is unreadable") from exc
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if behind_writer:
                return _strict_behind_the_writer(settings_path)
            raise SettingsDocumentUnknown("settings document is not valid JSON") from exc
    if not isinstance(value, dict):
        if behind_writer and not pinned:
            return _strict_behind_the_writer(settings_path)
        raise SettingsDocumentUnknown("settings document is not an object")
    return value


def _strict_behind_the_writer(settings_path: Path) -> dict | None:
    from ouroboros import config

    fd = config._acquire_settings_lock()
    try:
        return read_settings_json_strict(settings_path)
    finally:
        config._release_settings_lock(fd)


def _read_behind_the_writer(settings_path: Path):
    """The same read once more, behind the lock a writer holds until its bytes are complete."""
    from ouroboros import config

    fd = config._acquire_settings_lock()
    try:
        return read_settings_json_verified(settings_path)
    finally:
        config._release_settings_lock(fd)


def verify_settings_integrity(settings_path: Path) -> str | None:
    """Verify the strict child pin, returning the observed digest when present."""
    raw = read_settings_bytes_verified(settings_path)
    return hashlib.sha256(raw).hexdigest() if raw is not None else None


class SettingsPublicationRefused(RuntimeError):
    """The physical settings-publication boundary refused to persist these bytes.

    ``cause`` is the typed non-save reason a caller reports. ``"reset_interrupted"``
    is raised ONLY for a proven unfinished owner Reset (the profile witness's own
    ``resetting``). Every other refusal carries its OWN cause (``"witness_unreadable"``,
    ``"witness_invalid"``, ``"state_lock_unavailable"``) and never pretends a Reset was
    observed. Nothing is written and the caller takes no post-save action.
    """

    def __init__(self, cause: str, detail: str = ""):
        super().__init__(detail or cause)
        self.cause = cause


@contextlib.contextmanager
def settings_publication_boundary(drive_root):
    """The one physical publication boundary every settings writer enters around its
    byte commit, at the target profile ``drive_root``.

    It is entered AFTER the caller already holds the settings lock
    (``config._acquire_settings_lock``) and AFTER the persistence prologue and its
    receipts, so the section holds ONLY a confirmed witness read plus the caller's own
    commit; no lock here is held across the transform, the deployment policy, the
    prologue, the receipts, the environment or a restart. It acquires the EXISTING
    target-profile ``state.lock`` (``<drive_root>/locks/state.lock``) once the settings
    lock is already held — settings lock first, profile state lock second — then reads
    the profile witness (``launch_roots.read_witness``):

    - a proven unfinished owner Reset (witness status ``resetting``) refuses with
      ``cause="reset_interrupted"``, the same typed no-save the gateway already returns;
    - an unproved witness (``unreadable``/``invalid``) or an unavailable / expired
      ``state.lock`` refuses with its OWN cause, never pretending a Reset was observed;
      so does an ``OSError`` raised by the acquisition itself (a permission refusal, a name
      that is not a file), which is never mistaken for the caller's own commit error;
    - a confirmed-missing (first use) or ordinary (``ok``) profile yields, and the
      caller's commit runs with its atomicity unchanged — ``config.save_settings`` keeps
      its rename-less in-place fallback; the atomic-only writers keep ``write_text_atomic``.

    On refusal nothing is written and the caller runs no post-save action (no receipt,
    no event); the exception names why nothing was saved. The ``state.lock`` is released
    before any receipt the caller owns, so no lock spans a receipt."""
    from ouroboros.launch_roots import RESETTING, read_witness
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    root = Path(drive_root)
    lock_path = root / "locks" / "state.lock"
    try:
        lock_fd = acquire_exclusive_file_lock(lock_path, owner_aware_stale=True)
    except OSError:  # the ACQUISITION failed, not the caller's commit: nothing was read or written
        log.warning("Target profile state lock could not be acquired; settings not saved", exc_info=True)
        raise SettingsPublicationRefused(
            "state_lock_unavailable",
            "the target profile's state lock could not be taken; settings not saved")
    if lock_fd is None:
        log.warning("Target profile state lock %s is held or expired; settings not saved", lock_path)
        raise SettingsPublicationRefused(
            "state_lock_unavailable",
            "the target profile's state lock is held or expired; settings not saved")
    try:
        status, _witness = read_witness(root)
        if status == RESETTING:
            raise SettingsPublicationRefused(
                "reset_interrupted",
                "an unfinished owner Reset is in progress on this profile; settings not saved")
        if status in ("unreadable", "invalid"):
            raise SettingsPublicationRefused(
                f"witness_{status}",
                f"the profile initialization witness could not be proven ({status}); "
                "settings not saved")
        # ``missing`` (confirmed first use) and ``ok`` (ordinary profile) proceed.
        yield
    finally:
        release_exclusive_file_lock(lock_path, lock_fd)
