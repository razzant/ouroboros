"""This data root's engine history: the Claudexor release that served it.

Claudexor's engine data is forward-only: an engine keeps a floor in its data root, the highest release that opened
it, and refuses a lower release before it publishes a control descriptor. The floor rises when the engine opens its
store, after its transport already answers in recovery-only mode and before normal admission, so a normal-mode
handshake proves the floor is at least that release and a ``recovery_only`` one proves nothing. Ouroboros never reads
the engine's own floor; it keeps this lower bound of it.

``DATA_DIR/claudexor/ouroboros-served-engine.json`` beside the ownership marker (``_schema_version`` 1, the
repository's stamp: ``version``, ``build_sha``, ``protocol_major``, ``recorded_at``) names the highest release that
served this data root in normal mode and the build that last proved it; nothing else is stored. Only an authenticated
normal-mode handshake of this installation's own engine home writes it (``claudexor_daemon``: the liveness probe,
``read_owned_gateway``, the end of ``ensure_owned_gateway``), an explicit binary's too when its identity is typed: it
did serve this data. Never a ``recovery_only`` answer, an attach-only home, an isolated review or a foreign home.
Forward only: a file that is absent or malformed, a lower held release, or the same release under another build is
replaced; a lower observed release never, except this checkout's own pin build (release and build) serving normally
below the record, which proves the data's floor is at or below the pin: the record was stale (a restored backup, a
hand-repaired or reset engine store) and follows it down. The unchanged case, and a record a newer writer stamped,
cost one ``stat`` (``utils.json_snapshot``, which is also the only memo: another process's write, a restored backup or
a deleted file is seen by the next handshake); anything else reads the bytes under the JSON lock, where a file that
cannot be read, or carries a newer stamp, keeps its bytes. A failed write is logged and never fails the gateway call;
the next handshake tries again.

``select_daemon_runtime`` is the cold start (``OwnedClaudexorDaemon.ensure_running``): ``OUROBOROS_CLAUDEXOR_BIN``,
set at all, is the override; no pin, the external binary; a pin strictly below the recorded release of the same
protocol major starts that build's kept tree ``state/cx/<version>-<sha12>`` when it verifies now (a plain directory,
its metadata, its preserved Node, its own ``--probe`` and that probe's heap arguments), with no ``ensure`` and no
download; anything else is the pin. Beside a live engine below the pin it is the pin's ``ensure`` alone, which stages
that pin; no kept build is probed. The record never refuses a spawn: it only adds a candidate, and the engine stays the
judge (a restored backup or a hand-repaired home can leave the record above the real floor). ``kept_cli_command`` is
the same tree's CLI, found from files alone, for that build's graceful stop.

``engine_standing`` is the passive answer the surfaces read after the pin went back (Accounts through
``accounts_view``, the mind's runtime facts, the Restart Claudexor preview, the remote installer's refusal): the
record, the pin's relation to it and what the next cold start runs, from files alone (no subprocess, probe, engine
call or scan by time). A copy found there is checked only when it starts; the words are ``engine_pin_policy``'s.
"""

from __future__ import annotations

import json
import logging
import pathlib
import stat
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

log = logging.getLogger(__name__)

SERVED_ENGINE_FILE = "ouroboros-served-engine.json"
_SCHEMA = 1


def served_path() -> pathlib.Path:
    """Where the record lives: this installation's engine home, beside the ownership marker."""
    from ouroboros.claudexor_daemon import owned_config_dir

    return owned_config_dir() / SERVED_ENGINE_FILE


def _valid(raw: Any) -> Optional[Dict[str, Any]]:
    """The record when its stamp is the integer 1 (JSON ``true`` is no stamp) and every field is typed: a plain ASCII
    ``x.y.z`` release, a 40-hex lowercase build, an integer protocol major and an observation time; else None."""
    from ouroboros.claudexor_runtime import _GIT_SHA, _SEMVER
    from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY

    if not isinstance(raw, dict) or type(raw.get(SCHEMA_VERSION_KEY)) is not int or raw[SCHEMA_VERSION_KEY] != _SCHEMA:
        return None
    version, build, major, at = (raw.get(key) for key in ("version", "build_sha", "protocol_major", "recorded_at"))
    typed = (isinstance(version, str) and version.isascii() and _SEMVER.fullmatch(version)
             and isinstance(build, str) and _GIT_SHA.fullmatch(build)
             and type(major) is int and isinstance(at, str) and at.strip())
    return dict(raw) if typed else None


def _supersedes(observed: Dict[str, Any], held: Dict[str, Any]) -> bool:
    """Whether ``observed`` replaces ``held``: a higher release, the same release under another build, or a lower one
    that is exactly this checkout's pin build (its normal service proves the floor is at or below the pin)."""
    from ouroboros.claudexor_runtime import get_runtime_manager, release_below

    if held["version"] == observed["version"]:
        return held["build_sha"] != observed["build_sha"]
    if release_below(held["version"], observed["version"]):
        return True
    pin = getattr(get_runtime_manager(), "pin", None)
    return pin is not None and (observed["version"], observed["build_sha"]) == (pin.version, pin.build_sha)


def read_served(*, strict: bool = False) -> Optional[Dict[str, Any]]:
    """The record, parsed once per file identity (``utils.json_snapshot``); None when absent or invalid. ``strict``:
    a file that exists but cannot be read raises its ``OSError``, so a reader that must tell unreadable from absent
    (retention, the Restore preview) can; a malformed file is no record either way."""
    from ouroboros.utils import json_snapshot

    try:
        return _valid(json_snapshot(served_path(), strict=strict))
    except ValueError:  # strict: a malformed or non-object file
        return None


def record_served(body: Any) -> None:
    """Record what an authenticated handshake of this installation's own engine proved serving (``body``: its answer),
    forward only (module docstring). Never raises."""
    try:
        from ouroboros.claudexor_daemon import _handshake_serving_mode, verify_owned_home
        from ouroboros.config import CLAUDEXOR_PROTOCOL_MAJOR
        from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY, read_schema_version
        from ouroboros.review_run_isolation import attach_home, run_cap_from_env
        from ouroboros.utils import json_snapshot, utc_now_iso

        engine = body.get("engine") if isinstance(body, dict) else None
        if not isinstance(engine, dict) or _handshake_serving_mode(body) == "recovery_only":
            return
        observed = _valid({SCHEMA_VERSION_KEY: _SCHEMA, "version": engine.get("version"), "build_sha": engine.get("sha"),
                           "protocol_major": body.get("protocolMajor"), "recorded_at": utc_now_iso()})
        if observed is None or observed["protocol_major"] != CLAUDEXOR_PROTOCOL_MAJOR:
            return
        document = json_snapshot(served_path())
        if read_schema_version(document) > _SCHEMA:
            return  # a newer writer's record keeps its bytes: seen in the snapshot, no lock
        held = _valid(document)
        if held is not None and not _supersedes(observed, held):
            return  # this build or a higher release is already recorded: one stat, no lock
        if attach_home() is not None or run_cap_from_env() is not None or verify_owned_home():
            return
        path = served_path()
        if path.parent.is_dir():  # the engine home holds the record; a record never creates it
            _merge(path, observed)
    except Exception:
        log.warning("The record of the engine build that served this data was not written", exc_info=True)


def _merge(path: pathlib.Path, observed: Dict[str, Any]) -> None:
    """Under the JSON lock, from the bytes read there: write ``observed`` when the file is absent or malformed or
    ``observed`` supersedes what it holds; a file that cannot be read, or carries a newer stamp, keeps its bytes."""
    from ouroboros.contracts.schema_versions import read_schema_version
    from ouroboros.utils import atomic_write_json, json_update_lock

    with json_update_lock(path):
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            raw = None
        except OSError:
            log.warning("The record of the engine build that served this data cannot be read; its bytes stay",
                        exc_info=True)
            return
        if raw is not None:
            try:
                document = json.loads(raw.decode("utf-8"))
            except ValueError:  # not JSON, or not UTF-8: no record, repaired below
                document = None
            if read_schema_version(document) > _SCHEMA:
                return  # a newer writer's record: never downgraded here
            held = _valid(document)
            if held is not None and not _supersedes(observed, held):
                return
        atomic_write_json(path, observed, fsync=True)


@dataclass(frozen=True)
class SelectedRuntime:
    """What a cold start spawns: ``command`` and its ``source`` (``managed``: the pin; ``preserved``: the recorded
    build's kept tree; ``override``: ``OUROBOROS_CLAUDEXOR_BIN``; ``external``: no pin), with the release and build it
    names (empty for an override or external binary, whose identity only its own handshake proves)."""

    command: List[str]
    source: str
    version: str = ""
    build_sha: str = ""


def select_daemon_runtime(runtime_manager: Any, *, cold_start: bool = True) -> SelectedRuntime:
    """The next spawn's runtime (module docstring). ``runtime_manager.ensure()`` keeps preparing every source but the
    kept build, and its typed refusal propagates as before; a kept build that does not verify is logged once and the
    pin starts. The kept build is a cold start's: beside a live engine below the pin (``cold_start`` false) this is the
    pin's ``ensure`` alone, which stages that pin, and no kept build is read or probed."""
    from ouroboros.claudexor_runtime import ClaudexorRuntimeError, _explicit_binary, release_below

    if any(_explicit_binary()):  # set, valid or not: the override runs or its own refusal stands
        return SelectedRuntime(runtime_manager.ensure(), "override")
    pin = getattr(runtime_manager, "pin", None)
    if pin is None:  # unpublished or unreadable: the external binary, or the pin's own error
        return SelectedRuntime(runtime_manager.ensure(), "external")
    record = read_served() if cold_start else None
    if (record is not None and release_below(pin.version, record["version"])
            and record["protocol_major"] == getattr(pin, "protocol_major", None)):
        try:
            return SelectedRuntime(_kept_daemon_command(runtime_manager, record), "preserved",
                                   record["version"], record["build_sha"])
        except (ClaudexorRuntimeError, OSError) as exc:
            log.warning("Claudexor %s (%s), recorded as having served this data above the pinned %s, cannot start "
                        "from its kept copy (%s: %s); the pin starts and the engine judges it", record["version"],
                        record["build_sha"][:12], pin.version, getattr(exc, "code", type(exc).__name__), exc)
    return SelectedRuntime(runtime_manager.ensure(), "managed", pin.version, pin.build_sha)


def _kept_tree(version: str, build_sha: str, protocol_major: int) -> Tuple[pathlib.Path, Dict[str, Any]]:
    """The exact kept tree ``state/cx/<version>-<sha12>`` and its metadata when both name that build: a plain directory
    (never a link or a Windows reparse point), its ``managed-runtime.json`` naming the release, the full build and the
    protocol major, its entry (and CLI, when named) present; ``(tree, {})`` otherwise. Files only, no scan."""
    from ouroboros.claudexor_runtime import ClaudexorRuntimeManager, managed_runtime_root

    tree = managed_runtime_root() / f"{version}-{build_sha[:12]}"
    try:
        info = tree.lstat()
    except OSError:
        return tree, {}
    if not stat.S_ISDIR(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        return tree, {}
    meta = ClaudexorRuntimeManager._read_metadata(tree)
    named = (meta.get("version"), meta.get("build_sha"), meta.get("protocol_major"))
    return (tree, meta) if named == (version, build_sha, protocol_major) else (tree, {})


def _kept_daemon_command(runtime_manager: Any, record: Dict[str, Any]) -> List[str]:
    """The recorded build's kept tree as the daemon command, verified now (the spawn path only): the tree and its
    metadata (``_kept_tree``), its preserved Node, the build's own ``--probe`` reporting exactly that release and
    build, and that probe's heap arguments by the managed rule (``_daemon_command``: an explicit ``NODE_OPTIONS`` heap
    option wins). Raises the ``ClaudexorRuntimeError`` (or ``OSError``) of the first check that fails."""
    from ouroboros.claudexor_runtime import ClaudexorRuntimeError

    version, build = record["version"], record["build_sha"]
    tree, meta = _kept_tree(version, build, record["protocol_major"])
    if not meta:
        raise ClaudexorRuntimeError("runtime_kept_tree_unavailable", f"{tree} is not a verified copy of {version}")
    node = runtime_manager._resolve_preserved_node(meta["node_version"])
    if not node:
        raise ClaudexorRuntimeError("runtime_serving_node_unavailable", f"Node {meta['node_version']} is not kept here")
    command = [node, str(tree / pathlib.PurePosixPath(meta["entrypoint"]))]
    probe, _node_version = runtime_manager._probe_payload(command, expected_node_version=meta["node_version"])
    if (str(probe.get("version") or ""), str(probe.get("buildSha") or "")) != (version, build):
        raise ClaudexorRuntimeError("runtime_probe_identity_mismatch", f"the kept copy's probe does not name {version}")
    return runtime_manager._daemon_command(command, probe)


def _kept_node(node_version: str) -> str:
    """The Node a kept build of ``node_version`` starts on, looked for where ``_resolve_preserved_node`` looks, in its
    order (this platform's managed generations by their record, then the app's bundled Node), from files alone: nothing
    is run, so its version, like the whole copy, is checked only when it starts; ``""`` when none is here."""
    from ouroboros.claudexor_node_seed import node_record
    from ouroboros.claudexor_runtime import _NODE_META_FILENAME, _NODE_META_SCHEMA_VERSION, ClaudexorRuntimeManager
    from ouroboros.platform_layer import bundled_resource_bases, embedded_node_candidates, node_distribution_platform

    platform_key, candidates = node_distribution_platform(), []
    for root in ClaudexorRuntimeManager._node_roots(node_version, platform_key) if platform_key else []:
        record = node_record(root / _NODE_META_FILENAME, (1, _NODE_META_SCHEMA_VERSION))
        if (record.get("version"), record.get("platform")) == (node_version, platform_key):
            candidates.append(embedded_node_candidates(root)[0])
    candidates += [node for base in bundled_resource_bases() for node in embedded_node_candidates(base)]
    for candidate in candidates:
        try:
            if candidate.is_file():
                return str(candidate)
        except OSError:
            continue
    return ""


def kept_cli_command(version: str, build_sha: str) -> List[str]:
    """The CLI of the serving build ``version``/``build_sha`` when it is not the pin's: its kept tree's
    ``cli_entrypoint`` run by its kept Node, found from files alone (no probe, no download, nothing written), for that
    build's own graceful stop; ``[]`` for the pin's build, an identity the handshake did not type, or a copy not here."""
    from ouroboros.claudexor_runtime import _GIT_SHA, _SEMVER, get_runtime_manager
    from ouroboros.config import CLAUDEXOR_PROTOCOL_MAJOR

    if not (isinstance(version, str) and version.isascii() and _SEMVER.fullmatch(version)
            and isinstance(build_sha, str) and _GIT_SHA.fullmatch(build_sha)):
        return []
    try:
        pin = getattr(get_runtime_manager(), "pin", None)
        if pin is not None and (version, build_sha) == (pin.version, pin.build_sha):
            return []
        tree, meta = _kept_tree(version, build_sha, CLAUDEXOR_PROTOCOL_MAJOR)
        node = _kept_node(meta["node_version"]) if meta.get("cli_entrypoint") else ""
        return [node, str(tree / pathlib.PurePosixPath(meta["cli_entrypoint"]))] if node else []
    except (OSError, ValueError):
        log.warning("The kept CLI of Claudexor %s could not be looked up", version, exc_info=True)
        return []


def fallback_start_row(selected: SelectedRuntime) -> Dict[str, Any]:
    """The one WARNING and the typed supervisor row of a spawn that started a kept build below which the pin lies."""
    from ouroboros.claudexor_runtime import get_runtime_manager
    from ouroboros.utils import utc_now_iso

    pin = get_runtime_manager().pin
    pinned = (getattr(pin, "version", "") or "unknown", getattr(pin, "build_sha", "") or "unknown")
    log.warning("Starting the kept Claudexor %s (%s): this version pins the older %s, which cannot open the data %s "
                "already served; the pairing runs off its pin", selected.version, selected.build_sha[:12], pinned[0],
                selected.version)
    return {"ts": utc_now_iso(), "type": "claudexor_daemon_fallback_start", "pin_version": pinned[0],
            "pin_build": pinned[1], "selected_version": selected.version, "selected_build_sha": selected.build_sha,
            "reason": "below_served_engine"}


def engine_standing() -> Dict[str, Any]:
    """Where this computer's engine stands against this checkout's pin, from files alone: ``record`` (the served record
    or None), ``pin`` (its release, ``""`` without one), ``relation`` of the pin to the record (``at_or_above``;
    ``below``; ``major_differs``: below it under another protocol major; ``unknown``: no record or no pin), ``copy``
    (the record's exact kept tree and a Node to start it on are here, ``_kept_node``; checked only when it starts) and
    ``next_start``, what the next cold start runs: ``override`` (``OUROBOROS_CLAUDEXOR_BIN``), ``preserved`` (that copy)
    or ``pin``."""
    from ouroboros.claudexor_runtime import _explicit_binary, get_runtime_manager, release_below

    pin = getattr(get_runtime_manager(), "pin", None)
    record = read_served()
    relation, copy = "unknown", False
    if pin is not None and record is not None:
        if not release_below(pin.version, record["version"]):
            relation = "at_or_above"
        elif record["protocol_major"] != pin.protocol_major:
            relation = "major_differs"
        else:
            relation = "below"
            _tree, meta = _kept_tree(record["version"], record["build_sha"], record["protocol_major"])
            copy = bool(meta) and bool(_kept_node(meta["node_version"]))
    next_start = "override" if any(_explicit_binary()) else "preserved" if copy else "pin"
    return {"record": record, "pin": pin.version if pin is not None else "", "relation": relation, "copy": copy,
            "next_start": next_start}


def accounts_view(runtime: Dict[str, Any], *, running: bool) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Accounts' runtime projection read through the standing, and its one server sentence (``engine_standing`` in
    ``engine_pin_policy.standing_lines``' words; absent when there is none). A stopped engine under a pin below the
    record: with the kept copy here, ``ready`` naming that build (``version``) beside the pin (``target_version``), since
    Connect starts that copy; without it, never ``update_available``, which would install the lower pin (``missing``).
    A running engine keeps its own projection (``newer_serving`` above the pin)."""
    from ouroboros.engine_pin_policy import standing_lines

    standing = engine_standing()
    said = " ".join(standing_lines(standing))
    note = {"engine_standing": said} if said else {}
    if running or standing["relation"] not in ("below", "major_differs"):
        return runtime, note
    if standing["next_start"] == "preserved":
        record = standing["record"]
        return {**runtime, "state": "ready", "version": record["version"], "build_sha": record["build_sha"],
                "target_version": standing["pin"], "staged_version": ""}, note
    return ({**runtime, "state": "missing"} if runtime.get("state") == "update_available" else runtime), note


__all__ = ["SERVED_ENGINE_FILE", "SelectedRuntime", "accounts_view", "engine_standing", "fallback_start_row",
           "kept_cli_command", "read_served", "record_served", "select_daemon_runtime", "served_path"]
