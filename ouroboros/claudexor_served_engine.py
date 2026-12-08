"""The engine build that served this installation's engine data: one small durable record in the engine's home.

Claudexor's data is forward-only: an engine raises a floor in its data root, and an older one then refuses that data
(``StartupFailureClass.ENGINE_FLOOR``). Whether this checkout's pin is below what already served is a fact every
process needs without asking the engine: the mind's runtime facts after a Restore (``off_pin_line``), and the decided
cold-start fallback after it (council r3, item 28e), which reads the same record.

``DATA_DIR/claudexor/ouroboros-served-engine.json`` (schema 1: ``schema_version``, ``version``, ``build_sha``,
``protocol_major``, ``recorded_at``) lives beside the ownership marker, so it rolls back with a restored
``DATA_DIR/claudexor/`` backup and goes with Reset. Only an authenticated handshake of this installation's own engine
in normal serving mode writes it (``claudexor_daemon``: the liveness probe, ``read_owned_gateway`` and
``ensure_owned_gateway``; never ``recovery_only``, never attach-only, never a foreign home), with validated fields, and
only forward: when it is absent or invalid, for a newer release, or for the same release under another build. A
process looks once per build (a memo spares disk I/O after that), writes as the ownership marker does (locked, atomic),
and logs a failed write without breaking the gateway call it rides on.
"""

from __future__ import annotations

import logging
import pathlib
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)

SERVED_ENGINE_FILE = "ouroboros-served-engine.json"
_FIELDS = frozenset({"schema_version", "version", "build_sha", "protocol_major", "recorded_at"})
_LOOKED: set = set()  # (record path, version, build) this process has already recorded or found recorded


def served_engine_path() -> pathlib.Path:
    from ouroboros.claudexor_daemon import owned_config_dir

    return owned_config_dir() / SERVED_ENGINE_FILE


def _valid(raw: Any) -> Optional[Dict[str, Any]]:
    """The record when every schema-1 field is typed (ASCII ``x.y.z``, 40 lowercase hex, an integer protocol major, a
    time), else None: a partial or foreign file is no record."""
    from ouroboros.claudexor_runtime import _GIT_SHA, _SEMVER

    if not isinstance(raw, dict) or set(raw) != _FIELDS or raw["schema_version"] != 1:
        return None
    version, build = raw["version"], raw["build_sha"]
    typed = (isinstance(version, str) and version.isascii() and _SEMVER.fullmatch(version)
             and isinstance(build, str) and _GIT_SHA.fullmatch(build)
             and type(raw["protocol_major"]) is int and isinstance(raw["recorded_at"], str))
    return dict(raw) if typed else None


def read_served_engine() -> Optional[Dict[str, Any]]:
    """The record, parsed once per file identity (``utils.json_snapshot``); None when absent or invalid."""
    from ouroboros.utils import json_snapshot

    return _valid(json_snapshot(served_engine_path()))


def record_served_engine(body: Any) -> None:
    """Record what an authenticated handshake of this installation's own engine proved serving (``body``: its answer),
    forward only; nothing in recovery-only mode, in attach-only mode or for a foreign home. Never raises."""
    try:
        from ouroboros.claudexor_daemon import _handshake_serving_mode, verify_owned_home
        from ouroboros.claudexor_runtime import release_below
        from ouroboros.config import CLAUDEXOR_PROTOCOL_MAJOR
        from ouroboros.review_run_isolation import attach_home
        from ouroboros.utils import update_json_locked, utc_now_iso

        engine = body.get("engine") if isinstance(body, dict) else None
        if not isinstance(engine, dict) or _handshake_serving_mode(body) == "recovery_only":
            return
        path, version, build = served_engine_path(), str(engine.get("version") or ""), str(engine.get("sha") or "")
        if (str(path), version, build) in _LOOKED or attach_home() is not None:
            return
        _LOOKED.add((str(path), version, build))
        observed = _valid({"schema_version": 1, "version": version, "build_sha": build,
                           "protocol_major": body.get("protocolMajor"), "recorded_at": utc_now_iso()})
        if observed is None or observed["protocol_major"] != CLAUDEXOR_PROTOCOL_MAJOR or verify_owned_home():
            return

        def forward(current: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            held = _valid(current)
            if held is None or release_below(held["version"], version) or (
                    held["version"] == version and held["build_sha"] != build):
                return observed
            return None  # this build, or a newer release, is already recorded: never regressed

        update_json_locked(path, forward)
    except Exception:
        log.warning("The record of the engine build that served this data was not written", exc_info=True)


def off_pin_line(root: Any) -> str:
    """This checkout's pin below what already served the engine data beside it, for the mind and without an engine
    call: this pin's standing start refusal on that data (``claudexor_exit_facts``: the trap sprung, with when it was
    observed), else the record's newer release of the same protocol major (what happens once that engine stops, and
    the way out); "" otherwise. Main's route is read only when there is something to say."""
    from ouroboros import engine_pin_policy as policy
    from ouroboros.claudexor_exit_facts import floor_refusal, saved_facts
    from ouroboros.claudexor_runtime import get_runtime_manager, release_below

    pin = get_runtime_manager().pin
    if pin is None:
        return ""
    refused = floor_refusal(saved_facts(root), pin)
    if refused is not None:
        return " ".join(policy.floor_refusal_lines(pin.version, main=policy.main_on_owned_engine())) + (
            f" (start refused, observed {refused.get('at') or 'at an unknown time'})")
    record = read_served_engine()
    if (record is None or record["protocol_major"] != pin.protocol_major
            or not release_below(pin.version, record["version"])):
        return ""
    transition = policy.engine_pin_transition(pin, (record["version"], record["build_sha"]))
    return " ".join(policy.engine_pin_lines(transition, main=policy.main_on_owned_engine(), subject="This version",
                                            served_at=record["recorded_at"]))


__all__ = ["SERVED_ENGINE_FILE", "off_pin_line", "read_served_engine", "record_served_engine", "served_engine_path"]
