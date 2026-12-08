"""What served this installation's engine data, and this pin's start refused on it: two small durable records in the
engine's home.

Claudexor's data is forward-only: an engine raises a floor in its data root, and an older one then refuses that data
(``StartupFailureClass.ENGINE_FLOOR``). Whether this checkout's pin is below what already served, or was already
refused there, is a fact every process needs without asking the engine: the mind's runtime facts after a Restore
(``off_pin_line``), Accounts, Main's one row, Restore's own inspection, and the decided cold-start fallback after them
(council r3, item 28e), which reads the same record.

``DATA_DIR/claudexor/ouroboros-served-engine.json`` (schema 1: ``schema_version``, ``version``, ``build_sha``,
``protocol_major``, ``recorded_at``) lives beside the ownership marker, so it rolls back with a restored
``DATA_DIR/claudexor/`` backup and goes with Reset. Only an authenticated handshake of this installation's own engine
in normal serving mode writes it (``claudexor_daemon``: the liveness probe, ``read_owned_gateway`` and
``ensure_owned_gateway``; never ``recovery_only``, never attach-only, never a foreign home), with validated fields, and
only forward: when it is absent or malformed, for a newer release, or for the same release under another build. A
record that exists but cannot be read keeps its bytes and the next handshake tries again. A process remembers the last
observation it merged into each home and takes the lock again only for another build or after a failed write; it
writes under the ownership marker's lock sidecar, atomically, and logs a failure without breaking the gateway call.

``ouroboros-engine-refusal.json`` beside it (schema 1: ``schema_version``, ``episode``, ``pin_version``,
``pin_build``, ``classification``, ``started_at``, ``ended_at``, ``notice``) is the floor refusal's episode
(``record_refusal``): a refusal of a pin with no standing episode opens one under a fresh id at that refusal's time;
that pin's later refusals continue it; the same normal-mode handshake that writes the served record ends it
(``ended_at``), in any process and whatever became of the control descriptor; a refusal after that end opens a new
episode. ``notice`` is what the owed outbox answered for the episode's one Main row (``note_notice``): null while none
was owed, ``owed`` once queued, ``delivered`` when it had already gone out. The class only words what is said, never a
spawn, stop or retry.
"""

from __future__ import annotations

import json
import logging
import pathlib
import uuid
from typing import Any, Callable, Dict, Optional

log = logging.getLogger(__name__)

SERVED_ENGINE_FILE = "ouroboros-served-engine.json"
REFUSAL_FILE = "ouroboros-engine-refusal.json"
_FIELDS = frozenset({"schema_version", "version", "build_sha", "protocol_major", "recorded_at"})
_REFUSAL_FIELDS = frozenset({"schema_version", "episode", "pin_version", "pin_build", "classification", "started_at",
                             "ended_at", "notice"})
_LOOKED: set = set()  # (record path, version, build): the observation this process last merged into each home's record


def served_engine_path() -> pathlib.Path:
    from ouroboros.claudexor_daemon import owned_config_dir

    return owned_config_dir() / SERVED_ENGINE_FILE


def refusal_path() -> pathlib.Path:
    from ouroboros.claudexor_daemon import owned_config_dir

    return owned_config_dir() / REFUSAL_FILE


def _schema_one(raw: Any, fields: frozenset) -> bool:
    """Exactly ``fields``, under the integer schema tag 1 (JSON ``true`` is no tag)."""
    return (isinstance(raw, dict) and set(raw) == fields and type(raw["schema_version"]) is int
            and raw["schema_version"] == 1)


def _valid(raw: Any) -> Optional[Dict[str, Any]]:
    """The record when every schema-1 field is typed (the integer tag 1, ASCII ``x.y.z``, 40 lowercase hex, an integer
    protocol major, an observation time), else None: a partial, damaged or foreign file is no record."""
    from ouroboros.claudexor_runtime import _GIT_SHA, _SEMVER

    if not _schema_one(raw, _FIELDS):
        return None
    version, build, at = raw["version"], raw["build_sha"], raw["recorded_at"]
    typed = (isinstance(version, str) and version.isascii() and _SEMVER.fullmatch(version)
             and isinstance(build, str) and _GIT_SHA.fullmatch(build)
             and type(raw["protocol_major"]) is int and isinstance(at, str) and at.strip())
    return dict(raw) if typed else None


def _valid_refusal(raw: Any) -> Optional[Dict[str, Any]]:
    """The episode when its schema-1 fields are typed (nonempty texts, ``ended_at`` null or a time, a known notice)."""
    if not _schema_one(raw, _REFUSAL_FIELDS) or raw["notice"] not in (None, "owed", "delivered"):
        return None
    texts = [raw[key] for key in ("episode", "pin_version", "pin_build", "classification", "started_at")]
    ended = raw["ended_at"]
    typed = all(isinstance(text, str) and text.strip() for text in texts) and (
        ended is None or isinstance(ended, str) and ended.strip())
    return dict(raw) if typed else None


def _read_locked(path: pathlib.Path, valid: Callable[[Any], Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """The record at ``path``, read while its writer's lock is held: None when absent or malformed (the writer repairs
    it); a file that exists but cannot be read raises, so its bytes stay for a later attempt."""
    try:
        return valid(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None
    except ValueError:  # not JSON, or not UTF-8
        return None


def _rewrite(path: pathlib.Path, valid: Callable[[Any], Optional[Dict[str, Any]]],
             change: Callable[[Optional[Dict[str, Any]]], Optional[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """One locked read-modify-write under the sidecar lock ``utils.update_json_locked`` holds (``json_update_lock``):
    ``change`` gets the record as read (``_read_locked``) and returns what to write, or None to keep it; the record as
    it stands afterwards."""
    from ouroboros.utils import atomic_write_json, json_update_lock

    with json_update_lock(path):
        held = _read_locked(path, valid)
        written = change(held)
        if written is not None:
            atomic_write_json(path, written)
        return held if written is None else written


def read_served_engine() -> Optional[Dict[str, Any]]:
    """The record, parsed once per file identity (``utils.json_snapshot``); None when absent or invalid."""
    from ouroboros.utils import json_snapshot

    return _valid(json_snapshot(served_engine_path()))


def standing_refusal() -> Optional[Dict[str, Any]]:
    """The floor refusal's episode while it stands (no normal-mode handshake ended it), else None; read once per file
    identity, no engine call."""
    from ouroboros.utils import json_snapshot

    held = _valid_refusal(json_snapshot(refusal_path()))
    return held if held is not None and held["ended_at"] is None and held["classification"] == "engine_floor" else None


def floor_refusal(pin: Any) -> Optional[Dict[str, Any]]:
    """The standing episode when it is ``pin``'s own start refused on data a newer engine used, else None."""
    held = standing_refusal()
    return held if held is not None and pin is not None and held["pin_version"] == pin.version else None


def record_served_engine(body: Any) -> None:
    """Record what an authenticated handshake of this installation's own engine proved serving (``body``: its answer),
    forward only, and end a standing refusal's episode, since that engine serves this data now; nothing in
    recovery-only mode, in attach-only mode or for a foreign home. Never raises."""
    try:
        from ouroboros.claudexor_daemon import _handshake_serving_mode, verify_owned_home
        from ouroboros.claudexor_runtime import release_below
        from ouroboros.config import CLAUDEXOR_PROTOCOL_MAJOR
        from ouroboros.review_run_isolation import attach_home
        from ouroboros.utils import utc_now_iso

        engine = body.get("engine") if isinstance(body, dict) else None
        if not isinstance(engine, dict) or _handshake_serving_mode(body) == "recovery_only" or attach_home():
            return
        observed = _valid({"schema_version": 1, "version": str(engine.get("version") or ""),
                           "build_sha": str(engine.get("sha") or ""), "protocol_major": body.get("protocolMajor"),
                           "recorded_at": utc_now_iso()})
        if observed is None or observed["protocol_major"] != CLAUDEXOR_PROTOCOL_MAJOR:
            return
        path = served_engine_path()
        seen, standing = (str(path), observed["version"], observed["build_sha"]), standing_refusal() is not None
        if (seen in _LOOKED and not standing) or verify_owned_home():
            return
        if standing:
            _rewrite(refusal_path(), _valid_refusal, lambda held: {**held, "ended_at": observed["recorded_at"]}
                     if held is not None and held["ended_at"] is None else None)
        if seen not in _LOOKED:
            version, build = seen[1], seen[2]
            _rewrite(path, _valid, lambda held: observed if held is None or release_below(held["version"], version) or (
                held["version"] == version and held["build_sha"] != build) else None)  # never regressed
            _LOOKED.difference_update([held for held in _LOOKED if held[0] == seen[0]])
            _LOOKED.add(seen)  # merged: the same build is not looked at again in this process
    except Exception:
        log.warning("The record of the engine build that served this data was not written", exc_info=True)


def record_refusal(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The floor refusal's episode for ``record`` (a classified start failure refused on newer data): the standing
    episode of the same pin (version and build) continues; otherwise a new one opens, with a fresh id at this
    refusal's time. None when the record could not be read or written (logged): nothing is said then, and the next
    refusal tries again."""
    from ouroboros.utils import utc_now_iso

    fresh = _valid_refusal({
        "schema_version": 1, "episode": uuid.uuid4().hex, "pin_version": str(record.get("pin_version") or ""),
        "pin_build": str(record.get("pin_build") or ""), "classification": str(record.get("classification") or ""),
        "started_at": str(record.get("at") or utc_now_iso()), "ended_at": None, "notice": None})
    if fresh is None:
        return None

    def opened(held: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        pin = ("pin_version", "pin_build")
        same = held is not None and [held[key] for key in pin] == [fresh[key] for key in pin]
        return None if same and held["ended_at"] is None else fresh  # the same pin refused again continues its episode

    try:
        return _rewrite(refusal_path(), _valid_refusal, opened)
    except Exception:
        log.warning("The engine refusal's episode was not recorded", exc_info=True)
        return None


def note_notice(episode: str, notice: str) -> None:
    """Record ``notice`` (``owed`` or ``delivered``: the owed outbox's answer) for ``episode``'s Main row while that
    episode is still the recorded one and owes none yet. Never raises."""
    try:
        _rewrite(refusal_path(), _valid_refusal, lambda held: {**held, "notice": notice} if (
            held is not None and held["episode"] == episode and held["notice"] is None) else None)
    except Exception:
        log.warning("The engine refusal's notice was not recorded", exc_info=True)


def off_pin_line() -> str:
    """This checkout's pin against the engine data beside it, for the mind and without an engine call: this pin's
    standing floor refusal (the trap sprung, since its first refusal), else the served record's newer release of the
    same protocol major (what happens once that engine stops, and the way out); "" otherwise. Main's route is read only
    when there is something to say."""
    from ouroboros import engine_pin_policy as policy
    from ouroboros.claudexor_runtime import get_runtime_manager, release_below

    pin = get_runtime_manager().pin
    if pin is None:
        return ""
    refused = floor_refusal(pin)
    if refused is not None:
        return " ".join(policy.floor_refusal_lines(pin.version, main=policy.main_on_owned_engine())) + (
            f" (start refused since {refused['started_at']})")
    record = read_served_engine()
    if (record is None or record["protocol_major"] != pin.protocol_major
            or not release_below(pin.version, record["version"])):
        return ""
    transition = policy.engine_pin_transition(pin, (record["version"], record["build_sha"]))
    return " ".join(policy.engine_pin_lines(transition, main=policy.main_on_owned_engine(), subject="This version",
                                            served_at=record["recorded_at"]))


__all__ = ["REFUSAL_FILE", "SERVED_ENGINE_FILE", "floor_refusal", "note_notice", "off_pin_line", "read_served_engine",
           "record_refusal", "record_served_engine", "refusal_path", "served_engine_path", "standing_refusal"]
