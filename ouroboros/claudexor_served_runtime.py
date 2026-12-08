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
replaced; a lower observed release never. The unchanged case costs one ``stat`` (``utils.json_snapshot``, which is
also the only memo: another process's write, a restored backup or a deleted file is seen by the next handshake);
anything else reads the bytes under the JSON lock, where a file that cannot be read, or carries a newer stamp, keeps
its bytes. A failed write is logged and never fails the gateway call; the next handshake tries again.
"""

from __future__ import annotations

import json
import logging
import pathlib
from typing import Any, Dict, Optional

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
    """Whether ``observed`` replaces ``held``: a higher release, or the same release under another build."""
    from ouroboros.claudexor_runtime import release_below

    return release_below(held["version"], observed["version"]) or (
        held["version"] == observed["version"] and held["build_sha"] != observed["build_sha"])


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
        from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY
        from ouroboros.review_run_isolation import attach_home, run_cap_from_env
        from ouroboros.utils import utc_now_iso

        engine = body.get("engine") if isinstance(body, dict) else None
        if not isinstance(engine, dict) or _handshake_serving_mode(body) == "recovery_only":
            return
        observed = _valid({SCHEMA_VERSION_KEY: _SCHEMA, "version": engine.get("version"), "build_sha": engine.get("sha"),
                           "protocol_major": body.get("protocolMajor"), "recorded_at": utc_now_iso()})
        if observed is None or observed["protocol_major"] != CLAUDEXOR_PROTOCOL_MAJOR:
            return
        held = read_served()
        if held is not None and not _supersedes(observed, held):
            return  # this build or a higher release is already recorded: one stat, no lock
        if attach_home() is not None or run_cap_from_env() is not None or verify_owned_home():
            return
        _merge(served_path(), observed)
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


__all__ = ["SERVED_ENGINE_FILE", "read_served", "record_served", "served_path"]
