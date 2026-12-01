"""Local fact snapshots for a run on a bound remote engine.

Readers open final/telemetry.yaml and attempts/*/{attempt.yaml,events.jsonl} through the local runDir. A read
publishes that directory only when the requested facts arrived whole. New snapshot paths include the SSH principal,
store and exact run identifier; earlier terminal receipts keep their literal runDir and need no migration.
Each read shares one ReturnBudget among its files. A short poll never uses the SSH fallback.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import posixpath
import re
import shlex
import shutil
import tempfile
import time
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple
from urllib.parse import quote

from ouroboros import remote_collector as collector
from ouroboros import remote_returns as returns
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.remote_stops import TUNNEL_HOME, TUNNEL_RELATIVE_HOME

_FACT_FILE = re.compile(r"final/telemetry\.yaml|attempts/(?!\.\.?/)[^/]+/(?:attempt\.yaml|events\.jsonl)")
_RECIPIENT = ("connection", "ssh_host", "engine_home", "principal", "store")
_LIVE_SNAPSHOT_GRACE_SEC = 600.0
_LIVE_SNAPSHOTS_KEPT = 3
_FACT_SHELF_LEAF = "_facts"
FACT_SHELF = (*TUNNEL_HOME, _FACT_SHELF_LEAF)  # under the data root: every folder ``fact_mirror_root`` names


def time_left(deadline: Optional[float]) -> Optional[float]:
    if deadline is None:
        return None
    left = deadline - time.monotonic()
    if left <= 0:
        raise ClaudexorUnavailable("poll_wall_timeout", "The remote run read used its transport budget.")
    return left


def fact_mirror_root(facts: Mapping[str, Any], run_id: str) -> pathlib.Path:
    """An engine's run in the installation mirror. Neither a connection name nor a run ID is a filesystem selector."""
    from ouroboros import config
    from ouroboros.execution_domain import REMOTE_ENGINE, engine_key

    place = hashlib.sha256(json.dumps(engine_key({**facts, "kind": REMOTE_ENGINE})).encode("utf-8")).hexdigest()
    run = hashlib.sha256(str(run_id).encode("utf-8")).hexdigest()
    return pathlib.Path(config.DATA_DIR) / TUNNEL_RELATIVE_HOME / _FACT_SHELF_LEAF / place[:32] / run[:32]


def on_fact_shelf(folder: Any) -> bool:
    """Whether ``folder`` lies on the shelf ``fact_mirror_root`` builds, read as a native Windows or POSIX path string
    without IO: the only local ``runDir`` a remote read exposes (``RemoteEngineGateway.get_run``)."""
    parts = pathlib.PureWindowsPath(str(folder)).parts  # splits on "/" and "\\" alike, whichever system wrote it
    return any(parts[at:at + len(FACT_SHELF)] == FACT_SHELF for at in range(len(parts)))


def recipient_gap(facts: Mapping[str, Any]) -> str:
    return "" if all(str(facts.get(key) or "") for key in _RECIPIENT) else "remote_engine_unproven"


def _prune_live_snapshots(folder: pathlib.Path, *, keep: pathlib.Path) -> None:
    """Drop live snapshots beyond the newest few once they are older than the grace (never ``keep``)."""
    try:
        snapshots = sorted((path for path in folder.iterdir() if path.is_dir() and path != keep),
                           key=lambda path: path.stat().st_mtime, reverse=True)
    except OSError:
        return
    cutoff = time.time() - _LIVE_SNAPSHOT_GRACE_SEC
    for path in snapshots[_LIVE_SNAPSHOTS_KEPT - 1:]:
        try:
            if path.stat().st_mtime < cutoff:
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            continue


class _Charged:
    """Charge bytes as they land and recheck the destination disk before each write. HTTP can unwind on refusal;
    the SSH pipe must keep draining, with its initial wire limit still binding if free space grows."""

    def __init__(self, out: Any, budget: Any, where: pathlib.Path, *, raising: bool, limit: Optional[int] = None,
                 over: str = "") -> None:
        self.out, self.budget, self.where, self.raising, self.cut, self.error = out, budget, where, raising, "", ""
        self.limit, self.over, self.seen = limit, over, 0

    def write(self, chunk: bytes) -> int:
        self.seen += len(chunk)
        if not (self.cut or self.error):
            if self.limit is not None and self.seen > self.limit:
                self.cut = self.over
            elif not self.budget.fits(len(chunk), where=self.where):
                self.cut = self.budget.short(size=len(chunk))[1]
            else:
                try:
                    self.out.write(chunk)
                except OSError as exc:
                    self.error = returns.errno_name(exc)
                else:
                    self.budget.spend(len(chunk))
        if self.raising and (self.cut or self.error):
            raise ClaudexorUnavailable(self.cut or self.error, "The run fact could not be kept here.")
        return len(chunk)


class FactMirror:
    """Fact-file collection for RemoteEngineGateway, using its own tunnel and artifact transport."""

    def mirror_run_facts(self, run_id: str, state: str, remote_dir: str = "", *, deadline: Optional[float] = None,
                         names: Iterable[str] = ()) -> Tuple[Optional[pathlib.Path], Dict[str, Any]]:
        """Return a complete local snapshot or the reason it is unavailable. A job handle and the canonical run ID
        in its checked detail name the same run. Live reads omit the event logs; terminal settlement keeps them."""
        from ouroboros.delegate_custody import TERMINAL_STATES
        from ouroboros.remote_engines import remote_path_error

        if gap := recipient_gap(self.tunnel):
            return None, {"state": "unread", "code": gap}
        try:
            listing = self._request("GET", f"/v2/runs/{quote(str(run_id), safe='')}/artifacts",
                                    timeout_sec=time_left(deadline))
        except ClaudexorUnavailable as exc:
            return None, {"state": "unread", "code": exc.code}
        rows, known = (listing.get("artifacts") if isinstance(listing, dict) else None), {str(run_id), *map(str, names)}
        if not isinstance(rows, list) or not all(isinstance(row, dict) and isinstance(row.get("path"), str)
                                                 for row in rows):
            return None, {"state": "unread", "code": "remote_listing_malformed"}
        named_run = listing.get("runId")
        if not isinstance(named_run, str) or not named_run:
            return None, {"state": "unread", "code": "remote_listing_malformed"}
        if named_run not in known:
            return None, {"state": "unread", "code": "remote_run_mismatch"}
        terminal = state in TERMINAL_STATES
        named = sorted({row["path"] for row in rows if row.get("kind") != "directory"
                        and _FACT_FILE.fullmatch(row["path"]) and (terminal or not row["path"].endswith("events.jsonl"))})
        unread = {path: "remote_name_unusable" for path in named if not returns.plain_relative(path)}
        twins = returns.same_name_here((path, False) for path in named if path not in unread)
        unread.update({path: "remote_name_ambiguous" for path in twins})
        wanted = [path for path in named if path not in unread]
        home = remote_dir if not remote_path_error(remote_dir, home_ok=False) and posixpath.basename(
            remote_dir.rstrip("/")) in known else ""
        reading: Optional[pathlib.Path] = None
        try:
            base = fact_mirror_root(self.tunnel, run_id)
            base.mkdir(parents=True, exist_ok=True, mode=0o700)
            reading = pathlib.Path(tempfile.mkdtemp(prefix=".read-", dir=base))
            budget = returns.ReturnBudget(reading)
            digests: Dict[str, str] = {}
            for path in wanted:
                target = reading / path
                try:
                    timeout = time_left(deadline)
                    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                    digests[path] = self._fetch_fact(run_id, path, target, home, budget, timeout_sec=timeout)
                except (ClaudexorUnavailable, OSError) as exc:
                    unread[path] = str(getattr(exc, "code", "") or type(exc).__name__)
                    target.unlink(missing_ok=True)  # its bytes stay charged; no partial file remains for the next read
            if unread:
                return None, {"state": "partial", "unread": unread, "read": sorted(digests)}
            identity = hashlib.sha256(json.dumps({"state": state, "files": sorted(digests.items())},
                                                 sort_keys=True).encode("utf-8")).hexdigest()
            shelf = base / "final" if terminal else base / "live"
            folder = shelf / identity[:32]
            shelf.mkdir(parents=True, exist_ok=True, mode=0o700)
            try:
                os.rename(reading, folder)
            except OSError:
                if not folder.is_dir():
                    raise
            if not terminal:
                _prune_live_snapshots(shelf, keep=folder)
            return folder, {"state": "mirrored", "snapshot": identity, "files": dict(sorted(digests.items()))}
        except OSError as exc:
            return None, {"state": "unread", "code": type(exc).__name__}
        finally:
            if reading is not None:
                shutil.rmtree(reading, ignore_errors=True)

    def _fetch_fact(self, run_id: str, path: str, target: pathlib.Path, home: str, budget: Any, *,
                    timeout_sec: Optional[float] = None) -> str:
        """Return a digest of the complete fact. Only an ordinary 413 with the run's folder permits a bounded SSH read."""
        from ouroboros.remote_engines import ssh_failure

        where = target.parent
        try:
            with open(target, "wb") as out:
                measured = self.stream_run_artifact(run_id, path, _Charged(out, budget, where, raising=True),
                                                    timeout_sec=timeout_sec)
            return str((measured or {}).get("sha256") or "") or returns.file_digest(target)
        except ClaudexorUnavailable as exc:
            if timeout_sec is not None or exc.status_code != 413 or not home:
                raise
        what = f"Reading the run's {path}"
        room = budget.room(copies=1)
        over = budget.short(size=room + 1)[1]
        with open(target, "wb") as out:
            sink = _Charged(out, budget, where, raising=False, limit=room, over=over)
            script = collector.bounded(f"cat {shlex.quote(posixpath.join(home, path))}", room)
            answer = returns.host_step(self.tunnel, script, sink, what)
        if sink.error or sink.cut:
            raise ClaudexorUnavailable(sink.error or sink.cut, "The run fact could not be kept here.")
        if code := int(getattr(answer, "code", 0) or 0):
            raise ssh_failure(code, bytes(getattr(answer, "stderr", b"") or b""),
                              f"{what} on {self.tunnel['connection']}")
        return returns.file_digest(target)
