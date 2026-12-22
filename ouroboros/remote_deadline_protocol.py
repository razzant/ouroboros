"""Decode run-deadline/1 capabilities, clock measurements, snapshots and control receipts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Tuple

CAPABILITY = "run-deadline/1"
SAFETY_SEC = 2.0  # subtracted beside half the round trip when a local moment is said in server time
BOUNDARIES = ("cgroup", "marker")
UPDATE_COMMAND = "claudexor update"  # what the owner runs on that computer (the engine's own updater)
ARMED, ENFORCING, EXPIRED, CLOSED = "armed", "enforcing", "expired", "closed"
DEADLINE_STATES = frozenset({ARMED, ENFORCING, EXPIRED, CLOSED})
NOTHING_TO_RENEW = frozenset({"run_deadline_closed", "run_deadline_absent"})  # ended, with a deadline or not
PATCH_READBACK_CODES = NOTHING_TO_RENEW | {"run_deadline_revision_conflict", "run_deadline_expired"}
_PRESS_NOT_FINAL = PATCH_READBACK_CODES | {"daemon_unreachable", "run_deadline_record_unavailable"}


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _epoch(text: Any) -> Optional[float]:
    try:
        return datetime.fromisoformat(str(text).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def deadline_path(run_id: str) -> str:
    return f"/v2/runs/{run_id}/deadline"


def snapshot(answer: Any) -> Optional[dict]:
    """The snapshot in a direct answer, a start receipt, a lookup, or a ControlProblem; None without one."""
    body = getattr(answer, "problem", answer)
    if not isinstance(body, Mapping):
        return None
    for found in (body.get("context", {}).get("deadline") if isinstance(body.get("context"), Mapping) else None,
                  body.get("handle", {}).get("deadline") if isinstance(body.get("handle"), Mapping) else None,
                  body.get("deadline")):
        if isinstance(found, Mapping) and ("at" in found or "state" in found):
            return dict(found)
    return dict(body) if "at" in body and "revision" in body else None


def whole_snapshot(snapshot: Any) -> bool:
    """Whether the snapshot names a deadline whole: a readable ``at`` and a whole revision number from 0."""
    if not isinstance(snapshot, Mapping):
        return False
    revision = snapshot.get("revision")
    return _epoch(snapshot.get("at")) is not None and type(revision) is int and revision >= 0


def enforcement_report(value: Any) -> Optional[dict]:
    """The engine's own stop report and its detail (or reason); None when absent."""
    if isinstance(value, str) and value:
        return {"result": value[:40], "reason": ""}
    if isinstance(value, Mapping):
        result = value.get("result") or value.get("state") or value.get("outcome") or ""
        return {"result": str(result)[:40], "reason": str(value.get("detail") or value.get("reason") or "")[:300]}
    return None


def matching_receipt(answer: Any, asked: Mapping[str, Any], *, require_state: bool = True) -> bool:
    """Whether the snapshot names the request's exact next revision and deadline on the wire."""
    if not isinstance(answer, Mapping) or (require_state and answer.get("state") not in DEADLINE_STATES):
        return False
    revision, at, wanted = answer.get("revision"), _epoch(answer.get("at")), _epoch(asked.get("at"))
    return (type(revision) is int and revision == int(asked.get("revision") or 0) + 1 and at is not None
            and at == wanted)


def patch_problem(exc: Any, run_id: str) -> str:
    """A parsed ControlProblem from this run's physical PATCH, not an HTTP status retained after a broken read."""
    body = getattr(exc, "problem", None)
    return exc.code if (getattr(exc, "_problem_parsed", False) is True
                        and getattr(exc, "_response_route", None) == ("PATCH", deadline_path(run_id), False)
                        and isinstance(body, Mapping) and body.get("code") == exc.code) else ""


def unclear_patch(exc: Any, problem: str) -> bool:
    """Whether a PATCH needs read-back: a lost or unusable answer, or failure without a typed refusal."""
    from ouroboros.transport_custody import is_pre_dispatch_transport_failure

    status = int(getattr(exc, "status_code", 0) or 0)
    return (exc.code == "run_deadline_outcome_unknown" or 200 <= status < 300 or status == 408
            or (status >= 500 and exc.code != "run_deadline_record_unavailable")
            or (400 <= status < 500 and (exc.code == "daemon_unreachable"
                                        or not problem and exc.code not in PATCH_READBACK_CODES))
            or (not status and not is_pre_dispatch_transport_failure(exc)))


def patch_refusal(exc: Any, problem: str) -> str:
    """Only this PATCH's definitive parsed refusal; a failed read-back never speaks for a set."""
    return problem if (400 <= exc.status_code < 500 and exc.status_code not in (401, 407, 408, 429)
                       and problem not in _PRESS_NOT_FINAL) else ""


@dataclass(frozen=True)
class ServerClock:
    """``server = local + offset`` measured on one answer; ``margin`` is half that request's round trip plus
    ``SAFETY_SEC``; ``grace`` the engine's declared ``stopGraceSec``, the bound of its stop (its ``enforcement`` says
    what it could not rule out)."""

    offset: float
    margin: float
    grace: float = 0.0

    def to_server(self, local_ts: float) -> str:
        """The deadline that makes ``local_ts`` the latest moment the engine's stop is due to end the run: early by
        the margin and by the engine's stop grace (``deadline.at + stopGraceSec`` is never later than ``local_ts``)."""
        return _iso(local_ts + self.offset - self.margin - self.grace)

    def to_local(self, server_at: Any) -> Optional[float]:
        at = _epoch(server_at)
        return None if at is None else at - self.offset


def measure(body: Mapping[str, Any], sent: float, answered: float, *, grace: float = 0.0,
            date_header: str = "") -> Optional[ServerClock]:
    """The clock of one answer: its ``serverNow`` against the middle of its own request, else its HTTP ``Date``
    (whole seconds: one more second of margin), ``None`` without either."""
    server_now = _epoch(body.get("serverNow")) if isinstance(body, Mapping) else None
    coarse = 0.0
    if server_now is None and date_header:
        from email.utils import parsedate_to_datetime

        try:
            server_now, coarse = parsedate_to_datetime(date_header).timestamp() + 0.5, 1.0
        except (TypeError, ValueError):
            server_now = None
    if server_now is None:
        return None
    rtt = max(0.0, answered - sent)
    return ServerClock(offset=server_now - (sent + answered) / 2.0, margin=rtt / 2.0 + SAFETY_SEC + coarse,
                       grace=grace)


def _capability(body: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    caps = body.get("capabilities") if isinstance(body, Mapping) else None
    return next((item for item in caps if isinstance(item, Mapping) and item.get("name") == CAPABILITY), None) \
        if isinstance(caps, list) else None


def stop_grace(body: Mapping[str, Any]) -> Optional[int]:
    """The declared ``stopGraceSec`` (1–30 s) of ``run-deadline/1``, ``None`` when absent or out of range: such an
    engine is unsuitable."""
    value = (_capability(body) or {}).get("stopGraceSec")
    return value if isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= 30 else None


def boundary(body: Mapping[str, Any]) -> str:
    """What the engine stops at a deadline: ``cgroup`` the run's control group, ``marker`` only those carrying its run
    mark (work started through another service, such as docker, a running tmux server or systemd-run, goes on). Absent
    or unknown reads as ``marker``, the weaker promise; only ``cgroup`` keeps a remote session's contract
    (``deadline_problem``)."""
    value = (_capability(body) or {}).get("boundary")
    return value if value in BOUNDARIES else "marker"


def declares(body: Mapping[str, Any]) -> bool:
    return _capability(body) is not None and stop_grace(body) is not None


def deadline_problem(gateway: Any) -> Tuple[str, str]:
    """``("", "")`` when the engine can keep a remote session's deadline, else ``(code, sentence)``: an engine from
    before the opt-in (update it), one that answers the opt-in without the capability (in this version only a Linux
    server declares it: updating does not help), one that declares it outside the contract (a stop grace that is
    not 1–30 s: update it or report it), or one whose stop reaches only marked processes (``marker``): its deadline
    would leave other work of the session running, so it takes no remote session."""
    name = str((getattr(gateway, "tunnel", None) or {}).get("connection") or "that computer")
    if getattr(gateway, "deadline_capable", False) and getattr(gateway, "deadline_clock", None) is not None:
        if getattr(gateway, "deadline_boundary", "") != "cgroup":  # unsaid is unproven: never the stronger promise
            return "remote_engine_boundary_weak", (
                f"The engine on {name} stops at a deadline only the processes carrying its run mark: work a session "
                "starts through another service (docker, a running tmux server, systemd-run) would go on after this "
                "computer goes silent. Remote sessions need an engine whose deadline stops the session's control group "
                "(its cgroup boundary). Nothing was sent.")
        return "", ""
    caps = getattr(gateway, "deadline_capabilities", None)
    declared = _capability({"capabilities": caps}) if isinstance(caps, list) else None
    silent = "so a silent computer could leave a session running there without end"
    if declared is not None:
        return "remote_engine_deadline_contract_mismatch", (
            f"The engine on {name} declares {CAPABILITY} but not as the contract says (stopGraceSec "
            f"{declared.get('stopGraceSec')!r}, expected whole seconds from 1 to 30), {silent}. Update it on {name} "
            f"with `{UPDATE_COMMAND}`; if it is already current, report this to Claudexor. Nothing was sent.")
    if isinstance(caps, list):
        return "remote_engine_platform_unsupported", (
            f"The engine on {name} cannot keep a deadline for remote work on that server ({CAPABILITY} is declared "
            f"on Linux servers only in this version), {silent}. Remote sessions need a Linux server. Nothing was sent.")
    return "remote_engine_cannot_keep_deadline", (
        f"The engine on {name} cannot keep a deadline for remote work ({CAPABILITY} is not declared), {silent}. "
        f"Update it on {name} with `{UPDATE_COMMAND}`, then Check it in Settings › Claudexor engines. Nothing was sent.")
