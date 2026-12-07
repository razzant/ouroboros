"""Multi-link SSH channel orchestration, live status projection, and remote introduction.

Owns at most one supervised ``PeerSshHolder`` per opener channel link for each data root:
- Lifecycle reconciliation on boot, confirm, pause/silent/active/disconnect, revoke,
  ``remote_unknown``, post-Panic owner return, and graceful shutdown.
- Owner-initiated remote introduction (``connect_ssh`` and manual ``accept_remote_invite``),
  confirmation (``confirm_with_remote``), revocation (``revoke_with_remote``), and explicit
  ``reconnect_link`` without UI polling loops.
- Read-only channel status projection for ``link_view`` and ``link_card``.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import shlex
import threading
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ouroboros import peer_channel, peer_links, peer_ssh
from ouroboros.peer_links import PeerLinkError
from ouroboros.peer_ssh import (
    REASON_AUTH_REQUIRED,
    REASON_FORWARDING_REFUSED,
    REASON_HOST_KEY_FAILED,
    REASON_INVALID_CONFIG,
    REASON_PLATFORM_UNSUPPORTED,
    REASON_REMOTE_DOOR_UNREACHABLE,
    REASON_SESSION_CLOSED,
    REASON_SESSION_HUNG,
    REASON_SOCKET_PATH_TOO_LONG,
    REASON_SSH_NOT_FOUND,
    STATE_FAILED,
    STATE_STARTING,
    STATE_STOPPED,
    STATE_UP,
    STATE_WAITING_OWNER,
    PeerSshCommandResult,
    PeerSshFailure,
    PeerSshHolder,
    PeerSshSession,
)
from ouroboros.peer_ssh_exec import (
    REASON_COMMAND_TIMEOUT,
    REASON_HOST_UNREACHABLE,
    REASON_PEER_DOOR_UNSHAREABLE,
    REASON_REMOTE_IS_WINDOWS,
    REASON_SSH_CONFIG_FORWARDS,
    REASON_SSH_CONTAINMENT_FAILED,
    REASON_SSH_TOO_OLD,
)

log = logging.getLogger(__name__)
_DOOR_UNSHAREABLE = ("Windows networking on this computer will not let ssh.exe keep the letters door open, so it was "
                     "not started. A network add-on (an older VPN, firewall or antivirus layer) can cause this: update "
                     "or remove it, then try again.")

PAIRING_HOLD_TTL_SEC = float(peer_links.INVITE_TTL_SEC)  # 900s, matches invite lifetime
PAIRING_WAIT_TIMEOUT_SEC = 15.0
REMOTE_CLI_TIMEOUT_SEC = 30.0
REMOTE_SHOW_TIMEOUT_SEC = 15.0
REMOTE_REVOKE_TIMEOUT_SEC = 10.0

# Optional override for hermetic fake-SSH unit tests (None uses shutil.which("ssh")).
_SSH_EXECUTABLE: str | None = None

_MANAGERS_LOCK = threading.Lock()
_MANAGERS: dict[str, "_PeerSshManager"] = {}


def _canonical_root(root: Any) -> str:
    return os.path.realpath(str(pathlib.Path(root)))


def _door_ready_for_holder(root: Any) -> bool:
    # A socket's inode/UID identifies neither its owning process nor a live listener here.
    return peer_channel.is_channel_supported() and bool(peer_channel.door_status(root).get("listening"))


def _remote_cli_cmd(subargs: Sequence[str]) -> str:
    """Build an injection-safe ``/bin/sh -c`` wrapper locating ``ouroboros`` on minimal SSH PATH."""
    if not subargs or any(not isinstance(arg, str) or not arg or "\x00" in arg for arg in subargs):
        raise ValueError("remote CLI arguments must be non-empty strings without NUL bytes")
    quoted = " ".join(shlex.quote(arg) for arg in subargs)
    inner = (
        'PATH="$HOME/.local/bin:$HOME/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"; '
        'if command -v ouroboros >/dev/null 2>&1; then BIN="$(command -v ouroboros)"; '
        'elif [ -x "$HOME/Ouroboros/.venv/bin/ouroboros" ]; then BIN="$HOME/Ouroboros/.venv/bin/ouroboros"; '
        'elif [ -x "$HOME/ouroboros/.venv/bin/ouroboros" ]; then BIN="$HOME/ouroboros/.venv/bin/ouroboros"; '
        'elif [ -x "$HOME/Ouroboros/venv/bin/ouroboros" ]; then BIN="$HOME/Ouroboros/venv/bin/ouroboros"; '
        'else echo "ouroboros_cli_not_found" >&2; exit 127; fi; '
        f'exec "$BIN" {quoted}'
    )
    return f"/bin/sh -c {shlex.quote(inner)}"


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    """Decode the last top-level JSON object (single- or multi-line) even after shell login banners."""
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    best: dict[str, Any] | None = None
    best_end = -1
    idx = raw.find("{")
    while idx != -1:
        try:
            obj, end = decoder.raw_decode(raw, idx)
            if isinstance(obj, dict) and end >= best_end:
                best, best_end = obj, end
                idx = raw.find("{", end)
                continue
        except ValueError:
            pass
        idx = raw.find("{", idx + 1)
    return best


def _ssh_failure_to_link_error(reason: str, subreason: str, detail: str, *, alias: str) -> PeerLinkError:
    """Map a ``PeerSshHolder`` or ``run_ssh_command`` failure into a plain owner sentence + raw ``ssh_detail``."""
    who = alias or "remote host"
    raw = (detail or "").strip()
    shell, known_hosts = ("PowerShell", r"%USERPROFILE%\.ssh\known_hosts") if peer_channel.IS_WINDOWS else (
        "Terminal", "~/.ssh/known_hosts")
    if reason == REASON_PLATFORM_UNSUPPORTED:
        return PeerLinkError("peer_door_unsupported", "This system cannot open cross-machine SSH links.", 501,
                             raw_detail=raw)
    if reason == REASON_SSH_NOT_FOUND:
        return PeerLinkError("ssh_not_found", "Install the Windows OpenSSH Client (ssh.exe), then try again."
                             if peer_channel.IS_WINDOWS else "The ssh command was not found on this computer.",
                             503, raw_detail=raw)
    if reason == REASON_SSH_CONFIG_FORWARDS and subreason == "forwards_unconfirmed":
        return PeerLinkError("ssh_config_forwards", f"Could not confirm which port forwards SSH opened for {who}, so "
                             "the channel was not opened.", 400, raw_detail=raw)
    if reason == REASON_SSH_CONFIG_FORWARDS:
        return PeerLinkError("ssh_config_forwards", f"Your SSH config adds port forwards for {who}; use a host entry "
                             "without LocalForward, RemoteForward or DynamicForward.", 400, raw_detail=raw)
    if reason == REASON_SSH_CONTAINMENT_FAILED:
        return PeerLinkError("ssh_containment_failed", "Windows could not contain ssh.exe, so it was not started.",
                             503, raw_detail=raw)
    if reason == REASON_PEER_DOOR_UNSHAREABLE:
        return PeerLinkError("peer_door_unshareable", _DOOR_UNSHAREABLE, 503, raw_detail=raw)
    if reason == REASON_SSH_TOO_OLD:  # the sentence names the version found, 7.7 and how to update
        return PeerLinkError("ssh_too_old", raw or "Update the Windows OpenSSH Client to 7.7 or later, then try again.",
                             503, raw_detail=raw)
    if reason == REASON_REMOTE_IS_WINDOWS:
        return _remote_is_windows(who, raw)
    if reason == REASON_SOCKET_PATH_TOO_LONG:
        return PeerLinkError("socket_path_too_long", "Data folder path exceeds the 103-byte SSH Unix socket limit.", 400, raw_detail=raw)
    if reason == REASON_INVALID_CONFIG:
        if subreason == "channel_session_exhausted":
            return PeerLinkError(subreason, "Introduce the linked Ouroboros again.", 409, raw_detail=raw)
        return PeerLinkError("invalid_ssh_alias", f"Enter a valid SSH host name for {who}.", 400, raw_detail=raw)
    if reason == REASON_AUTH_REQUIRED:
        return PeerLinkError(
            "auth_required",
            f"SSH to {who} needs your sign-in. Run `ssh {who}` in {shell} to unlock your key, then try again."
            + (" A key with a passphrase needs the ssh-agent service running." if peer_channel.IS_WINDOWS else ""),
            401,
            raw_detail=raw,
        )
    if reason == REASON_HOST_KEY_FAILED:
        if subreason == "changed":
            return PeerLinkError(
                "host_key_failed",
                f"SSH host key for {who} changed — stopped for safety. Check {known_hosts}, then try again.",
                502,
                raw_detail=raw,
            )
        return PeerLinkError(
            "host_key_failed",
            f"{who} is not in {known_hosts} yet. Connect once with `ssh {who}` in {shell}, then try again.",
            502,
            raw_detail=raw,
        )
    if reason == REASON_REMOTE_DOOR_UNREACHABLE:
        return PeerLinkError(
            "remote_door_unreachable",
            f"Ouroboros on {who} is not running or its letters door is closed.",
            502,
            raw_detail=raw,
        )
    if reason == REASON_FORWARDING_REFUSED:
        if subreason == "disabled":
            return PeerLinkError(
                "forwarding_refused",
                f"{who} refused Unix-socket forwarding (AllowStreamLocalForwarding).",
                502,
                raw_detail=raw,
            )
        return PeerLinkError(
            "forwarding_refused",
            f"Could not open the SSH letter forward to {who}.",
            502,
            raw_detail=raw,
        )
    if reason == REASON_COMMAND_TIMEOUT:
        return PeerLinkError("host_unreachable", f"SSH connection to {who} timed out.", 504, raw_detail=raw)
    if reason in (REASON_HOST_UNREACHABLE, REASON_SESSION_HUNG, REASON_SESSION_CLOSED):
        return PeerLinkError("host_unreachable", f"Cannot reach {who} over SSH.", 502, raw_detail=raw)
    return PeerLinkError(reason or "host_unreachable", f"SSH to {who} failed.", 502, raw_detail=raw)


def _remote_is_windows(who: str, raw: str = "") -> PeerLinkError:
    text = (f"{who} runs Windows too; two Windows computers can't be linked in this version." if peer_channel.IS_WINDOWS
            else f"{who} runs Windows, which cannot host the channel. Start Connect from that Windows computer instead.")
    return PeerLinkError(REASON_REMOTE_IS_WINDOWS, text, 422, raw_detail=raw)


def _remote_code_unreadable(alias: str) -> PeerLinkError:
    return PeerLinkError("remote_code_unreadable", f"Ouroboros on {alias} did not return a readable code.", 502)


def _is_peer_code(code: Any) -> bool:
    return isinstance(code, str) and len(code) == 6 and code.isascii() and code.isdecimal()


def _parse_remote_cli_result(
    res: PeerSshCommandResult, *, alias: str, reading_code: bool = False,
) -> dict[str, Any]:
    """Parse remote ``ouroboros link ... --json`` output or raise a typed owner-readable refusal."""
    stderr = (res.stderr or "").strip()[-2000:]
    if getattr(res, "overflow", False):
        raise PeerLinkError("remote_cli_output_too_large", f"Remote command on {alias} returned too much output.",
                            502, raw_detail=stderr)
    if res.timed_out:
        raise _ssh_failure_to_link_error(REASON_COMMAND_TIMEOUT, "", stderr, alias=alias)
    if res.reason:
        failure = peer_ssh.classify_ssh_failure(res.stderr, returncode=255) if res.returncode == 255 else None
        sub = failure.subreason if failure is not None and failure.reason == res.reason else ""
        detail = (failure.detail if failure is not None else "") or stderr
        raise _ssh_failure_to_link_error(res.reason, sub, detail[-2000:], alias=alias)
    from ouroboros.peer_win_ssh import classify_windows_ssh_failure

    if classify_windows_ssh_failure(res.stderr).reason == REASON_REMOTE_IS_WINDOWS:  # cmd/PowerShell refused /bin/sh
        raise _remote_is_windows(alias, stderr)
    if res.returncode == 127 or "ouroboros_cli_not_found" in (res.stderr or ""):
        raise PeerLinkError(
            "remote_cli_not_found",
            f"Ouroboros CLI was not found on {alias}; install it on PATH or use «I have an invitation» manually.",
            502,
        )
    data = _extract_json_dict(res.stdout)
    refusal = str(data.get("refusal_code") or data.get("error") or "") if data else ""
    if refusal == "response_interrupted":
        raise PeerLinkError(
            "response_interrupted",
            f"Connection to Ouroboros on {alias} was interrupted before its reply finished; "
            "check its status before retrying.",
            502,
            raw_detail=str(data.get("detail") or stderr).strip()[:300],
        )
    if refusal == "server_unreachable":
        raise PeerLinkError("remote_server_unreachable", f"Ouroboros on {alias} is not running.", 502)
    if refusal == "peer_door_unsupported":  # only a Windows Ouroboros runs without the POSIX door
        raise _remote_is_windows(alias, str(data.get("detail") or data.get("error") or ""))
    if refusal == "peer_door_not_running":
        raise PeerLinkError("remote_door_not_running", f"The letters door on {alias} is not running.", 502)
    if refusal:
        detail = str(data.get("detail") or data.get("error") or refusal)
        raw_status = data.get("status")
        status = {"peer_door_unsupported": 501, "peer_door_dir_invalid": 503, "link_unknown": 401}.get(refusal)
        if status is None:
            status = raw_status if type(raw_status) is int and 400 <= raw_status < 600 else 502
        raise PeerLinkError(refusal, detail, status)
    if res.returncode != 0:
        raise PeerLinkError("remote_cli_failed", f"Remote command on {alias} failed.", 502, raw_detail=stderr)
    if data is None:
        if reading_code:
            raise _remote_code_unreadable(alias)
        raise PeerLinkError("remote_cli_failed", f"Ouroboros on {alias} returned an unreadable response.", 502)
    return data


def _ssh_intro_text(label: str, own_label: str, note: str) -> tuple[str, str, str]:
    label, own_label = peer_links._label(label, "label"), peer_links._label(own_label, "own_label")
    if "\x00" in own_label:
        raise PeerLinkError("invalid_request", "own_label must not contain NUL bytes", 400)
    return label, own_label, peer_links._text(note, "note", limit=2000, required=False)


@dataclass
class _ManagedHolder:
    link_id: str
    alias: str
    remote_door_dir: str
    holder: PeerSshHolder
    pairing: bool = False
    pairing_expires_at: float = 0.0
    pairing_timer: threading.Timer | None = None
    retiring: bool = False
    last_check_detail: str = ""  # the specific unreadable-check error beside the holder's last_check mark


class _ReconcileAgain(Exception):
    """A lifecycle edit dirtied the holder writer before it admitted a start."""


class _PeerSshManager:
    """Supervises all opener ``PeerSshHolder`` instances for one Ouroboros data root."""

    def __init__(self, root: pathlib.Path, *, ssh_executable: str | None = None) -> None:
        self.root = pathlib.Path(root)
        self._ssh_executable = ssh_executable
        self._lock = threading.Lock()
        self._reconcile_done = threading.Condition(self._lock)
        self._holders: dict[str, _ManagedHolder] = {}
        self._owner_reconnected: set[str] = set()
        self._reconciling: dict[str, bool] = {}
        self._connecting: set[str] = set()
        self._stopped = False

    def _effective_ssh(self) -> str | None:
        return self._ssh_executable if self._ssh_executable is not None else _SSH_EXECUTABLE

    def _next_session_allocator(self, link_id: str):
        last_lock = threading.Lock()
        last_issued = [""]

        def _alloc() -> str:
            with last_lock:
                reg_next = peer_channel.allocate_channel_session(self.root, link_id)
                cur_prev = last_issued[0]
                if cur_prev and int(reg_next, 16) <= int(cur_prev, 16):
                    reg_next = peer_channel.next_channel_session(cur_prev)
                last_issued[0] = reg_next
                return reg_next

        return _alloc

    def _make_on_up(self, holder: PeerSshHolder):
        return lambda session, fresh: self._observe_channel(holder, session, announce=True, fresh=fresh)

    def _set_check_detail(self, link_id: str, detail: str) -> None:
        """The specific error of the latest unreadable health check, kept beside the holder's mark;
        a successful check clears it with the mark. Bounded by the holder entry it names."""
        with self._lock:
            entry = self._holders.get(link_id)
            if entry is not None:
                entry.last_check_detail = detail[:300]

    def _observe_channel(self, holder: PeerSshHolder, session: PeerSshSession, *, announce: bool = False,
                         fresh: bool = False) -> PeerSshFailure | None:
        from ouroboros.install_identity import acting_as

        status = holder.status()
        if not announce and status.subreason == "channel_check_unsupported":
            return None  # this legacy door rejected the original read-only check for this session
        op = "announce" if fresh else "check"
        try:
            with acting_as(self.root):
                announced = peer_channel.announce_channel(self.root, session.link_id, session.session) if fresh else {}
                op = "check"
                ack = peer_channel.check_channel(self.root, session.link_id, session.session)
                # Promotion of a pairing holder owes its first delivery announcement. Owner Reconnect on
                # an established channel does not reannounce the old session; failed proof starts a new one.
                if announce and not fresh and not status.remote_code_check:
                    if ack.get("return_check") not in ("unavailable", "mismatch", "unreadable"):
                        op = "announce"
                        announced = peer_channel.announce_channel(self.root, session.link_id, session.session)
        except PeerLinkError as exc:
            if exc.status == 401 and exc.code == "link_unknown":
                # The exchange owns the remote-unknown write; a generic 401 or 404 does not prove it.
                holder.request_stop()
                return None
            if (not announce or fresh) and op == "check" and exc.status == 503:
                # A temporarily unreadable observation does not tear down or reannounce the channel,
                # but it must not be discarded either: the process and its last observation stay,
                # the status exposes last_check='failed' and the specific error beside it until the next
                # authenticated success clears both.
                holder.set_last_check("failed")
                self._set_check_detail(session.link_id, f"{exc.code or 'check_failed'}: {exc}")
                return None
            code, detail = exc.code or f"{op}_failed", str(exc)
        except Exception as exc:  # noqa: BLE001
            code, detail = f"{op}_error", f"{type(exc).__name__}: {exc}"
        else:
            reverse = ack.get("return_check")
            if reverse in ("unavailable", "mismatch", "unreadable"):
                code = f"channel_reverse_{reverse}"
                detail = {
                    "unavailable": "The forward path answered, but the return socket did not connect.",
                    "mismatch": "The return path failed to confirm this link and session.",
                    "unreadable": "The return path did not finish a readable check.",
                }[reverse]
                if reverse != "unreadable" or (announce and not fresh):
                    return PeerSshFailure(REASON_SESSION_CLOSED, code, detail, occurred_at=peer_ssh.utc_now_iso())
                holder.set_last_check("failed")
                self._set_check_detail(session.link_id, detail)
                return None
            check = ack.get("code_check") or announced.get("code_check")
            reason, detail = {
                "confirmed": ("return_check_verified", ""),
                "pending": ("awaiting_remote_confirm", "Confirm the six-digit code on the other Ouroboros."),
            }.get(check, ("remote_confirm_unreported", "The other Ouroboros did not report its confirmation state."))
            if reverse != "verified":
                reason = "return_check_unreported" if ack else "channel_check_unsupported"
                detail = "The other Ouroboros answered, but did not confirm the return path."
            holder.set_up_note(reason, detail, remote_code_check=check if check in ("pending", "confirmed") else "unreported")
            self._set_check_detail(session.link_id, "")
            holder.set_last_check("")
            return None
        reason = REASON_REMOTE_DOOR_UNREACHABLE if code == "channel_unreachable" else REASON_SESSION_CLOSED
        return PeerSshFailure(reason, code, detail, occurred_at=peer_ssh.utc_now_iso())

    def _cleanup_expired_pairing_holders(self) -> None:
        now = time.monotonic()
        with self._lock:
            expired = [entry for entry in self._holders.values()
                       if entry.pairing and entry.pairing_expires_at and now >= entry.pairing_expires_at]
        for entry in expired:
            self._stop_entry(entry.link_id, timeout_sec=2.0, expired_entry=entry)

    def _arm_pairing_timer(self, entry: _ManagedHolder) -> None:
        if entry.pairing_timer is not None:
            entry.pairing_timer.cancel()
            entry.pairing_timer = None
        if not entry.pairing:
            return
        delay = max(0.05, entry.pairing_expires_at - time.monotonic())
        timer = threading.Timer(delay, self._cleanup_expired_pairing_holders)
        timer.daemon = True
        timer.name = f"peer-ssh-pair-ttl-{entry.link_id[:12]}"
        entry.pairing_timer = timer
        timer.start()

    def _stop_entry(self, link_id: str, *, timeout_sec: float = 3.0, expired_entry: _ManagedHolder | None = None,
                    expected_entry: _ManagedHolder | None = None) -> None:
        with self._lock:
            entry = self._holders.get(link_id)
            if entry is None or entry.retiring:
                return
            if expected_entry is not None and entry is not expected_entry:
                return
            if expired_entry is not None and (entry is not expired_entry or not entry.pairing):
                return
            entry.retiring = True
            self._owner_reconnected.discard(link_id)
            if entry.pairing_timer is not None:
                entry.pairing_timer.cancel()
            entry.holder.request_stop()
        with contextlib.suppress(Exception):
            entry.holder.stop(timeout_sec=timeout_sec)
        if entry.holder.is_stopped():
            self._finish_retirement(entry)
        else:
            # Keep the reservation until this particular supervision thread is done with its sockets.
            threading.Thread(target=self._finish_retirement, args=(entry,), daemon=True,
                             name=f"peer-ssh-retire-{link_id[:12]}").start()

    def _finish_retirement(self, entry: _ManagedHolder) -> None:
        if not entry.holder.is_stopped():
            entry.holder.wait_for_stop()
        with self._lock:
            if self._holders.get(entry.link_id) is not entry:
                return
            self._holders.pop(entry.link_id)
        self.sync_link(entry.link_id)

    def _start_pairing_holder(self, *, link_id: str, ssh_alias: str, remote_door_dir: str,
                              wait_timeout_sec: float = PAIRING_WAIT_TIMEOUT_SEC) -> tuple[_ManagedHolder, str]:
        peer_channel.require_local_door_running(self.root)
        holder = self._new_holder(link_id, ssh_alias, remote_door_dir)
        entry = _ManagedHolder(link_id, ssh_alias, remote_door_dir, holder, pairing=True)
        with self._lock:
            if self._stopped or link_id in self._holders:
                raise PeerLinkError("peer_channel_refused", "an SSH holder already owns this link or is stopping", 409)
            self._holders[link_id] = entry
            started = holder.start()
        if started:
            snap = holder.wait_for_state((STATE_UP, STATE_FAILED, STATE_WAITING_OWNER, STATE_STOPPED), timeout_sec=wait_timeout_sec)
            if snap.state == STATE_UP and snap.session:
                return entry, snap.session
        else:
            snap = holder.status()
        self._stop_entry(link_id, timeout_sec=2.0)
        reason = snap.reason or (REASON_COMMAND_TIMEOUT if snap.state == STATE_STARTING else REASON_HOST_UNREACHABLE)
        raise _ssh_failure_to_link_error(reason, snap.subreason, snap.detail, alias=ssh_alias)

    def _accept_over_ssh(self, invite: str, link_id: str, alias: str, remote_door_dir: str, **choice) -> tuple[dict, _ManagedHolder]:
        entry = None

        def start_channel() -> str:
            nonlocal entry
            entry, session = self._start_pairing_holder(link_id=link_id, ssh_alias=alias, remote_door_dir=remote_door_dir)
            return session

        try:
            link = peer_links.accept_invite(self.root, invite, ssh_alias=alias, _start_channel=start_channel, **choice)
        except Exception:
            if entry is not None:
                self._stop_entry(link_id, timeout_sec=2.0)
            raise
        assert entry is not None
        with self._lock:
            if self._holders.get(link_id) is entry and entry.pairing:
                entry.pairing_expires_at = time.monotonic() + PAIRING_HOLD_TTL_SEC
                self._arm_pairing_timer(entry)
        return link, entry

    def _new_holder(self, link_id: str, alias: str, remote_door_dir: str) -> PeerSshHolder:
        from ouroboros.place_projection import queue_peer_channel_change

        holder_cls = PeerSshHolder
        if peer_channel.IS_WINDOWS:  # one contained ssh.exe with both forwards; no ControlMaster
            from ouroboros.peer_win_endpoint import descriptor_dir
            from ouroboros.peer_win_ssh import WindowsPeerSshHolder as holder_cls

            local_dir = descriptor_dir(self.root)  # each of its attempts checks it: an unfinished check is retried
        else:
            local_dir = peer_channel.ensure_door_dir(self.root, create=True)
        holder = holder_cls(link_id=link_id, alias=alias, remote_door_dir=remote_door_dir, local_dir=local_dir,
                               next_session=self._next_session_allocator(link_id), drive_root=self.root,
                               ssh_executable=self._effective_ssh(),
                               check_link=lambda session: self._observe_channel(holder, session),
                               on_status_change=lambda: queue_peer_channel_change(self.root, link_id),
                               on_check_completed=lambda: queue_peer_channel_change(self.root, link_id))
        return holder

    def _panic_in_progress(self) -> bool:
        from ouroboros.consciousness import panic_blocks_wake

        return panic_blocks_wake(self.root) or peer_ssh._MODULE_PANIC_REQUESTED

    def _owner_retry_admits(self, link_id: str, place: Any) -> bool:
        """Whether the owner's earlier Reconnect still keeps this link past a Panic they returned from or an unreadable
        switch: only on an Active or Silent place, never while a Panic is in progress. A mark left from before a Pause
        admits nothing there."""
        with self._lock:
            marked = link_id in self._owner_reconnected
        return marked and getattr(place, "state", "") in {"active", "silent"} and not self._panic_in_progress()

    def _is_eligible_permanent(self, row: Mapping[str, Any], place: Any, switch: str, *, link_id: str = "") -> bool:
        """Whether this confirmed opener holds its channel now, in any of its place's states: a Pause holds letters
        and new work, not the channel that carries Stop of accepted work and its state-only read-back. A Panic or an
        unreadable switch starts none, unless the owner's Reconnect still admits it (``_owner_retry_admits``)."""
        if switch in {"panic", "unknown"} and not self._owner_retry_admits(link_id, place):
            return False
        if not peer_channel.is_channel_link(row):
            return False
        if row.get("channel_role") != peer_channel.ROLE_OPENER:
            return False
        if row.get("revoked_at") or row.get("remote_unknown_at") or not row.get("code_confirmed_at"):
            return False
        if not str(row.get("ssh_alias") or "").strip() or not str(row.get("remote_door_dir") or "").strip():
            return False
        if place is None or getattr(place, "connector", "") != peer_links.CONNECTOR:
            return False
        return place.state in {"active", "silent", "paused"}

    def _ensure_permanent_holder(self, link_id: str, row: Mapping[str, Any], *, reconnect: bool = False,
                                 past_switch: bool = True) -> PeerSshHolder | None:
        """``past_switch``: the owner's retry leaves the mark ``_owner_retry_admits`` reads; a retry on Pause leaves none."""
        alias = str(row.get("ssh_alias") or "").strip()
        remote_door_dir = str(row.get("remote_door_dir") or "").strip()
        if not alias or not remote_door_dir or not _door_ready_for_holder(self.root):
            return None
        with self._lock:
            if self._reconciling.get(link_id):
                if reconnect:
                    raise _ReconcileAgain()
                return None  # the ordinary writer already has another pass to make
            if self._stopped:
                return None
            if reconnect and past_switch:
                self._owner_reconnected.add(link_id)
            existing = self._holders.get(link_id)
            if existing is not None and existing.retiring:
                return None
            if existing is not None and not existing.holder.is_stopped():
                if existing.holder.stopping or (existing.alias, existing.remote_door_dir) != (alias, remote_door_dir):
                    return None
                if existing.pairing:
                    existing.pairing = False
                    existing.pairing_expires_at = 0.0
                    self._arm_pairing_timer(existing)
                    existing.holder.promote_on_up(self._make_on_up(existing.holder))
                return existing.holder
            holder = self._new_holder(link_id, alias, remote_door_dir)
            holder.set_on_up(self._make_on_up(holder))
            self._holders[link_id] = _ManagedHolder(link_id, alias, remote_door_dir, holder)
            holder.start()
            return holder

    def sync_all(self) -> None:
        """Find opener SSH links; reconcile each under the same per-link rules as an edit."""
        from ouroboros.place_projection import switch_state

        if not _door_ready_for_holder(self.root):
            return
        self._cleanup_expired_pairing_holders()
        try:
            links = peer_links.read_registry(self.root)["links"]
            sw = switch_state(self.root, require_stop_source=True)
        except Exception:
            log.debug("peer_ssh_manager.sync_all could not read stores", exc_info=True)
            return
        with self._lock:
            if sw in {"on", "off"}:
                self._owner_reconnected.clear()
            ids = set(self._holders)
        ids.update(lid for lid, row in links.items() if isinstance(row, dict)
                   and row.get("channel_role") == peer_channel.ROLE_OPENER and row.get("ssh_alias"))
        for lid in ids:
            self.sync_link(lid)

    def sync_link(self, link_id: str) -> None:
        """Only one writer per link; a concurrent commit asks it to read again, without waiting."""
        if _door_ready_for_holder(self.root):
            self._sync_link(link_id)

    def _sync_link(self, link_id: str, *, reconnect_deadline: float | None = None):
        reconnect = reconnect_deadline is not None
        with self._reconcile_done:
            if not reconnect and link_id in self._reconciling:
                self._reconciling[link_id] = True
                return
            if reconnect and not self._reconcile_done.wait_for(
                lambda: self._stopped or link_id not in self._reconciling,
                timeout=max(0.0, reconnect_deadline - time.monotonic()),
            ):
                raise PeerLinkError("peer_channel_refused", "This channel is still settling. Try Reconnect again.", 409)
            if self._stopped:
                if reconnect:
                    raise PeerLinkError("peer_door_not_running", "The letters door is shutting down.", 503)
                return
            self._reconciling[link_id] = False
        first = not reconnect
        try:
            if reconnect_deadline is not None:
                while True:
                    try:
                        return self._reconcile_link(link_id, reconnect=True)
                    except _ReconcileAgain:
                        if time.monotonic() >= reconnect_deadline:
                            raise PeerLinkError("peer_channel_refused", "This channel is still settling. Try Reconnect again.", 409) from None
                        with self._lock:
                            self._reconciling[link_id] = False
                        # A subsequent refusal still owes retirement/reconciliation of the old holder.
                        first = True
        finally:
            self._finish_sync(link_id, first=first)

    def _finish_sync(self, link_id: str, *, first: bool) -> None:
        # Release the owner retry's reservation before waiting for any network state. A place edit
        # may have arrived while it was reading; reread it even if the retry returned a refusal.
        while True:
            with self._reconcile_done:
                if self._stopped or not (first or self._reconciling[link_id]):
                    self._reconciling.pop(link_id)
                    self._reconcile_done.notify_all()
                    return
                self._reconciling[link_id] = False
            first = False
            try:
                self._reconcile_link(link_id)
            except Exception:
                log.debug("peer_ssh_manager.sync_link failed for %s", link_id, exc_info=True)

    def _reconcile_link(self, link_id: str, *, reconnect: bool = False):
        from ouroboros.place_projection import switch_state
        from ouroboros.places import place_records

        if reconnect:
            peer_channel.require_local_door_running(self.root)
        with self._lock:
            entry = self._holders.get(link_id)
        registry = peer_links.read_registry(self.root)
        row = registry["links"].get(link_id)
        if reconnect:
            self._validate_reconnect(row)
        if not isinstance(row, dict) or row.get("revoked_at") or row.get("remote_unknown_at"):
            if entry and not (row is None and entry.pairing and peer_links._live(registry.get("accepting", {}).get(link_id))):
                self._stop_entry(link_id, timeout_sec=2.0, expected_entry=entry)
            return
        if not row.get("code_confirmed_at"):
            # Paused is the code-check place's intended state; removal is a committed Disconnect.
            if entry and row.get("place_id") not in place_records(self.root, persist_import=False).places:
                self._stop_entry(link_id, timeout_sec=2.0, expected_entry=entry)
            return
        records = place_records(self.root)
        place = records.places.get(str(row.get("place_id") or ""))
        sw = switch_state(self.root, require_stop_source=True)
        if reconnect:
            # The owner's retry of a confirmed opener's channel (after SSH asked for a sign-in, say). On Active or Silent
            # it may pass a Panic the owner has returned from or an unreadable switch (`_owner_reconnected`). On Paused
            # it retries only the channel that carries Stop of accepted work and its state-only read-back:
            # the Pause stays, letters and new work stay held, and a Panic the switch names or a switch it cannot read
            # refuses it, as either keeps an ordinary start from opening a paused link's channel.
            if place is None or not self._is_eligible_permanent(row, place, "off"):
                raise PeerLinkError("place_gone", "the place for this link was disconnected here", 409)
            if place.state == "paused" and sw == "panic":
                raise PeerLinkError("panic_active", "Panic still holds here; the link stays paused and its channel is not reopened until you return from it", 409)
            if place.state == "paused" and sw not in {"on", "off"}:
                raise PeerLinkError("switch_unreadable", "could not read whether Panic holds here; try Reconnect again", 503)
            holder = self._ensure_permanent_holder(link_id, row, reconnect=True, past_switch=place.state != "paused")
            return row, holder, bool(entry and entry.holder is holder)
        if self._is_eligible_permanent(row, place, sw, link_id=link_id):
            self._ensure_permanent_holder(link_id, row)
        elif entry:
            self._stop_entry(link_id, timeout_sec=2.0, expected_entry=entry)

    def channel_status_for_link(
        self, link_id: str, row: Mapping[str, Any] | None = None, *, records=None, switch: str | None = None,
    ) -> dict[str, Any] | None:
        from ouroboros.place_projection import peer_channel_view

        with self._lock:
            entry = self._holders.get(link_id)
            last_check_detail = entry.last_check_detail if entry else ""
        return peer_channel_view(self.root, link_id, row, records=records, switch=switch,
                                 owner_retry=lambda place: self._owner_retry_admits(link_id, place),
                                 holder=entry.holder if entry else None,
                                 pairing_expires_at=entry.pairing_expires_at if entry and entry.pairing else 0.0,
                                 last_check_detail=last_check_detail)

    def connect_ssh(
        self,
        *,
        ssh_alias: str,
        may_start: bool,
        remote_may_start: bool = True,
        label: str = "",
        own_label: str = "",
        note: str = "",
        attempt_id: str = "",
    ) -> dict[str, Any]:
        """Automated Mac-side SSH introduction: invite on server, open channel, accept, verify codes."""
        if self._stopped:
            # A manager that stopped serving holds nothing it can supervise: refuse before the door read.
            raise PeerLinkError("peer_door_not_running", "The letters door is shutting down.", 503)
        peer_channel.require_local_door_running(self.root)
        label, own_label, note = _ssh_intro_text(label, own_label, note)
        if type(may_start) is not bool:
            raise PeerLinkError("invalid_request", "may_start must be a boolean", 400)
        if type(remote_may_start) is not bool:
            raise PeerLinkError("invalid_request", "remote_may_start must be a boolean", 400)
        try:
            alias = peer_ssh.validate_ssh_alias(str(ssh_alias or "").strip())
        except ValueError as exc:
            raise PeerLinkError("invalid_ssh_alias", str(exc), 400) from exc

        with self._lock:
            busy = alias in self._connecting
            self._connecting.add(alias)
        try:
            if pending := peer_channel.pending_automatic_opener(self.root, alias):
                raise PeerLinkError("link_already_pending", "This host already has a code check here.", 409, link_id=pending)
            if busy:
                raise PeerLinkError("link_connecting", "An SSH introduction to this host is still in progress.", 409)
            if attempt_id != "":
                if not isinstance(attempt_id, str) or not peer_links.is_ssh_connect_attempt(attempt_id):
                    raise PeerLinkError("invalid_request", "The Connect attempt ID is malformed.", 400)
                peer_links.reserve_ssh_connect_attempt(self.root, attempt_id, alias)
            return self._connect_ssh(alias, label=label, own_label=own_label, note=note, may_start=may_start,
                                     remote_may_start=remote_may_start, attempt_id=attempt_id)
        finally:
            if not busy:
                with self._lock:
                    self._connecting.discard(alias)

    def _connect_ssh(self, alias: str, *, label: str, own_label: str, note: str,
                     may_start: bool, remote_may_start: bool, attempt_id: str = "") -> dict[str, Any]:
        invite_args = ["link", "invite", "--remote", "--may-start" if remote_may_start else "--no-may-start", "--json"]
        if own_label:
            invite_args.append(f"--label={own_label}")
        res = peer_ssh.run_ssh_command(
            alias,
            _remote_cli_cmd(invite_args),
            drive_root=self.root,
            timeout_sec=REMOTE_CLI_TIMEOUT_SEC,
            ssh_executable=self._effective_ssh(),
        )
        invite_data = _parse_remote_cli_result(res, alias=alias)
        invite_text = str(invite_data.get("invite") or "").strip()
        payload = peer_links.parse_invite(invite_text)
        if "door_dir" not in payload:
            raise PeerLinkError("invite_invalid", f"{alias} did not return a cross-machine v2 invitation", 502)
        if payload["may_start"] is not remote_may_start:
            raise PeerLinkError("invite_invalid", "The invitation has different permissions from this attempt.", 502)
        try:
            remote_door_dir = peer_ssh.validate_remote_door_dir(payload["door_dir"])
        except ValueError as exc:
            raise PeerLinkError("invite_invalid", f"invalid remote door_dir: {exc}", 502) from exc
        link_id = payload["link_id"]

        link, _ = self._accept_over_ssh(invite_text, link_id, alias, remote_door_dir,
                                       label=label, own_label=own_label, note=note, may_start=may_start, _ssh_auto=True,
                                       _connect_attempt=attempt_id)

        from ouroboros.gateway.peer_contracts import refusal_body

        remote_withdrawal, remote_refusal = "", None
        try:
            remote_code, code_check = self._read_remote_code(link_id, alias)
        except PeerLinkError as exc:
            # Pairing is already recorded; the owner can retry the read without introducing again.
            remote_code, code_check = "", "unreported"
            remote_refusal = refusal_body(exc.code, str(exc), raw_detail=exc.raw_detail)
            if exc.code in ("remote_link_revoked", "remote_link_missing"):
                remote_withdrawal = "revoked" if exc.code == "remote_link_revoked" else "missing"
            log.debug("Remote code read failed for link %s on %s: %s", link_id, alias, exc.code)
        except OSError as exc:
            remote_code, code_check = "", "unreported"
            log.debug("Remote code read failed for link %s on %s: %s", link_id, alias,
                      type(exc).__name__)

        if remote_withdrawal:
            # The withdrawal marks the link remote-unknown and stops the pairing holder on disk;
            # re-read so the response's link field carries the post-withdrawal state, not the
            # pre-read snapshot from _accept_over_ssh.
            link = peer_links.link_view(self.root, link_id)
        result = {"link": link, "remote_code": remote_code, "ssh_alias": alias,
                  "code_check": code_check, "remote_withdrawal": remote_withdrawal}
        if remote_refusal is not None:
            result["remote_read_refusal"] = remote_refusal
        return result

    def accept_remote_invite(
        self,
        *,
        invite: str,
        ssh_alias: str,
        may_start: bool,
        label: str = "",
        own_label: str = "",
        note: str = "",
    ) -> dict[str, Any]:
        """Manual v2 acceptance with ``ssh_alias``: start pairing holder, then accept over its channel."""
        peer_channel.require_local_door_running(self.root)
        label, own_label, note = _ssh_intro_text(label, own_label, note)
        payload = peer_links.parse_invite(invite)
        if "door_dir" not in payload:
            raise PeerLinkError("unexpected_fields", "ssh_alias applies only to cross-machine (v2) invitations", 400)
        try:
            alias = peer_ssh.validate_ssh_alias(str(ssh_alias or "").strip())
            remote_door_dir = peer_ssh.validate_remote_door_dir(payload["door_dir"])
        except ValueError as exc:
            raise PeerLinkError("invalid_ssh_alias", str(exc), 400) from exc

        link, _ = self._accept_over_ssh(invite, payload["link_id"], alias, remote_door_dir,
                                        label=label, own_label=own_label, note=note, may_start=may_start)
        return link

    def _run_remote_for_link(self, link_id: str, alias: str, subargs: Sequence[str], *, timeout_sec: float) -> PeerSshCommandResult:
        cmd = _remote_cli_cmd(subargs)
        with self._lock:
            entry = self._holders.get(link_id)
        if entry is not None and entry.holder.status().state == STATE_UP:
            res = entry.holder.run_command(cmd, timeout_sec=timeout_sec)
            if res.reason != peer_ssh.REASON_SESSION_NOT_UP:
                return res
        return peer_ssh.run_ssh_command(
            alias,
            cmd,
            drive_root=self.root,
            timeout_sec=timeout_sec,
            ssh_executable=self._effective_ssh(),
        )

    def _remote_withdrawn(self, link_id: str, code: str, detail: str) -> PeerLinkError:
        """A withdrawn or absent remote stops matching the pending automatic opener here, so a new
        connect-ssh is admitted instead of 409 link_already_pending; the dead pairing holder stops."""
        row = peer_links.read_registry(self.root)["links"].get(link_id) or {}
        if (row.get("ssh_intro_unconfirmed") or row.get("ssh_confirm_sent")) and code == "remote_link_missing":
            return PeerLinkError("introduce_unconfirmed", "The other computer has not confirmed this introduction.", 503)
        with contextlib.suppress(Exception):
            peer_links.mark_remote_unknown(self.root, link_id)
        return PeerLinkError(code, detail, 409)

    def _show_peer_link(self, link_id: str, alias: str) -> PeerSshCommandResult:
        return self._run_remote_for_link(link_id, alias, ["link", "show", link_id, "--json"],
                                        timeout_sec=REMOTE_SHOW_TIMEOUT_SEC)

    def _read_remote_code(self, link_id: str, alias: str) -> tuple[str, str]:
        code, check, _ = self._read_pairing_observation(link_id, alias)
        return code, check

    def _read_pairing_observation(
        self, link_id: str, alias: str, *, observed: PeerSshCommandResult | None = None,
    ) -> tuple[str, str, str]:
        _, recorded_alias, row = _ssh_auto_link(self.root, link_id, pending=True)
        if alias != recorded_alias:
            raise PeerLinkError("pairing_terms_unconfirmed", "The introduction changed during the code check.", 503)
        result = observed if observed is not None else self._show_peer_link(link_id, alias)
        missing = f"Ouroboros on {alias} has no link with this id."
        try:
            data = _parse_remote_cli_result(result, alias=alias, reading_code=True)
        except PeerLinkError as exc:
            if exc.code == "link_unknown":
                raise self._remote_withdrawn(link_id, "remote_link_missing", missing) from exc
            raise
        remote = data.get("link", data)
        if remote is None:
            raise self._remote_withdrawn(link_id, "remote_link_missing", missing)
        if not isinstance(remote, dict):
            raise _remote_code_unreadable(alias)
        if remote.get("link_id") != link_id:
            raise PeerLinkError("pairing_terms_unconfirmed", "Could not verify this link and both permissions.", 503)
        if remote.get("revoked_at"):
            raise self._remote_withdrawn(
                link_id, "remote_link_revoked", f"This introduction was withdrawn on {alias}.")
        self._check_retained_pair(link_id, row, remote)
        code = remote.get("code")
        if not _is_peer_code(code):
            raise _remote_code_unreadable(alias)
        check = remote.get("code_check")
        return code, check if check in ("pending", "confirmed") else "unreported", peer_links._ssh_pending_step(row)

    def _check_retained_pair(self, link_id: str, local: Mapping[str, Any], remote: Mapping[str, Any]) -> None:
        from ouroboros.places import place_records

        self._confirm_place_gone(link_id, local)
        local_peer = place_records(self.root, persist_import=False).peer(local["place_id"])
        remote_peer = remote.get("peer")
        if (not all(isinstance(local.get(key), str) and local[key] for key in ("peer_install_id", "own_install_id"))
                or remote.get("own_install_id") != local.get("peer_install_id")
                or remote.get("peer_install_id") != local.get("own_install_id")
                or remote.get("channel_role") != peer_channel.ROLE_RECEIVER
                or not isinstance(remote.get("place_id"), str) or not remote["place_id"]
                or remote.get("state") not in ("paused", "active", "silent")
                or not local_peer or local_peer.get("mine") is not True
                or not isinstance(remote_peer, dict) or remote_peer.get("mine") is not True
                or type(local.get("remote_may_start")) is not bool
                or type(local_peer.get("may_start")) is not bool
                or remote_peer.get("may_start") is not local.get("remote_may_start")
                or remote.get("remote_may_start") is not local_peer.get("may_start")):
            raise PeerLinkError("pairing_terms_unconfirmed", "Could not verify this link and both permissions.", 503)

    def remote_code(self, link_id: str) -> dict[str, Any]:
        valid_id, alias, _ = _ssh_auto_link(self.root, link_id, pending=True)
        # A second tab can reserve or settle local confirmation while SSH reads the peer. Verify the result
        # against the local row read after SSH and report that same row's pending step, not the browser's earlier GET.
        observed = self._show_peer_link(valid_id, alias)
        code, check, step = self._read_pairing_observation(valid_id, alias, observed=observed)
        return {"link_id": valid_id, "remote_code": code, "ssh_alias": alias, "code_check": check,
                "ssh_pending_step": step}

    def _confirm_place_gone(self, link_id: str, row: Mapping[str, Any]) -> int:
        """A disconnected place ends the introduction cleanly instead of a 400 from edit_place.

        The place is read once here and must still be the one this link's record names; a paused
        code-check place and its live acceptance reservation are untouched. The pairing holder
        retires with the refusal, so no channel keeps forwarding beside a gone place.
        """
        from ouroboros.places import PlaceError, get_place

        place_id = str(row.get("place_id") or "")
        try:
            place = get_place(self.root, place_id, persist_import=False)
            if (place.connector != peer_links.CONNECTOR or place.conversation_id != link_id
                    or place.account_id != row.get("peer_install_id")):
                raise PeerLinkError("place_gone", "The place no longer belongs to this introduction.", 409)
            return place.revision
        except PlaceError as exc:
            if exc.code != "place_not_found":
                raise
            with contextlib.suppress(Exception):
                self._stop_entry(link_id, timeout_sec=2.0)
            raise PeerLinkError(
                "place_gone",
                "the place of this introduction was disconnected; introduce this Ouroboros again",
                409,
            ) from exc

    def confirm_with_remote(self, link_id: str, *, confirm_remote: bool = False) -> dict[str, Any]:
        """Recheck automatic pairings even when only this side is to be confirmed."""
        if not confirm_remote:
            valid_id = peer_links._valid_link_id(link_id)
            local = peer_links.read_registry(self.root)["links"].get(valid_id)
            if local is None:
                raise PeerLinkError("link_unknown", "no such link", 401)
            if not _pending_automatic_pair(local):
                return peer_links.confirm(self.root, valid_id)  # manual or already settled
        valid_id, alias, row = _ssh_auto_link(self.root, link_id, pending=True)
        revision = self._confirm_place_gone(valid_id, row)
        code, check = self._read_remote_code(valid_id, alias)
        if code != row.get("code"):
            raise PeerLinkError(
                "remote_code_mismatch", f"The verification codes here and on {alias} do not match.", 409,
            )
        if check == "unreported":
            raise PeerLinkError("pairing_terms_unconfirmed", "The other computer did not report its code check.", 503)
        if check != "confirmed" and (row.get("ssh_confirm_sent")
                                     or (not confirm_remote and row.get("ssh_intro_unconfirmed"))):
            raise PeerLinkError("remote_confirm_unconfirmed", "First check this introduction on the other computer.", 503)
        if confirm_remote and check == "pending":
            self._submit_remote_confirmation(valid_id, alias, row, revision)
        return self._confirm_local(valid_id, ssh_expected=(row, revision))

    def _submit_remote_confirmation(self, link_id: str, alias: str, row: Mapping[str, Any], revision: int) -> None:
        """A lost acknowledgement permits observing this confirmation, never sending it again."""
        if self._confirm_place_gone(link_id, row) != revision:
            raise PeerLinkError("pairing_terms_unconfirmed", "The introduction changed during confirmation.", 503)
        peer_links.reserve_remote_confirmation(self.root, link_id, row)
        try:
            result = self._run_remote_for_link(link_id, alias, ["link", "confirm", link_id, "--json"],
                                               timeout_sec=REMOTE_CLI_TIMEOUT_SEC)
            remote = _parse_remote_cli_result(result, alias=alias)
        except PeerLinkError as exc:
            # This endpoint issues link_unknown/place_gone before marking consent, or after a revoke won.
            # Other failures (including a store error after marking consent) do not clear submission custody.
            if exc.code in {"link_unknown", "place_gone", "remote_cli_not_found", "ssh_not_found"}:
                peer_links.clear_remote_confirmation(self.root, link_id)
                raise
            raise PeerLinkError("remote_confirm_unconfirmed", "Confirmation there was not acknowledged.", 503) from exc
        remote = remote.get("link", remote)
        if (not isinstance(remote, dict) or remote.get("link_id") != link_id
                or remote.get("code_check") != "confirmed" or remote.get("revoked_at")
                or not _is_peer_code(remote.get("code")) or remote["code"] != row.get("code")):
            raise PeerLinkError("remote_confirm_unconfirmed", "Confirmation there was not acknowledged.", 503)
        self._check_retained_pair(link_id, row, remote)

    def _confirm_local(self, valid_id: str, *, ssh_expected: tuple[Mapping[str, Any], int] | None = None) -> dict[str, Any]:
        from ouroboros.places import PlaceError

        try:
            if ssh_expected is not None:
                return peer_links.confirm(self.root, valid_id, ssh_expected=ssh_expected)
            return peer_links.confirm(self.root, valid_id)
        except PlaceError as exc:
            if exc.code == "place_revision_conflict":
                raise PeerLinkError("pairing_terms_unconfirmed", "The place changed during confirmation.", 503) from exc
            # The place can disappear between the read above and the mark; the same clean end applies.
            if exc.code != "place_not_found":
                raise
            with contextlib.suppress(Exception):
                self._stop_entry(valid_id, timeout_sec=2.0)
            raise PeerLinkError(
                "place_gone",
                "the place of this introduction was disconnected; introduce this Ouroboros again",
                409,
            ) from exc

    def _revoke_remote(self, link_id: str, alias: str) -> None:
        # Local revoke has already requested holder retirement; do not reuse its channel.
        result = peer_ssh.run_ssh_command(
            alias, _remote_cli_cmd(["link", "revoke", link_id, "--json"]), drive_root=self.root,
            timeout_sec=REMOTE_REVOKE_TIMEOUT_SEC, ssh_executable=self._effective_ssh(),
        )
        data = _parse_remote_cli_result(result, alias=alias)
        remote = data.get("link", data)
        if not isinstance(remote, dict) or remote.get("link_id") != link_id or not remote.get("revoked_at"):
            raise PeerLinkError("remote_cli_failed", f"Ouroboros on {alias} did not confirm the removal.", 502)

    def _validate_reconnect(self, row: Mapping[str, Any] | None) -> None:
        if row is None or row.get("revoked_at"):
            raise PeerLinkError("link_unknown", "no such link, or it was revoked", 401)
        if row.get("remote_unknown_at"):
            raise PeerLinkError("link_remote_unknown", "the other Ouroboros no longer knows this link; introduce it again", 409)
        if (not peer_channel.is_channel_link(row) or row.get("channel_role") != peer_channel.ROLE_OPENER
                or not str(row.get("ssh_alias") or "").strip() or not str(row.get("remote_door_dir") or "").strip()):
            raise PeerLinkError("peer_channel_refused", "reconnect applies only to cross-machine SSH channel links", 400)
        if not row.get("code_confirmed_at"):
            raise PeerLinkError("link_unconfirmed", "confirm the six-digit code before reconnecting", 409)
        if self._panic_in_progress():
            raise PeerLinkError("panic_active", "Panic stop is still in progress", 409)

    def reconnect_link(self, link_id: str, *, wait_sec: float = 5.0) -> dict[str, Any]:
        """Run the owner retry through the link writer, then observe that particular holder outside it."""
        valid_id = peer_links._valid_link_id(link_id)
        deadline = time.monotonic() + max(0.05, float(wait_sec))
        row, holder, existing = self._sync_link(valid_id, reconnect_deadline=deadline)
        wait = max(0.0, deadline - time.monotonic())
        if holder is None:
            raise PeerLinkError("peer_channel_refused", "This channel is still settling. Try Reconnect again.", 409)
        if existing:
            _, completed = holder.kick_and_wait(timeout_sec=wait)
        else:
            settled = (STATE_UP, STATE_FAILED, STATE_WAITING_OWNER, STATE_STOPPED)
            completed = holder.wait_for_state(settled, timeout_sec=wait).state in settled
        return {"ok": True, "check": "completed" if completed else "pending",
                "link": peer_links.link_card(self.root, str(row.get("place_id") or ""))}

    def stop_all(self, *, timeout_sec: float = 3.0, shutdown: bool = False) -> None:
        """Stop every holder; clear the registry only after all supervision threads finish.

        A holder's ``stop()`` returns while its in-flight helpers (forwards, mux commands)
        are still winding down when the deadline is short: the entries must stay reserved
        until each holder's supervision thread signals completion (``wait_for_stop``),
        so a later ``_reconcile_link``/``get_manager`` never races a retiring thread for
        its sockets. ``_stopped`` is set up front so new starts refuse immediately.
        """
        with self._reconcile_done:
            entries = list(self._holders.values())
            self._owner_reconnected.clear()
            self._stopped = self._stopped or shutdown
            self._reconcile_done.notify_all()
        deadline = time.monotonic() + max(0.1, float(timeout_sec))
        for entry in entries:
            if entry.pairing_timer is not None:
                entry.pairing_timer.cancel()
            with contextlib.suppress(Exception):
                entry.holder.stop(timeout_sec=max(0.1, deadline - time.monotonic()))
        # D8: wait out each supervision thread within the caller's deadline
        # (``wait_for_stop`` is bounded here, never an unbounded join), then retire
        # only the entries that actually signalled completion. A holder whose thread
        # outlived the deadline keeps its reservation — logging it is the honest trace.
        for entry in entries:
            with contextlib.suppress(Exception):
                entry.holder.wait_for_stop(timeout_sec=max(0.0, deadline - time.monotonic()))
        with self._reconcile_done:
            for entry in entries:
                if self._holders.get(entry.link_id) is not entry:
                    continue
                if entry.holder.is_stopped():
                    self._holders.pop(entry.link_id, None)
                else:
                    log.warning("peer SSH holder %s outlived stop_all; keeping its reservation", entry.link_id)
            self._reconcile_done.notify_all()


def normalize_ssh_alias(ssh_alias: Any) -> str:
    """Validate an optional ``ssh_alias`` for ``peer_links.accept_invite``."""
    cleaned = str(ssh_alias or "").strip()
    if not cleaned:
        return ""
    try:
        return peer_ssh.validate_ssh_alias(cleaned)
    except ValueError as exc:
        raise PeerLinkError("invalid_ssh_alias", str(exc), 400) from exc


def notify_link_changed(root: Any, link_id: str) -> None:
    """Best-effort manager sync after a ``peer_links`` mutation, logging unexpected failures at DEBUG."""
    try:
        sync_link(root, link_id)
    except Exception:
        log.debug("peer_ssh_manager.notify_link_changed failed for %s", link_id, exc_info=True)


def channel_meta_for_link(
    root: Any, link_id: str, row: Mapping[str, Any], *, records=None, switch: str | None = None,
) -> dict[str, Any]:
    """Build channel metadata and live runtime status for ``peer_links.link_view`` and ``link_card``."""
    if row.get("transport") != "channel":
        return {}
    channel: dict[str, Any] | None = None
    try:
        channel = channel_status_for_link(root, link_id, row=row, records=records, switch=switch)
    except Exception:
        log.debug("peer_ssh_manager.channel_meta_for_link failed for %s", link_id, exc_info=True)
    return {"transport": "channel", "channel_role": row.get("channel_role") or "",
            "channel_session": row.get("channel_session") or "", "ssh_alias": row.get("ssh_alias") or "",
            "ssh_auto": bool(row.get("ssh_auto")), **({"channel": channel} if channel is not None else {})}


def get_manager(root: Any, *, create: bool = True) -> _PeerSshManager | None:
    if not _door_ready_for_holder(root):
        return None
    key = _canonical_root(root)
    with _MANAGERS_LOCK:
        mgr = _MANAGERS.get(key)
        if mgr is None and create:
            mgr = _PeerSshManager(pathlib.Path(root))
            _MANAGERS[key] = mgr
        return mgr


def resume_peers_after_consciousness_return(root: Any) -> None:
    from ouroboros.peer_replies import resume_returned

    resume_returned(root)
    try:
        sync_all(root)
    except Exception:
        log.warning("consciousness: peer SSH holders were not resumed after Panic", exc_info=True)


def _wake_server_for_reconcile(root: Any, link_id: str = "") -> None:
    from ouroboros.peer_channel_queue import _emit_worker_link_wake

    _emit_worker_link_wake(root, link_id, reconcile_ssh=True)


def sync_all(root: Any) -> None:
    if (mgr := get_manager(root)) is not None:
        mgr.sync_all()
    else:
        _wake_server_for_reconcile(root)


def sync_link(root: Any, link_id: str) -> None:
    if (mgr := get_manager(root)) is not None:
        mgr.sync_link(link_id)
    else:
        _wake_server_for_reconcile(root, link_id)


def sync_place(root: Any, place_id: str, *, link_id: str = "") -> None:
    target = str(link_id or "").strip()
    if not target:
        with contextlib.suppress(PeerLinkError):
            if found := peer_links.link_of_place(root, place_id):
                target = found[0]
    if target:
        sync_link(root, target)


def channel_status_for_link(
    root: Any, link_id: str, row: Mapping[str, Any] | None = None, *, records=None, switch: str | None = None,
) -> dict[str, Any] | None:
    from ouroboros.place_projection import peer_channel_view

    if (mgr := get_manager(root, create=False)) is not None:
        return mgr.channel_status_for_link(link_id, row=row, records=records, switch=switch)
    return peer_channel_view(root, link_id, row, records=records, switch=switch)


def _manager_for_pairing(root: Any) -> _PeerSshManager:
    mgr = get_manager(root, create=True)
    if mgr is not None:
        return mgr
    peer_channel.require_local_door_running(root)  # use the existing typed unsupported / not-running refusals
    raise PeerLinkError("peer_door_not_running", "The letters door is not available for SSH pairing now.", 503)


def connect_ssh(root: Any, **kwargs: Any) -> dict[str, Any]:
    return _manager_for_pairing(root).connect_ssh(**kwargs)


def accept_remote_invite(root: Any, **kwargs: Any) -> dict[str, Any]:
    return _manager_for_pairing(root).accept_remote_invite(**kwargs)


def remote_code(root: Any, link_id: str) -> dict[str, Any]:
    return _manager_for_pairing(root).remote_code(link_id)


def confirm_with_remote(root: Any, link_id: str, *, confirm_remote: bool = False) -> dict[str, Any]:
    if not confirm_remote:
        manager = get_manager(root, create=False)
        if manager is not None:
            return manager.confirm_with_remote(link_id, confirm_remote=False)
        # Door down or early boot: still guard the place before the plain confirm so a
        # disconnected introduction ends with 409 place_gone, not 400 place_not_found.
        valid_id = peer_links._valid_link_id(link_id)
        row = peer_links.read_registry(root)["links"].get(valid_id)
        if row is None:
            raise PeerLinkError("link_unknown", "no such link", 401)
        from ouroboros.places import PlaceError, get_place

        try:
            get_place(root, str(row.get("place_id") or ""), persist_import=False)
        except PlaceError as exc:
            if exc.code == "place_not_found":
                raise PeerLinkError(
                    "place_gone",
                    "the place of this introduction was disconnected; introduce this Ouroboros again",
                    409,
                ) from exc
            raise
        if _pending_automatic_pair(row):
            return _manager_for_pairing(root).confirm_with_remote(link_id, confirm_remote=False)
        return peer_links.confirm(root, link_id)
    return _manager_for_pairing(root).confirm_with_remote(link_id, confirm_remote=True)


def _pending_automatic_pair(row: Mapping[str, Any]) -> bool:
    return row.get("ssh_auto") is True and not (row.get("revoked_at") or row.get("code_confirmed_at"))


def _ssh_auto_link(root: Any, link_id: str, *, pending: bool = False) -> tuple[str, str, dict]:
    """Resolve an automatic opener and its recorded SSH name without consulting the door or holder."""
    valid_id = peer_links._valid_link_id(link_id)
    row = peer_links.read_registry(root)["links"].get(valid_id)
    if row is None:
        raise PeerLinkError("link_unknown", "no such link", 401)
    alias = str(row.get("ssh_alias") or "").strip()
    if (row.get("ssh_auto") is not True or not alias or not peer_channel.is_channel_link(row)
            or row.get("channel_role") != peer_channel.ROLE_OPENER):
        raise PeerLinkError("not_ssh_auto", "This link was not introduced automatically over SSH.", 409)
    if pending and (row.get("revoked_at") or row.get("code_confirmed_at")):
        raise PeerLinkError("link_not_pending", "This link is no longer awaiting code confirmation.", 409)
    return valid_id, alias, row


def revoke_with_remote(root: Any, link_id: str, *, revoke_remote: bool = False, expect_pending: bool = False) -> dict[str, Any]:
    """Revoke with optional best-effort remote cleanup. For a sheet's two-sided removal, check that the
    introduction is pending with no SSH step in the same update that marks the local revoke, before any remote effect."""
    if not revoke_remote:
        return peer_links.revoke(root, link_id, expect_pending=expect_pending)
    valid_id, alias, _ = _ssh_auto_link(root, link_id)
    view = peer_links.revoke(root, valid_id, expect_pending=expect_pending, expect_no_ssh_step=expect_pending)
    try:
        _manager_for_pairing(root)._revoke_remote(valid_id, alias)
    except (PeerLinkError, OSError) as exc:
        code = exc.code if isinstance(exc, PeerLinkError) else "remote_cli_failed"
        log.debug("Best-effort remote revoke failed for link %s on %s: %s", valid_id, alias, code)
        return {**view, "remote_revoked": False, "remote_refusal_code": code}
    return {**view, "remote_revoked": True}


def reconnect_link(root: Any, link_id: str, *, wait_sec: float = 5.0) -> dict[str, Any]:
    peer_channel.require_local_door_running(root)
    mgr = get_manager(root)
    if mgr is None:  # the serving registration may disappear after the first check
        raise PeerLinkError("peer_door_not_running", "the letters door is not running on this installation", 503)
    return mgr.reconnect_link(link_id, wait_sec=wait_sec)


def stop_all_for_shutdown(timeout_sec: float = 3.0) -> list[int]:
    """Stop every managed SSH holder across all roots and return any master PIDs left alive."""
    with _MANAGERS_LOCK:
        managers = list(_MANAGERS.values())
        _MANAGERS.clear()
    deadline = time.monotonic() + max(0.1, float(timeout_sec))
    for mgr in managers:
        mgr.stop_all(timeout_sec=max(0.1, deadline - time.monotonic()), shutdown=True)
    peer_ssh.stop_all_peer_ssh(timeout_sec=max(0.1, deadline - time.monotonic()))
    return peer_ssh.active_peer_ssh_pids()
