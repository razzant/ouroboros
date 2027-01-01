"""The one OpenSSH session a remote engine's tunnel holds, and the principal it proves (``remote_engines``).

A tunnel is ONE supervised OpenSSH master on a fresh control socket (``master_options``): the engine descriptor, its
token, the API forward (``ssh -O forward``), staged copies, returns and fact reads all ride it (``rider_options``), so
every byte goes to the computer and login that session authenticated, never wherever the alias resolves at a later
step. A rider reads no configuration (``-F`` the null device) and never connects on its own: when its session is
gone, ``ProxyCommand=false`` ends OpenSSH's fallback to a direct connection, and a step bound to no session is
refused before anything is sent. The session itself keeps the owner's OpenSSH trust whole: ``known_hosts``,
certificate authorities, revocation, ``ProxyJump``, keys and the agent stay as configured, never copied or switched
off. On OpenSSH's command line the first value of an option wins, so the options every step shares
(``remote_engines._SSH_OPTIONS``) leave these to this module.

The principal is what that session observed after OpenSSH's own verification: the host key OpenSSH matched (its
``VisualHostKey`` line in the session's own ``-E`` log, where no server banner or proxy command writes; a log naming
a second key refuses) and the uid its login reads. Every remote binding records it (``remote_engines.remote_ref``),
and later work reaches only the same one (``remote_engines.bound_gateway``), whatever is trusted since; a principal
that cannot be read sends nothing. The master must stay in the foreground and answer ``-O check`` on its own socket:
where OpenSSH does not prove that, the session is refused, nothing is sent, and no direct connection is tried.

Its control socket must bind within AF_UNIX together with the temporary name OpenSSH binds first (``control_home``):
beside the connections' folders when it does, else in one private folder of the user's home (``~/.ouroboros-ssh``),
refused before any session when neither fits. An engine that rotated its port or token behind a living session is
reached again through that same session only (``handshaken``, ``renew_forward``), never by a new sign-in.
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
import secrets
import stat
import time
from typing import Any, Callable, Dict, List, Mapping, Optional

log = logging.getLogger(__name__)

# What OpenSSH's client logs once the host key matched (``VisualHostKey``), before its random art: ``Host key
# fingerprint is: SHA256:...`` since OpenSSH 10, ``Host key fingerprint is SHA256:...`` before it.
_HOST_KEY = re.compile(r"^Host key fingerprint is:? (SHA256:[A-Za-z0-9+/]{43})\r?$", re.MULTILINE)
_MASTER = re.compile(rb"Master running \(pid=(\d+)\)")  # ``ssh -O check``
_CONTROL = ".s"
_GENERATION = ("port", "pid", "control_path", "principal")  # what tells one published session from the next
_LOG_TAIL = 300
_CONTROL_NAME = re.compile(r"\.s[0-9a-f]{8}")  # exactly what ``control_path`` names: cleanup removes nothing else
_TOKEN_NAME = re.compile(r"token(?:-[0-9]{1,5})?")  # an attach's ``token``, a renewed generation's ``token-<port>``
_OPENSSH_TEMP = 17  # OpenSSH binds ``<ControlPath>.<16 random characters>`` first, then renames it into place
from ouroboros.credential_shapes import SSH_CONTROL_HOME_NAME as _SHORT_HOME


def _room() -> int:
    """The bytes a ControlPath may take: AF_UNIX's path (104 bytes on macOS, 108 on Linux) less its NUL and the
    temporary suffix OpenSSH binds first."""
    from ouroboros.test_environment import SUN_PATH

    return SUN_PATH - 1 - _OPENSSH_TEMP


def _fits(folder: pathlib.Path) -> bool:
    """Whether a control socket in ``folder`` binds within ``_room``, counted in bytes."""
    try:
        return len(os.fsencode(str(folder / f"{_CONTROL}{'0' * 8}"))) <= _room()
    except (UnicodeError, ValueError):
        return False


def _short_home() -> Optional[pathlib.Path]:
    """``~/.ouroboros-ssh`` in this user's physical home (``test_environment.private_scratch_home``); ``None`` where
    users have no such home."""
    from ouroboros.test_environment import private_scratch_home

    home = private_scratch_home()
    return home / _SHORT_HOME if home is not None else None


def control_home(home: pathlib.Path) -> pathlib.Path:
    """Where a new control socket goes: ``home`` (beside the connections' folders) when a socket there binds within
    AF_UNIX (``_room``), else ``~/.ouroboros-ssh``, made 0700 when absent and used only while it is a real folder of
    this user's that no one else can open, its every ancestor root's or this user's alone
    (``test_environment.unsafe_ancestor``); an existing folder is never repaired. Refused, before any session is
    opened, when neither fits or that folder fails the check."""
    from ouroboros.remote_engines import _unavailable
    from ouroboros.test_environment import unsafe_ancestor

    if _fits(home):
        return home
    short = _short_home()
    if short is None or not _fits(short):
        raise _unavailable("remote_ssh_path_too_long", f"The data folder {home} is too long for an SSH control "
                           "socket and no short private folder in your home fits one, so no SSH session was opened. "
                           "Keep Ouroboros's data in a folder with a shorter path to reach remote engines.")
    try:
        short.mkdir(mode=0o700, exist_ok=True)
        seen = os.lstat(short)
    except OSError as exc:
        problem = f"it could not be made or read ({type(exc).__name__})"
    else:
        problem = unsafe_ancestor(short, absent_ok=False) or (
            "" if stat.S_ISDIR(seen.st_mode) and seen.st_uid == os.geteuid() and not seen.st_mode & 0o077
            else "it is not a folder only you can open")
    if problem:
        raise _unavailable("remote_ssh_path_unusable", f"The SSH control folder {short} cannot be used ({problem}), "
                           "so no SSH session was opened.")
    return short


def control_path(home: pathlib.Path) -> str:
    """A fresh control socket in ``control_home(home)``, never reused, so a step bound to an ended session reaches
    none."""
    return str(control_home(home) / f"{_CONTROL}{secrets.token_hex(4)}")


def is_control_path(path: str, home: pathlib.Path) -> bool:
    """Whether ``path`` is exactly a socket name ``control_path`` makes, directly beside ``home`` or in the private
    home folder."""
    named = pathlib.Path(path) if path else None
    return named is not None and bool(_CONTROL_NAME.fullmatch(named.name)) and named.parent in (home, _short_home())


def owned_token(facts: Mapping[str, Any], folder: pathlib.Path) -> Optional[pathlib.Path]:
    """The token file a published generation names, when it is exactly one of this connection's own in ``folder``."""
    named = pathlib.Path(str(facts.get("tokenPath") or ""))
    return named if named.parent == folder and _TOKEN_NAME.fullmatch(named.name) else None


def owned_files(facts: Mapping[str, Any], folder: pathlib.Path) -> List[pathlib.Path]:
    """What a published generation owns beside its descriptor, named exactly: its control socket and its token."""
    control, token = str(facts.get("control_path") or ""), owned_token(facts, folder)
    return [*([pathlib.Path(control)] if is_control_path(control, folder.parent) else []),
            *([token] if token is not None else [])]


def master_options(control: str, log: str) -> List[str]:
    """The session's own options: the master of ``control`` while its custody holds it in the foreground
    (``ControlPersist=no``, ``ForkAfterAuthentication=no``), with no command or forward of its own (the API's is asked
    of it), and ``log`` as its own log (the host key line)."""
    return ["-N", "-E", log, "-o", "ControlMaster=yes", "-o", f'ControlPath="{control}"', "-o", "ControlPersist=no",
            "-o", "ForkAfterAuthentication=no", "-o", "ClearAllForwardings=yes", "-o", "LogLevel=INFO",
            "-o", "VisualHostKey=yes", "-o", "FingerprintHash=sha256"]


def rider_options(host: Mapping[str, Any]) -> List[str]:
    """A step riding only the session ``host`` names (a tunnel's published facts, or a binding re-proven by them);
    refused, with nothing sent, when it names none."""
    from ouroboros.remote_engines import _unavailable

    control = str(host.get("control_path") or "")
    if not control:
        raise _unavailable("remote_ssh_session_unbound", "No SSH session of the tunnel to "
                           f"{host.get('connection') or host.get('name') or 'this engine'} carries this step, so it "
                           "was sent nowhere; connect again.")
    return ["-F", os.devnull, "-o", "ControlMaster=no", "-o", f'ControlPath="{control}"', "-o", "ProxyCommand=false",
            "-o", "LogLevel=ERROR"]


def control_argv(host: Mapping[str, Any], command: str, *extra: str) -> List[str]:
    """``ssh -O command`` to the session ``host`` names: ``check`` answers its pid, ``forward`` asks it for ``extra``."""
    from ouroboros.remote_engines import _SSH_OPTIONS, _ssh_executable

    return [_ssh_executable(), *_SSH_OPTIONS, *rider_options(host), "-O", command, *extra, str(host["ssh_host"])]


def master_pid(stderr: bytes) -> int:
    found = _MASTER.search(stderr or b"")
    return int(found.group(1)) if found else 0


def logged(path: pathlib.Path, start: int = 0, size: int = _LOG_TAIL) -> bytes:
    """At most the last ``size`` bytes of what ``path`` logged from ``start`` on (this attach's part); b"" unread."""
    try:
        with open(path, "rb") as held:
            end = held.seek(0, os.SEEK_END)
            held.seek(max(start, end - size))
            return held.read(size)
    except OSError:
        return b""


def observed_host_key(log: str, name: str) -> str:
    """The one host key this session's OpenSSH verified, as its own log names it; refused unless exactly one."""
    from ouroboros.remote_engines import _unavailable

    found = set(_HOST_KEY.findall(log or ""))
    if len(found) != 1:
        raise _unavailable("remote_ssh_host_key_unread", f"OpenSSH reached {name}, but its session log does not name "
                           "exactly one verified host key (an OpenSSH that logs no VisualHostKey line, or one that "
                           "skipped it, as CheckHostIP meeting a new address or a key vouched for by SSHFP records "
                           "does), so the computer reached is not proven and nothing was sent.")
    return found.pop()


def principal(host_key: str, uid: int) -> str:
    """Who a session reached: the verified host key and the uid it logged in as."""
    return f"{host_key}/{int(uid)}"


def session_target(facts: Mapping[str, Any]) -> Dict[str, str]:
    """The login and computer name the tunnel's own session reached, as read through it, and its principal: the trust
    step and Install name them, and the owner's trust binds that principal with the store (``{"user", "hostname",
    "principal"}``, empty while unread)."""
    return {"user": str(facts.get("login") or "")[:200], "hostname": str(facts.get("node") or "")[:200],
            "principal": str(facts.get("principal") or "")[:200]}


def with_target(exc: Exception, facts: Mapping[str, Any]) -> Exception:
    exc.target = session_target(facts)  # an empty server's Check still names whom its session reached
    return exc


def bound_endpoint(published: Mapping[str, Any]) -> Any:
    """The loopback endpoint of the very generation ``published`` names (``_endpoint_from_descriptor``: loopback rule,
    token file, descriptor stamp), refused when the descriptor now names another session: one generation's facts are
    never paired with another's forward."""
    from ouroboros.gateways import claudexor_metadata as metadata
    from ouroboros.gateways.claudexor import _endpoint_from_descriptor
    from ouroboros.remote_engines import _tunnel_dir, _unavailable
    from ouroboros.utils import read_json_dict

    path = _tunnel_dir(str(published["connection"])) / "control-api.json"
    endpoint = _endpoint_from_descriptor(path)
    current = read_json_dict(path) or {}
    stamp = metadata.descriptor_stamp(path) or ()
    if endpoint.descriptor_identity != stamp or not same_generation(current, published):
        raise _unavailable("remote_engine_busy", f"The tunnel to {published['connection']} was replaced while this "
                           "call opened it; nothing was sent: try again.")
    return endpoint


def principal_refusal(held: Optional[Mapping[str, Any]], ref: Mapping[str, Any], name: str) -> Optional[Exception]:
    """``None`` when the session behind ``held`` reached the computer and login ``ref`` was recorded on; else the
    refusal: that work stays where it was made, and nothing of it goes elsewhere, whatever is trusted since."""
    from ouroboros.remote_engines import _unavailable

    if str((held or {}).get("principal") or "") == str(ref.get("principal") or ""):
        return None
    return _unavailable("remote_engine_changed", f"The SSH session to {name!r} reached another computer or login "
                        "(another verified host key or uid) than this work was recorded on; the work is kept, "
                        "not moved, and nothing was sent.")


def same_generation(one: Optional[Mapping[str, Any]], other: Optional[Mapping[str, Any]]) -> bool:
    """Whether two published facts name the same session generation (``_GENERATION``)."""
    return all((one or {}).get(key) == (other or {}).get(key) for key in _GENERATION)


def _serves(current: Optional[Mapping[str, Any]], row: Mapping[str, Any]) -> bool:
    """The published tunnel answers for ``row``: same address and home, a proven store and principal, alive by custody."""
    from ouroboros.remote_engines import _alive, _matches

    return bool(_matches(current, row) and _alive(current) and current.get("principal"))


def _left(end: float) -> float:
    """What remains of one monotonic deadline; spent, a prompt typed refusal."""
    from ouroboros.remote_engines import _unavailable

    left = end - time.monotonic()
    if left <= 0:
        raise _unavailable("poll_wall_timeout", "The call used its time bound; nothing more was sent.")
    return left


def _maybe_rotated(exc: BaseException) -> bool:
    """Whether a failed handshake could follow an engine that rotated its port or token: the forward carried no answer
    or the token was refused. Only a signal to read the descriptor again; never proof, and never a read timeout."""
    from ouroboros.gateways.claudexor import _OBSERVATION_READ_TIMEOUT

    status = int(getattr(exc, "status_code", 0) or 0)
    return status in (401, 403) or (getattr(exc, "code", "") == "daemon_unreachable" and not status
                                    and getattr(exc, "observation_reason", "") != _OBSERVATION_READ_TIMEOUT)


def forward_spec(local: int, facts: Mapping[str, Any]) -> str:
    """The ``-L`` of the API's forward: this computer's loopback port ``local`` to the engine's loopback address."""
    address = str(facts["remote_host"])
    target = f"[{address}]" if ":" in address else address
    return f"127.0.0.1:{int(local)}:{target}:{int(facts['remote_port'])}"


def _held_token(facts: Mapping[str, Any]) -> str:
    try:
        return pathlib.Path(str(facts.get("tokenPath") or "")).read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return ""


def attachment_allowed(attach: bool | Callable[[], bool]) -> bool:
    """A background caller can carry live admission to the SSH effect, not just to gateway construction."""
    return attach() if callable(attach) else attach


def handshaken(row: Mapping[str, Any], facts: Mapping[str, Any], timeout_sec: Optional[float] = None,
               renew: bool | Callable[[], bool] = False) -> Any:
    """A gateway on the tunnel ``facts`` names (``remote_engines.RemoteEngineGateway``), its handshake done. With
    ``renew`` (an attaching caller), a handshake that got no answer or a refused token asks ``renew_forward`` once,
    which changes something only when the descriptor or token read again through the same live session rotated; the
    handshake alone is then asked again. ``timeout_sec`` is one monotonic deadline for all of it: once spent, the call
    fails at once (``poll_wall_timeout``). No other request is ever repeated."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.remote_engines import RemoteEngineGateway, default_remote_root

    end = None if timeout_sec is None else time.monotonic() + float(timeout_sec)
    renewed = False
    while True:
        client = RemoteEngineGateway({**facts, "remote_root": row["remote_root"] or default_remote_root(facts)})
        try:
            client.handshake(**({} if end is None else {"timeout_sec": _left(end)}))
            return client
        except BaseException as exc:
            client.close()
            if isinstance(exc, ClaudexorUnavailable):
                exc.forward_renewed = renewed
            if renewed or not _maybe_rotated(exc) or not attachment_allowed(renew):
                raise
            if not (facts := renew_forward(row, facts, end, **({"admitted": renew} if callable(renew) else {}))):
                raise
            renewed = True


def renew_forward(row: Mapping[str, Any], failed: Mapping[str, Any], end: Optional[float] = None, *,
                  admitted: bool | Callable[[], bool] = True) -> Optional[dict]:
    """Renew the forward of the generation ``failed`` only when the descriptor read again through that same live
    session (its control socket and verified host key; never a new session) proves the engine rotated its address,
    port or token: the principal is checked first, and an unreadable local token proves nothing. Under the
    connection's attach lock and within ``end`` (one monotonic deadline; ``None``: the ordinary step bound), a
    provisional forward is asked of the session and proves the store this tunnel proved; only while the earlier
    generation is still the published live one and Panic was not pressed is the new one published with its own
    ``token-<port>``. Only after that commit are the earlier forward cancelled and its token removed: a cancel that
    fails or runs out of time is logged, never called closed, and that forward stays under the same measured master
    until Disconnect stops it. ``None``, the caller's refusal standing and the earlier generation intact, when
    nothing is proven rotated, time ran out or a step before the commit fails (only this call's provisional forward
    and token are disposed); another generation answering is returned as it is; another principal or store refuses
    (``remote_engine_changed``) and moves nothing."""
    from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable, DaemonEndpoint
    from ouroboros.execution_domain import bound_store_refusal
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.remote_deadline import _panicked
    from ouroboros.remote_engines import (_descriptor, _free_port, _token, _tunnel_dir, _unavailable, _write_private,
                                          published, remote_ref, run_tracked)
    from ouroboros.runtime_limits import REMOTE_ENGINE_SSH_COMMAND_SEC
    from ouroboros.utils import atomic_write_json, utc_now_iso

    name, held, added, provisional, host = str(row["name"]), None, "", None, {}
    folder = _tunnel_dir(name)

    def step() -> float:  # one step's bound, never past the caller's deadline
        return REMOTE_ENGINE_SSH_COMMAND_SEC if end is None else min(_left(end), REMOTE_ENGINE_SSH_COMMAND_SEC)

    def ask(command: str, spec: str) -> None:  # of the session itself (``ssh -O``)
        run_tracked(control_argv(host, command, "-L", spec), timeout_sec=step(),
                    what=f"Asking the SSH session to {name} to {command} a forward")

    def cancel(spec: str, which: str) -> None:  # never called closed unless the session confirmed it
        try:
            ask("cancel", spec)
        except ClaudexorUnavailable as exc:
            log.warning("The %s forward to %s (%s) is not confirmed closed (%s); it stays under the same SSH session "
                        "until Disconnect", which, name, spec, exc.code)

    try:
        if not attachment_allowed(admitted) or _panicked():
            return None
        held = acquire_exclusive_file_lock(folder / "attach.lock", timeout_sec=step(),
                                           stale_sec=REMOTE_ENGINE_SSH_COMMAND_SEC * 8, recover_released=True)
        now = published(name) if held is not None else None
        if not _serves(now, row) or not now.get("host_key") or not attachment_allowed(admitted):
            return None
        if not same_generation(now, failed):
            return now  # another caller renewed or replaced it meanwhile: that generation answers
        host = {**row, "control_path": now["control_path"], "host_key": now["host_key"]}
        facts = _descriptor(host, step())
        if facts["principal"] != now["principal"]:
            raise _unavailable("remote_engine_changed", f"The SSH session to {name} now reads another login; "
                               "nothing was moved or sent.")
        token, known = _token(host, facts["remote_token_path"], step()), _held_token(now)
        moved = any(facts[key] != now.get(key) for key in ("remote_host", "remote_port"))
        if not moved and (not known or token == known):
            return None  # nothing proven rotated there: the session and its forward stay as they are
        local = _free_port()
        if not attachment_allowed(admitted):
            return None
        ask("forward", added := forward_spec(local, facts))
        probe = ClaudexorGateway(DaemonEndpoint(host="127.0.0.1", port=local, token=token))
        try:
            probe.handshake(timeout_sec=step())
        finally:
            probe.close()
        if probe._store_identity != now.get("store"):
            raise bound_store_refusal("remote_engine_changed", f"The engine behind {name} restarted with another store "
                                      "than its tunnel proved; nothing was moved or sent. Disconnect it and check it "
                                      "again before trusting the engine there.", remote_ref(now))
        if (_panicked() or not _serves(current := published(name), row) or not same_generation(current, now)
                or not attachment_allowed(admitted)):
            return None
        _write_private(provisional := folder / f"token-{local}", token.encode("utf-8"))
        renewed = {**now, **{key: value for key, value in facts.items() if key != "remote_token_path"}, "port": local,
                   "tokenPath": str(provisional), "engine_version": probe.engine_version,
                   "engine_build_sha": probe.engine_build_sha, "renewed_at": utc_now_iso()}
        if not attachment_allowed(admitted):
            return None
        atomic_write_json(folder / "control-api.json", renewed)
        added, provisional = "", None  # committed: what follows only retires the earlier generation
        try:
            cancel(forward_spec(now["port"], now), "earlier")
            if (old := owned_token(now, folder)) is not None:
                old.unlink(missing_ok=True)
        except (OSError, KeyError, TypeError, ValueError):
            log.warning("The earlier generation of %s was not fully retired; it stays under the same SSH session "
                        "until Disconnect", name, exc_info=True)
        return renewed
    except ClaudexorUnavailable as exc:
        if exc.code == "remote_engine_changed":
            raise
        log.info("The forward to %s was not renewed (%s)", name, exc.code)
        return None
    except (OSError, KeyError, TypeError, ValueError):
        log.warning("Renewing the forward to %s failed", name, exc_info=True)
        return None
    finally:
        if provisional is not None:  # never published: this call's own token goes
            try:
                provisional.unlink(missing_ok=True)
            except OSError:
                log.warning("The unpublished token %s could not be removed", provisional, exc_info=True)
        if added:  # never published: this call's own forward goes
            cancel(added, "unpublished")
        if held is not None:
            release_exclusive_file_lock(folder / "attach.lock", held)


__all__ = ["bound_endpoint", "control_argv", "control_home", "control_path", "forward_spec", "handshaken",
           "is_control_path", "logged", "master_options", "master_pid", "observed_host_key", "owned_files",
           "owned_token", "principal", "principal_refusal", "renew_forward", "rider_options", "same_generation",
           "session_target", "with_target"]
