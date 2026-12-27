"""Attach-only Claudexor connections over the owner's OpenSSH configuration.

``OUROBOROS_ENGINE_CONNECTIONS`` rows hold no secrets. ``normalize_engine_connections`` requires ``name`` and
``ssh_host``; optional fields are ``label``, ``engine_home``, ``remote_root``, ``workspaces``, ``enabled``, ``trusted``.
``ssh_host`` is an OpenSSH destination (an alias, ``user@host``, ``host:port`` or ``user@[v6]``; ``_DESTINATION``).
Keys, agent, known_hosts and ProxyJump stay OpenSSH's. The engine's configuration root is ``~/.claudexor/v3`` by
default or ``<data>/claudexor`` for an owned installation. ``default_remote_root`` and ``remote_workspace`` own staging.

One supervised daemon-scope SSH master per connection survives its caller, but not Disconnect or Panic. Tracked
riders read the descriptor and token and stage work. ``_open_tunnel`` reuses the owned engine's loopback descriptor
shape under ``<data>/state/remote_engines/<name>/``. The ``0600`` token never reaches logs, status, UI or models.
``_SSH_OPTIONS`` and ``remote_ssh.master_options`` own strict host keys, batch mode and master isolation. Attach and
Disconnect leave engine and runs alone; ``remote_engine_not_running`` leaves starting it to the host owner.

``execution_domain`` records the ``engine_ref`` built by ``remote_ref`` before POST. ``bound_gateway`` re-proves that
recipient for later operations, including Stop. A re-pointed row refuses (``remote_engine_changed``); another
connection proving the same store cannot move the work there.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import re
import shlex
import shutil
import socket
import subprocess
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable, _is_loopback
from ouroboros.execution_domain import REMOTE_ENGINE, bound_store_refusal
from ouroboros.remote_fact_mirror import FactMirror, fact_mirror_root, time_left
from ouroboros.remote_ssh import (attachment_allowed, bound_endpoint, control_argv, control_path, handshaken,
                                  logged, master_options, master_pid, observed_host_key, owned_files, principal, principal_refusal,
                                  rider_options, session_target, with_target)
from ouroboros.settings_launch_inputs import ENGINE_CONNECTIONS_KEY

log = logging.getLogger(__name__)

DEFAULT_ENGINE_HOME = "~/.claudexor/v3"
DEFAULT_REMOTE_FOLDER = "ouroboros-runs"  # session copies in the SSH user's home when a row names no remote_root
DESCRIPTOR_REL = "daemon/control-api.json"
# The connection-name grammar of named API connections (``provider_models``); ``default`` and ``local`` stay the
# owned engine's spellings.
CONNECTION_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")
_RESERVED_NAMES = frozenset({"default", "local"})
# An alias, ``user@host``, ``host:port`` or ``user@[v6]``: argv never passes through a local shell, so the only
# hazard is an option (a leading ``-``) or whitespace.
_DESTINATION = re.compile(r"[A-Za-z0-9_.\[][A-Za-z0-9_.@%+:\[\]-]{0,254}")
_ROW_KEYS = frozenset({"name", "label", "ssh_host", "engine_home", "remote_root", "workspaces", "enabled", "trusted"})
TRUST_KEY = "OUROBOROS_ENGINE_TRUST"  # {name: {store, principal}} proven when the owner trusted it, beside the rows
_STORE_MAX = 200
_LABEL_MAX = 80
# Every prompt is a refusal, and nothing the owner's ssh_config adds may outlive or widen this process's custody.
_SSH_OPTIONS = (
    "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ForwardAgent=no", "-o", "ForwardX11=no",
    "-o", "PermitLocalCommand=no", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=15",
    "-o", "ServerAliveCountMax=4",
)
_OUTPUT_CAP = 1024 * 1024  # a descriptor, token or receipt: anything larger is not the answer asked for
_STDERR_CAP = 64 * 1024


def _unavailable(code: str, message: str) -> ClaudexorUnavailable:
    return ClaudexorUnavailable(code, message)


# --- the rows ----------------------------------------------------------------------------------------------
def remote_path_error(value: Any, *, home_ok: bool = True) -> str:
    """Why ``value`` is not a usable folder on a remote host ("" when it is): absolute (or ``~/``-relative to the
    SSH user's home), without control characters, empty, ``.`` or ``..`` parts, and never the root itself."""
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        return "is required: an absolute folder on that host"
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in value):
        return "must not contain control characters"
    relative = value[2:] if home_ok and value.startswith("~/") else None
    if relative is None and not value.startswith("/"):
        return "must be an absolute path" + (" or start with ~/" if home_ok else "")
    body = relative if relative is not None else value[1:]
    if not body or any(part in ("", ".", "..") for part in body.split("/")):
        return "must name a folder below the root, without empty, '.' or '..' parts"
    return ""


def normalize_engine_connections(raw: Any) -> Tuple[List[dict], str]:
    """``(rows, error)`` for a saved ``OUROBOROS_ENGINE_CONNECTIONS``: the rows as written, or the first problem as
    one owner-facing sentence (nothing saved). Shape only: no host is contacted."""
    key = ENGINE_CONNECTIONS_KEY
    if raw is None:
        return [], ""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else []
        except ValueError:
            return [], f"{key} must be a JSON list of engine connections."
    if not isinstance(raw, list):
        return [], f"{key} must be a list of engine connections."
    rows, seen = [], set()
    for index, row in enumerate(raw):
        where = f"{key}[{index}]"
        if not isinstance(row, dict):
            return [], f"{where} must be an object."
        unknown = sorted(set(row) - _ROW_KEYS)
        if unknown:
            return [], f"{where}: unknown field(s) {', '.join(unknown)}."
        name = row.get("name")
        if not isinstance(name, str) or not CONNECTION_NAME.fullmatch(name) or name in _RESERVED_NAMES:
            return [], (f"{where}: name must be 1-32 lowercase letters, digits, '-' or '_', starting with a letter "
                        "or digit, and is neither 'default' nor 'local'.")
        if name in seen:
            return [], f"{where}: the engine connection {name!r} is defined twice."
        seen.add(name)
        host = row.get("ssh_host")
        if not isinstance(host, str) or not _DESTINATION.fullmatch(host):
            return [], (f"{where}: ssh_host must be an SSH destination this computer already reaches, such as an "
                        "alias from ~/.ssh/config or user@host.")
        for name_of_field, home_ok in (("engine_home", True), ("remote_root", False)):  # the engine reads remote_root
            if name_of_field in row and (error := remote_path_error(row[name_of_field], home_ok=home_ok)):
                return [], f"{where}: {name_of_field} {error}."
        workspaces = row.get("workspaces", [])
        if not isinstance(workspaces, list) or len(workspaces) > 32:
            return [], f"{where}: workspaces must be a list of at most 32 absolute folders on that host."
        for item in workspaces:
            if error := remote_path_error(item, home_ok=False):
                return [], f"{where}: workspace {item!r} {error}."
        label = row.get("label", "")
        if not isinstance(label, str) or len(label) > _LABEL_MAX or any(ord(ch) < 32 for ch in label):
            return [], f"{where}: label must be one line of at most {_LABEL_MAX} characters."
        for flag in ("enabled", "trusted"):
            if not isinstance(row.get(flag, flag == "enabled"), bool):
                return [], f"{where}: {flag} must be true or false."
        rows.append(dict(row))
    return rows, ""


def normalize_engine_trust(raw: Any) -> Tuple[Dict[str, Dict[str, str]], str]:
    """``({name: {store, principal}}, error)`` of ``OUROBOROS_ENGINE_TRUST``; a bare store reads with no principal."""
    if raw is None or raw == "":
        return {}, ""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {}, f"{TRUST_KEY} must be a JSON object {{engine: {{store, principal}}}}."
    if not isinstance(raw, dict):
        return {}, f"{TRUST_KEY} must be an object {{engine: {{store, principal}}}}."
    out = {}
    for name, pair in raw.items():
        if not isinstance(name, str) or not CONNECTION_NAME.fullmatch(name):
            return {}, f"{TRUST_KEY}: {name!r} is not an engine name."
        out[name] = pair = {"store": pair, "principal": ""} if isinstance(pair, str) else pair
        if not isinstance(pair, dict) or set(pair) != {"store", "principal"} or not pair["store"] or any(
                not isinstance(part, str) or len(part) > _STORE_MAX or any(ord(ch) < 33 for ch in part)
                for part in pair.values()):
            return {}, f"{TRUST_KEY}[{name!r}] must be the store and the SSH principal its check proved."
    return out, ""


def engine_connection_rows(settings: Optional[Mapping[str, Any]] = None) -> List[dict]:
    """The saved rows of ``settings`` (else this process's runtime view); an unusable saved value names none. Each
    trusted row carries, in memory only, what its trust is bound to (``trusted_store``, ``trusted_principal``)."""
    from ouroboros.settings_integrity import runtime_setting

    value = runtime_setting if settings is None else settings.get
    rows, error = normalize_engine_connections(value(ENGINE_CONNECTIONS_KEY))
    if error:
        log.warning("Engine connections unreadable: %s", error)
        return []
    trust, trust_error = normalize_engine_trust(value(TRUST_KEY))
    if trust_error:
        log.warning("Engine trust unreadable, every engine reads as untrusted: %s", trust_error)
    return [{**row, **({f"trusted_{key}": part for key, part in trust[row["name"]].items()}
                       if row.get("trusted") is True and row["name"] in trust else {})} for row in rows]


def trust_store(row: Mapping[str, Any]) -> str:
    """The store the owner's trust is bound to: the engine identity its check proved when the owner confirmed "I trust
    it with this" (``trusted_store`` with its ``trusted_principal``); "" while untrusted or bound to no principal."""
    return str(row.get("trusted_store") or "") if row.get("trusted") is True and row.get("trusted_principal") else ""


def _resolved(row: Mapping[str, Any]) -> dict:
    return {"name": str(row["name"]), "label": str(row.get("label") or "").strip(), "ssh_host": str(row["ssh_host"]),
            "engine_home": str(row.get("engine_home") or DEFAULT_ENGINE_HOME),
            "remote_root": str(row.get("remote_root") or ""), "workspaces": list(row.get("workspaces") or []),
            "enabled": row.get("enabled", True) is not False, "trusted": bool(trust_store(row)),
            "trusted_store": trust_store(row), "trusted_principal": str(row.get("trusted_principal") or "")}


class _AdmissionRefusal(ClaudexorUnavailable):
    """A local settings/trust refusal whose cause is independent of start and staging fate."""

    def __init__(self, code: str, reason: str):
        self.admission_reason = reason
        super().__init__(code, f"{reason} Nothing was sent.")


def _require_new_work(name: str, *, enabled: bool, trusted: bool) -> None:
    if not enabled:
        raise _AdmissionRefusal("remote_engine_disabled", f"The engine {name!r} does not accept new sessions. "
                                "Nothing moved to another engine.")
    if not trusted:  # a session's context (instructions, memory, files) goes there
        raise _AdmissionRefusal("remote_engine_untrusted", f"The engine {name!r} is not trusted with this installation's "
                                "context yet: check it and confirm \"I trust it with this\" on its page in Settings › Claudexor engines.")


def admit_new_work(name: str, proven_store: str, proven_principal: str, *, consent: Tuple[str, str] = ("", ""),
                   settings: Optional[Mapping[str, Any]] = None) -> dict:
    """The one check before anything new (a fresh start, a continuation, a reviewer seat, a model request) goes to
    ``name``: the row exists, accepts new sessions and the owner's trust is bound to the store and SSH principal this
    connection proves now. Another store, computer or login, a re-pointed row or a trust naming no principal takes
    nothing new until the owner confirms again; recorded work keeps its own binding (``bound_gateway``) and is still
    collected and stopped. ``consent``: the ``(store, principal)`` of Add engine's test session, bound the same way."""
    row = engine_connection(name, settings, new_work=False)
    bound = tuple(consent) if consent[0] else (row["trusted_store"], row["trusted_principal"])
    _require_new_work(name, enabled=row["enabled"], trusted=all(bound))
    if (proven_store, proven_principal) != bound:
        raise _AdmissionRefusal("remote_engine_identity_changed", f"The engine behind {name!r} is not the one you trusted "
                                "(another store, computer or login answers now), so it takes no new work until you check "
                                "it and confirm your trust again. Work already there is still collected.")
    return row


def engine_connection(name: str, settings: Optional[Mapping[str, Any]] = None, *, new_work: bool = True) -> dict:
    """One configured connection with its defaults; a missing row, or a disabled one for ``new_work``, refuses.

    Recorded work keeps reaching a disabled connection (collection, Stop): switching it off takes no new work."""
    row = next((item for item in engine_connection_rows(settings) if item.get("name") == name), None)
    if row is None:
        raise _AdmissionRefusal("remote_engine_unconfigured", f"No engine connection named {name!r} is configured in "
                                "Settings › Claudexor engines. Nothing moved to another engine.")
    resolved = _resolved(row)
    if new_work:
        _require_new_work(name, enabled=resolved["enabled"], trusted=resolved["trusted"])
    return resolved


# --- SSH ---------------------------------------------------------------------------------------------------
def _ssh_executable() -> str:
    from ouroboros.platform_layer import bootstrap_process_path

    bootstrap_process_path()
    found = shutil.which("ssh")
    if not found:
        raise _unavailable("remote_ssh_missing", "No ssh program is on this computer's PATH, so no remote engine can "
                           "be reached; install OpenSSH's client.")
    return found


def remote_shell_path(path: str) -> str:
    """``path`` as one word of a POSIX shell on the host: quoted, a ``~/`` prefix read from that shell's ``$HOME``."""
    return f'"$HOME"/{shlex.quote(path[2:])}' if path.startswith("~/") else shlex.quote(path)


def ssh_argv(host: Mapping[str, Any], script: str) -> List[str]:
    """One ssh step running ``script`` under the host's ``/bin/sh`` (whatever the login shell is), unforwarded, riding
    only the tunnel session ``host`` names (``remote_ssh.rider_options``): nowhere once that session is gone."""
    if not _DESTINATION.fullmatch(str(host.get("ssh_host") or "")):
        raise _unavailable("remote_engine_invalid", "The engine connection's SSH destination is not usable.")
    return [_ssh_executable(), *_SSH_OPTIONS, *rider_options(host), "-o", "ClearAllForwardings=yes",
            str(host["ssh_host"]), f"sh -c {shlex.quote(script)}"]


def ssh_failure(code: int, stderr: bytes, what: str) -> ClaudexorUnavailable:
    """A typed SSH or remote-command failure; the text is OpenSSH's or the host's own, bounded, never a token."""
    text = stderr.decode("utf-8", "replace").strip()[-600:]
    if code == 255:
        lowered = text.lower()
        if "host key verification failed" in lowered or "host key for" in lowered:
            return _unavailable("remote_ssh_host_key_unverified", f"{what}: OpenSSH did not verify the host key "
                                f"({text or 'no detail'}). Connect once in a terminal and accept the key you checked.")
        if "permission denied" in lowered or "passphrase" in lowered or "password" in lowered:
            return _unavailable("remote_ssh_needs_interaction", f"{what}: OpenSSH needs an interactive sign-in "
                                f"({text or 'no detail'}); Ouroboros never answers prompts. Load the key into "
                                "ssh-agent or configure key authentication for this alias.")
        return _unavailable("remote_ssh_failed", f"{what}: ssh failed ({text or 'exit 255'}).")
    return _unavailable("remote_command_failed", f"{what}: the host answered exit {code} ({text or 'no detail'}).")


@dataclass
class SshResult:
    code: int
    stdout: bytes
    stderr: bytes


def run_ssh(host: Mapping[str, Any], script: str, *, timeout_sec: float, what: str,
            feed: Optional[Callable[[Any], None]] = None, sink: Any = None, check: bool = True) -> SshResult:
    """One bounded SSH step riding the tunnel session ``host`` names (``ssh_argv``, ``run_tracked``)."""
    return run_tracked(ssh_argv(host, script), timeout_sec=timeout_sec, what=what, feed=feed, sink=sink,
                       check=check)


def run_tracked(argv: List[str], *, timeout_sec: float, what: str, feed: Optional[Callable[[Any], None]] = None,
                sink: Any = None, check: bool = True) -> SshResult:
    """One bounded local command, never through a shell: a tracked child (Panic and the generation's stop reach it),
    killed at ``timeout_sec``. ``feed(stdin)`` streams its input on a thread; ``sink`` receives its whole stdout
    (otherwise at most ``_OUTPUT_CAP`` bytes are kept, more is a typed overflow). A non-zero exit raises unless
    ``check`` is False."""
    from ouroboros.platform_layer import merge_hidden_kwargs, subprocess_new_group_kwargs
    from ouroboros.process_containment import seconds_left
    from ouroboros.tools.shell_process import (CommandAdmissionClosed, _kill_process_group, contained_popen,
                                               retire_tracked, tracked_start)

    try:
        with tracked_start() as publish:
            proc = publish(contained_popen(
                subprocess.Popen, argv, stdin=subprocess.PIPE if feed else subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, **merge_hidden_kwargs(subprocess_new_group_kwargs())))
    except CommandAdmissionClosed as exc:
        raise _unavailable("remote_engine_stopping", f"{what}: this generation is stopping ({exc}); nothing was sent.") from exc
    except OSError as exc:
        raise _unavailable("remote_ssh_unavailable", f"{what}: {pathlib.Path(argv[0]).name} could not start "
                           f"({type(exc).__name__}).") from exc
    out, err, state = bytearray(), bytearray(), {}

    def drain_out() -> None:
        try:
            for chunk in iter(lambda: proc.stdout.read(65536), b""):
                if sink is not None:
                    sink.write(chunk)
                elif len(out) + len(chunk) > _OUTPUT_CAP:
                    state["overflow"] = True
                else:
                    out.extend(chunk)
        except Exception as exc:  # a sink failure ends the read; the command is then killed below
            state["read_error"] = f"{type(exc).__name__}: {exc}"

    def drain_err() -> None:
        for chunk in iter(lambda: proc.stderr.read(4096), b""):
            if len(err) < _STDERR_CAP:
                err.extend(chunk[:_STDERR_CAP - len(err)])

    def write_in() -> None:
        try:
            feed(proc.stdin)
        except Exception as exc:
            state["feed_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass

    threads = [threading.Thread(target=target, name=f"remote-ssh-{index}", daemon=True)
               for index, target in enumerate((drain_out, drain_err, *((write_in,) if feed else ())))]
    for thread in threads:
        thread.start()
    stop_by = None
    try:
        code = proc.wait(timeout=timeout_sec)
    except subprocess.TimeoutExpired as exc:
        stop_by = time.monotonic() + 5
        _kill_process_group(proc, deadline=stop_by)
        try:
            proc.wait(timeout=seconds_left(stop_by))
        except Exception:
            pass
        raise _unavailable("remote_ssh_timeout", f"{what}: no answer within {timeout_sec:.0f}s; "
                           "its effect on the host is unknown.") from exc
    finally:
        retire_tracked(proc, deadline=stop_by)
        for thread in threads:
            thread.join(timeout=10 if stop_by is None else seconds_left(stop_by))
    result = SshResult(code, bytes(out), bytes(err))
    if check and code != 0:  # the host's own words first: a refused stream also breaks its pipe
        raise ssh_failure(code, result.stderr, what)
    if state.get("feed_error") or state.get("read_error"):
        raise _unavailable("remote_transfer_failed", f"{what}: {state.get('feed_error') or state.get('read_error')}")
    if state.get("overflow"):
        raise _unavailable("remote_command_failed", f"{what}: the host's answer exceeded {_OUTPUT_CAP} bytes.")
    return result


# --- the installation's tunnel per connection ---------------------------------------------------------------

_LOCK = threading.Lock()
_STATUS: Dict[str, Dict[str, Any]] = {}
_HELD: Dict[str, Any] = {}  # this process's own Popen of a forward it spawned: reaped here once it is stopped
_FIT: Dict[str, Tuple[str, str, str]] = {}  # name -> (store, engine version, fit | refused): the last Check's verdict


def tunnel_purpose(name: str) -> str:
    """The process-custody purpose of ``name``'s forward (``process_custody``)."""
    return f"remote_engine_tunnel:{name}"


def _tunnel_dir(name: str, root: Any = None) -> pathlib.Path:
    from ouroboros import config

    return pathlib.Path(config.DATA_DIR if root is None else root) / "state" / "remote_engines" / name  # ``remote_stops.TUNNEL_HOME``


def _note(name: str, state: str, **facts: Any) -> None:
    from ouroboros.utils import utc_now_iso

    with _LOCK:
        _STATUS[name] = {"state": state, "at": utc_now_iso(), **facts}


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _descriptor(host: dict, step: float = 0) -> Dict[str, Any]:
    """Through the tunnel's session: whom it logged in as (home, uid, login name, computer name), then the running
    engine's ``{host, port, tokenPath}`` at ``engine_home`` with the descriptor owner's uid (the engine's user), a
    read, never a start; with the principal that session proved (``remote_ssh.principal``)."""
    from ouroboros.runtime_limits import REMOTE_ENGINE_SSH_COMMAND_SEC

    path = remote_shell_path(f"{host['engine_home'].rstrip('/')}/{DESCRIPTOR_REL}")
    script = (f"f={path}; printf '%s\\n' \"$HOME\" \"$(id -u)\" \"$(id -un 2>/dev/null || id -u)\" \"$(uname -n)\"; "
              "if [ ! -r \"$f\" ]; then echo 'no readable engine descriptor' >&2; exit 66; fi; "
              "(stat -c %u \"$f\" 2>/dev/null || stat -f %u \"$f\"); cat \"$f\"")
    what = f"Reading the engine descriptor on {host['name']}"
    answer = run_ssh(host, script, timeout_sec=step or REMOTE_ENGINE_SSH_COMMAND_SEC, check=False, what=what)
    lines = answer.stdout.decode("utf-8", "replace").splitlines()
    seen = dict(zip(("remote_home", "uid", "login", "node"), (line.strip() for line in lines[:4])))
    if answer.code == 66:  # no descriptor, but this session still observed its host key and login uid
        seen["principal"] = f'{host["host_key"]}/{seen["uid"]}' if seen.get("uid", "").isdecimal() else ""
        raise with_target(_unavailable("remote_engine_not_running", f"No running engine was found at "
                          f"{host['engine_home']} on {host['name']}: its descriptor is absent or unreadable for this "
                          "SSH user. Ouroboros only attaches to a running engine and never starts one."), seen)
    if answer.code != 0:
        raise ssh_failure(answer.code, answer.stderr, what)
    try:
        transport_uid, owner_uid, body = int(seen["uid"]), int(lines[4].strip()), json.loads("\n".join(lines[5:]))
        address, port = str(body.get("host") or ""), int(body.get("port") or 0)
        token_path = str(body.get("tokenPath") or "")
    except (IndexError, KeyError, ValueError, TypeError, AttributeError) as exc:
        raise _unavailable("remote_engine_descriptor_unreadable", f"The engine descriptor on {host['name']} is not "
                           "the {host, port, tokenPath} object an engine writes.") from exc
    if not _is_loopback(address) or not 0 < port < 65536 or not token_path.startswith("/"):
        raise _unavailable("remote_engine_descriptor_unreadable", f"The engine descriptor on {host['name']} names a "
                           "non-loopback address, an invalid port or a relative token path; nothing was forwarded.")
    return {"remote_host": address, "remote_port": port, "remote_token_path": token_path,
            "transport_uid": transport_uid, "engine_owner_uid": owner_uid,
            "remote_home": seen["remote_home"] if seen["remote_home"].startswith("/") else "",
            "login": seen["login"][:200], "node": seen["node"][:200], "host_key": host["host_key"],
            "principal": principal(host["host_key"], transport_uid)}


def _token(host: dict, token_path: str, step: float = 0) -> str:
    from ouroboros.runtime_limits import REMOTE_ENGINE_SSH_COMMAND_SEC

    answer = run_ssh(host, f"cat {shlex.quote(token_path)}", timeout_sec=step or REMOTE_ENGINE_SSH_COMMAND_SEC,
                     what=f"Reading the engine token on {host['name']}")
    token = answer.stdout.decode("utf-8", "replace").strip()
    if not token or any(ch.isspace() for ch in token):
        raise _unavailable("remote_engine_token_unreadable", f"The engine token on {host['name']} is empty or "
                           "malformed; nothing was forwarded.")
    return token


def _write_private(path: pathlib.Path, data: bytes) -> None:
    """Replace ``path`` with ``data`` readable by this user only (the token, like the owned daemon's)."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    os.replace(temporary, path)


def published(name: str, root: Any = None) -> Optional[dict]:
    """The installation's (or ``root``'s) published tunnel facts for ``name`` (no token), or ``None``: no remote contact."""
    from ouroboros.utils import read_json_dict

    return read_json_dict(_tunnel_dir(name, root) / "control-api.json")


def _matches(published: Optional[dict], row: dict) -> bool:
    return bool(published) and all(published.get(key) == row[key] for key in ("ssh_host", "engine_home")) and bool(
        published.get("store"))


def _unpublish(name: str, root: Any = None, *, generation: Optional[dict] = None) -> bool:
    """Under attach.lock, confirm all named files absent; keep the descriptor for retry on partial failure."""
    folder = _tunnel_dir(name, root)
    current = published(name, root) if generation is None else generation
    files = owned_files(current or {}, folder)
    for path in dict.fromkeys((folder / "token", *reversed(files), folder / "control-api.json")):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            log.warning("Remote engine tunnel file %s could not be removed", path, exc_info=True)
            return False
    return True


def _stop_tunnel(name: str, *, timeout_sec: float = 3.0, root: Any = None,
                 expected_entries: Optional[List[Dict[str, Any]]] = None) -> Dict[str, List[Any]]:
    """Stop ``name``'s forward by its measured identity (``process_custody``; the engine is untouched), only the
    ledger entries a caller read when it names them: ``{"stopped": [pid], "unconfirmed": [why]}``, plus what custody
    still holds read strictly (``pending_process_stops``, as the owned daemon's stop does): an unreadable ledger, a
    live row or a named entry not stopped is unconfirmed, never "nothing was running"."""
    from ouroboros import config
    from ouroboros.process_custody import pending_process_stops, stop_ledgered_processes

    root, purposes, unconfirmed = pathlib.Path(config.DATA_DIR if root is None else root), {tunnel_purpose(name)}, []
    try:
        stopped = stop_ledgered_processes(root, purposes, timeout_sec=timeout_sec, unconfirmed=unconfirmed,
                                          **({} if expected_entries is None else {"expected_entries": expected_entries}))
    except Exception as exc:
        log.warning("Stopping the remote engine tunnel %s failed", name, exc_info=True)
        return {"stopped": [], "unconfirmed": [f"the stop could not be carried out ({type(exc).__name__})"]}
    with _LOCK:  # our own child only when its very pid was stopped: a newer generation's stays held
        held = _HELD.pop(name, None) if name in _HELD and _HELD[name].pid in stopped else None
    if held is not None:
        try:
            held.wait(timeout=max(0.0, min(timeout_sec, 2.0)))  # reap our own child; another process's is init's
        except Exception:
            pass
    if expected_entries is None:  # a captured stop reports only its own rows, not a more recent forward
        try:
            unconfirmed += [why for why in pending_process_stops(root, purposes) if why not in unconfirmed]
        except Exception as exc:
            unconfirmed.append(f"what process custody still holds could not be read ({type(exc).__name__})")
    unconfirmed += [f"process {pid} stays in custody: its stop is not confirmed" for pid in (
        int(entry.get("pid") or 0) for entry in expected_entries or ()) if pid not in stopped
        and not any(f"process {pid} " in why for why in unconfirmed)]
    return {"stopped": list(stopped), "unconfirmed": list(unconfirmed)}


def _stop_refusal(name: str, outcome: Dict[str, List[Any]], *, reason: str) -> Optional[ClaudexorUnavailable]:
    """``None`` for a confirmed stop; else noted, and the typed refusal to open another forward beside this one."""
    detail = "; ".join(str(why) for why in outcome["unconfirmed"])[:600]
    if not detail:
        return None
    _note(name, "stop_unconfirmed", reason=reason, message=detail)
    return _unavailable("remote_engine_stop_unconfirmed", f"Its tunnel to {name} is not confirmed stopped ({detail}): "
                        "it stays in custody with its descriptor and no second one was opened; Disconnect it again.")


def _open_tunnel(row: dict, require_attach: Callable[[], None]) -> dict:
    """Attach: hold one supervised OpenSSH session (``remote_ssh``; daemon scope: it survives this process, not the
    owner's Disconnect or Panic), read through it whom it reached and the running engine's descriptor and token, ask it
    for the API's forward, publish the private loopback descriptor and prove the engine's store through it."""
    from ouroboros import config
    from ouroboros.process_custody import spawn_supervised
    from ouroboros.runtime_limits import REMOTE_ENGINE_FORWARD_READY_SEC, REMOTE_ENGINE_SSH_COMMAND_SEC
    from ouroboros.utils import atomic_write_json, utc_now_iso

    name, folder = row["name"], _tunnel_dir(row["name"])
    host, session_log = {**row, "control_path": control_path(folder.parent)}, folder / "session.log"
    require_attach()
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    session_log.unlink(missing_ok=True)  # ``-E`` appends: what is read below is this session's own log
    argv = [_ssh_executable(), *_SSH_OPTIONS, *master_options(host["control_path"], str(session_log)), row["ssh_host"]]
    # An ordinary member of the installation's process scope (it inherits the marker): Panic's census ends it with
    # every other local process, never after a network step. A stop Panic could not deliver through it is owed and
    # delivered at the next start (``remote_stops``).
    with open(folder / "ssh.log", "ab") as diagnostics:
        start = diagnostics.tell()
        require_attach()
        proc = spawn_supervised(argv, drive_root=pathlib.Path(config.DATA_DIR), purpose=tunnel_purpose(name),
                                scope="daemon", stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=diagnostics)
    with _LOCK:
        _HELD[name] = proc
    deadline = time.monotonic() + REMOTE_ENGINE_FORWARD_READY_SEC
    try:
        while time.monotonic() < deadline and proc.poll() is None:  # its socket appears once OpenSSH authenticated
            if os.path.exists(host["control_path"]) and master_pid(run_tracked(
                    control_argv(host, "check"), timeout_sec=REMOTE_ENGINE_SSH_COMMAND_SEC, check=False,
                    what=f"Checking the SSH session to {name}").stderr) == proc.pid:
                break
            time.sleep(0.1)
        else:
            failure = ssh_failure(255, logged(folder / "ssh.log", start) + logged(session_log),
                                  f"Opening the SSH session to {name}")
            if failure.code != "remote_ssh_failed":  # a host key or sign-in refusal keeps its own remedy
                raise failure
            raise _unavailable("remote_ssh_failed" if proc.poll() is not None else "remote_ssh_session_unproven",
                               f"{failure} Reaching {name} needs an OpenSSH that holds ControlMaster in the "
                               "foreground (ForkAfterAuthentication=no) and answers -O check on its own socket; "
                               "none was proven, so nothing was sent.")
        host["host_key"] = observed_host_key(logged(session_log, size=1 << 16).decode("utf-8", "replace"), name)
        facts = _descriptor(host)
        token = _token(host, facts["remote_token_path"])
        local, address = _free_port(), facts["remote_host"]
        target = f"[{address}]" if ":" in address else address
        require_attach()
        run_tracked(control_argv(host, "forward", "-L", f"127.0.0.1:{local}:{target}:{facts['remote_port']}"),
                    timeout_sec=REMOTE_ENGINE_SSH_COMMAND_SEC, what=f"Opening the forward to {name}")
        require_attach()
    except ClaudexorUnavailable as exc:  # a session that never served may still run: say so, never "failed and gone"
        if refusal := _stop_refusal(name, _stop_tunnel(name), reason="forward_not_ready"):
            raise refusal from exc
        pathlib.Path(host["control_path"]).unlink(missing_ok=True)
        raise
    _write_private(folder / "token", token.encode("utf-8"))
    published = {"host": "127.0.0.1", "port": local, "tokenPath": str(folder / "token"), "connection": name,
                 "ssh_host": row["ssh_host"], "engine_home": row["engine_home"], "pid": proc.pid,
                 "control_path": host["control_path"], "connected_at": utc_now_iso(),
                 **{k: v for k, v in facts.items() if k != "remote_token_path"}}
    atomic_write_json(folder / "control-api.json", published)
    try:
        client = RemoteEngineGateway(published)
        try:
            client.handshake()
        finally:
            client.close()
        if not client._store_identity:
            raise bound_store_refusal("remote_engine_identity_unproven", f"The engine on {name} did not prove its "
                                      "store identity, so its answers could not be told apart from another engine's.",
                                      remote_ref(published))
    except ClaudexorUnavailable as exc:  # unconfirmed: its descriptor stays as the evidence of what may still run
        if refusal := _stop_refusal(name, _stop_tunnel(name), reason="handshake_failed"):
            raise refusal from exc
        _unpublish(name)
        if exc.code == "daemon_unreachable":
            raise with_target(_unavailable("remote_engine_not_running", f"The engine at {row['engine_home']} on "
                                           f"{name} does not answer through the forward; Ouroboros only attaches to "
                                           "a running engine and never starts or restarts one."), facts) from exc
        raise
    published.update(store=client._store_identity, engine_version=client.engine_version,
                     engine_build_sha=client.engine_build_sha)
    atomic_write_json(folder / "control-api.json", published)
    return published


def _alive(published: dict) -> bool:
    """Whether the forward ``published`` names is still the installation's own: the published pid is a live custody
    row of its connection's tunnel purpose, proven by its birth (``process_custody``). No socket is
    opened, so a status read touches no host, and a port another local process took after the forward died is never
    mistaken for the tunnel (its next handshake would hand that process the engine's token). The process that spawned
    it answers from its own child, whose pid no other process can hold until it is reaped: no measurement is needed."""
    from ouroboros import config
    from ouroboros.process_custody import process_fingerprint_matches, process_stop_snapshot

    with _LOCK:
        held = _HELD.get(str(published.get("connection") or ""))
    try:
        pid = int(published.get("pid") or 0)
        if held is not None and held.pid == pid:
            return held.poll() is None
        rows = process_stop_snapshot(pathlib.Path(config.DATA_DIR), {tunnel_purpose(str(published.get("connection")))})
    except (OSError, ValueError):  # an unreadable ledger proves no tunnel
        return False
    return pid > 0 and any(row["pid"] == pid and process_fingerprint_matches(row, require_measured=True) for row in rows)


def tunnel(name: str, *, new_work: bool = True, settings: Optional[Mapping[str, Any]] = None,
           attach: bool | Callable[[], bool] = True) -> dict:
    """The installation's live tunnel facts for ``name`` (no token), attaching once under the connection's lock
    when none answers (never with ``attach=False``: a terminal path spawns nothing); a re-pointed row (another
    destination or engine home) replaces the old tunnel."""
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.runtime_limits import REMOTE_ENGINE_SSH_COMMAND_SEC

    row = engine_connection(name, settings, new_work=new_work)
    current = published(name)
    if _matches(current, row) and _alive(current) and current.get("principal"):  # older tunnels are replaced
        return current

    def require_attach() -> None:
        if not attachment_allowed(attach):
            raise _unavailable("remote_engine_offline", f"No tunnel to {name} is open, and this path opens none.")

    require_attach()
    folder = _tunnel_dir(name)
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    held = acquire_exclusive_file_lock(folder / "attach.lock", timeout_sec=REMOTE_ENGINE_SSH_COMMAND_SEC * 4,
                                       stale_sec=REMOTE_ENGINE_SSH_COMMAND_SEC * 8, recover_released=True)
    if held is None:
        raise _unavailable("remote_engine_busy", f"Another attach to {name} is still in progress; try again shortly.")
    try:
        current = published(name)
        if _matches(current, row) and _alive(current) and current.get("principal"):
            return current
        require_attach()  # the wait and the publication/custody reads may have outlived the sweep
        if refusal := _stop_refusal(name, _stop_tunnel(name), reason="reattach"):  # the earlier forward goes first
            raise refusal
        _unpublish(name)
        require_attach()  # a confirmed stop is retired; starting the replacement is a new effect
        _note(name, "connecting")
        try:
            current = _open_tunnel(row, require_attach)
        except ClaudexorUnavailable as exc:
            if exc.code != "remote_engine_stop_unconfirmed":  # that one was noted as what it is
                _note(name, "needs_interaction" if exc.code in {"remote_ssh_needs_interaction",
                                                                "remote_ssh_host_key_unverified"} else "failed",
                      code=exc.code, message=str(exc)[:600])
            raise
        _note(name, "connected", engine_version=current.get("engine_version", ""), store=current.get("store", ""))
        return current
    finally:
        release_exclusive_file_lock(folder / "attach.lock", held)


def retire(name: str, *, reason: str = "disconnected") -> Optional[bool]:
    """Stop only the local forward. True: stopped; False: none ran; None: unconfirmed or an attach is in progress.
    The stop result makes no claim about file cleanup."""
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.runtime_limits import REMOTE_ENGINE_SSH_COMMAND_SEC

    lock = _tunnel_dir(name) / "attach.lock"
    held = acquire_exclusive_file_lock(lock, timeout_sec=0, stale_sec=REMOTE_ENGINE_SSH_COMMAND_SEC * 8, recover_released=True)
    if held is None:
        return None
    try:
        outcome = _stop_tunnel(name)
        if _stop_refusal(name, outcome, reason=reason) is not None:
            return None
        _unpublish(name)
        _note(name, "offline", reason=reason)
        return bool(outcome["stopped"])
    finally:
        release_exclusive_file_lock(lock, held)


def panic_close(names: Optional[List[str]] = None) -> Dict[str, Any]:
    """Panic's local step for this installation's forwards (``names``, else every one its process ledger records and
    every publication it knows; never Settings), through ``remote_stops.close_forwards``, the one path Panic and its
    boot take. What a stop could not confirm is returned and noted, never called closed; its custody row stays."""
    from ouroboros import config
    from ouroboros.remote_stops import close_forwards

    return close_forwards(config.DATA_DIR, names=names)


def status(settings: Optional[Mapping[str, Any]] = None, *, ledger: Optional[Dict[str, bool]] = None) -> List[dict]:
    """Every configured connection with its last observation (an unconfirmed stop stays so until a confirmed stop
    or a noted reconnect) and the stops Emergency Stop owes (``owed_stops``, ``null``: unreadable), then each removed
    connection still owed one (``removed``: no tunnel and no delivery until a row names it again); no host contact.
    ``ledger`` (a dict) is told whether the stop ledger was read (``read``): an unread one lists no removed connection,
    which is unknown, never "none owed"."""
    from ouroboros import config
    from ouroboros.remote_stops import owed_stop_counts

    try:
        owed: Optional[Dict[str, Dict[str, int]]] = owed_stop_counts(config.DATA_DIR)
    except Exception:
        log.warning("Owed remote stops could not be read for the engine status", exc_info=True)
        owed = None
    if ledger is not None:
        ledger["read"] = owed is not None
    out = []
    for row in engine_connection_rows(settings):
        resolved = _resolved(row)
        with _LOCK:
            observed = dict(_STATUS.get(resolved["name"]) or {})
        current = published(resolved["name"])
        if _matches(current, resolved) and _alive(current) and observed.get("state") != "stop_unconfirmed":
            observed = {"state": "connected", **{k: current.get(k) for k in (
                "engine_version", "store", "connected_at", "transport_uid", "engine_owner_uid")}}
            fit = _FIT.get(resolved["name"])  # the last Check's verdict, only for the engine this tunnel proves now
            observed["sessions"] = fit[2] if fit and fit[:2] == (str(current.get("store") or ""), str(
                current.get("engine_version") or "")) else "unchecked"
        elif observed.get("state") in (None, "connected"):
            observed = {**observed, "state": "offline" if observed else "unknown"}
        out.append({**resolved, "observation": observed,
                    "owed_stops": None if owed is None else owed.get(resolved["name"], {"runs": 0, "starts": 0})})
    named = {row["name"] for row in out}
    return out + [{"name": name, "label": name, "ssh_host": "", "engine_home": "", "remote_root": "", "workspaces": [],
                   "enabled": False, "observation": {"state": "removed"}, "owed_stops": counts, "removed": True}
                  for name, counts in sorted((owed or {}).items()) if name not in named]


def check(name: str, *, settings: Optional[Mapping[str, Any]] = None) -> dict:
    """The owner's Check: prove the engine through the live tunnel, attaching only when none answers, and read what
    it serves; failures are facts. A live tunnel and the work on it are left as they are (Disconnect is separate)."""
    from ouroboros.remote_deadline import settled_problem

    try:
        client = gateway(name, new_work=False, settings=settings)
        try:
            harnesses = client.harnesses()
            sources = client.list_model_sources()
            problem = settled_problem(client)  # an engine just started is looked at once more before "not Linux"
        finally:
            client.close()
    except ClaudexorUnavailable as exc:
        # Whom its session reached, for an empty server (Install is a separate explicit press).
        return {"name": name, "ok": False, "code": exc.code, "message": str(exc)[:600],
                **({"target": getattr(exc, "target", None) or session_target({})}
                   if exc.code == "remote_engine_not_running" else {})}
    facts = client.tunnel
    clock = getattr(client, "deadline_clock", None)
    fit = getattr(client, "deadline_capable", False) and not problem[0] and \
        facts.get("transport_uid") == facts.get("engine_owner_uid")
    with _LOCK:
        _FIT[name] = (str(facts.get("store") or ""), str(facts.get("engine_version") or ""),
                      "fit" if fit else "refused")
    return {"name": name, "ok": True, "engine_version": facts.get("engine_version", ""), "store": facts.get("store", ""),
            # Whether it can take remote sessions at all (``remote_deadline``): its deadline and stop grace.
            "deadline": bool(getattr(client, "deadline_capable", False)),
            **dict(zip(("deadline_code", "deadline_message"), problem)),
            "stop_grace_sec": int(clock.grace) if clock is not None and getattr(client, "deadline_capable", False)
            else None,
            "deadline_boundary": getattr(client, "deadline_boundary", ""),  # what stops there at a deadline
            "user_mismatch": facts.get("transport_uid") != facts.get("engine_owner_uid"),
            "target": session_target(facts),  # the recipient the trust step names: whom this session reached
            "harnesses": sorted(str(row.get("id") or "") for row in harnesses if isinstance(row, dict)),
            "model_sources": sorted(str(row.get("id") or "") for row in (sources.get("sources") or [])
                                    if isinstance(row, dict))}


# --- the gateway -------------------------------------------------------------------------------------------

def default_remote_root(published: Mapping[str, Any]) -> str:
    """Where a computer added with its host alone keeps session copies: ``ouroboros-runs`` in the SSH user's home, as
    the tunnel read it (absolute: the engine reads it); '' while unknown, which refuses staging."""
    home = str(published.get("remote_home") or "")
    return f"{home.rstrip('/')}/{DEFAULT_REMOTE_FOLDER}" if home.startswith("/") else ""


def remote_ref(published: Mapping[str, Any]) -> dict:
    """The binding a record keeps: the connection, its SSH address and engine home, the proven store, the SSH
    session's principal (``remote_ssh``) and the root."""
    return {"kind": REMOTE_ENGINE, "connection": str(published.get("connection") or ""),
            "ssh_host": str(published.get("ssh_host") or ""), "engine_home": str(published.get("engine_home") or ""),
            "store": str(published.get("store") or ""), "principal": str(published.get("principal") or ""),
            "remote_root": str(published.get("remote_root") or "")}


class RemoteEngineGateway(FactMirror, ClaudexorGateway):
    """The Claudexor transport to one remote engine through the installation's published tunnel.

    The endpoint is the private loopback descriptor of the generation ``published`` names
    (``remote_ssh.bound_endpoint``), so store identity holds only while that tunnel is the one published. A run detail's
    ``runDir`` is a path on the host and moves to ``remoteRunDir``. A start's local roots are staged on the host and
    the request names their copies (``remote_workspace.staged_request``): nothing local is registered or granted."""

    stages_workspace = True

    def __init__(self, published: Mapping[str, Any]):
        self.tunnel = dict(published)
        super().__init__(bound_endpoint(self.tunnel))
        self.engine_ref: Optional[dict] = None
        self.deadline_capable, self.deadline_clock, self.last_date = False, None, ""
        # Opt in to the engine's capabilities (its handshake then lists them), and keep each answer's Date: the
        # server clock before any deadline snapshot gives ``serverNow`` (``remote_deadline.measure``).
        self._client.headers["X-Claudexor-Capabilities"] = "1"
        self._client.event_hooks.setdefault("response", []).append(
            lambda response: setattr(self, "last_date", response.headers.get("date", "")))

    def handshake(self, *, timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        # Whether this engine keeps a remote session's deadline, and its clock (``remote_deadline``).
        from ouroboros.remote_deadline import boundary, declares, measure, stop_grace

        sent = time.time()
        body = super().handshake(timeout_sec=timeout_sec)
        answer = body if isinstance(body, dict) else {}
        self.deadline_capable = declares(answer)
        self.deadline_boundary = boundary(answer) if self.deadline_capable else ""
        self.deadline_capabilities = answer.get("capabilities")  # absent: an engine before the opt-in
        self.deadline_clock = measure(answer, sent, time.time(), grace=float(stop_grace(answer) or 0),
                                      date_header=getattr(self, "last_date", ""))
        recorded = str(self.tunnel.get("store") or "")
        if recorded and self._store_identity != recorded:
            raise bound_store_refusal("remote_engine_changed", f"The engine behind {self.tunnel['connection']} now "
                                      "serves another store than its tunnel proved; nothing was done.", remote_ref(self.tunnel))
        self.engine_ref = remote_ref(self.tunnel) if recorded else None
        return body

    def get_run(self, run_id: str, *, timeout_sec: Optional[float] = None,
                timeline_facts: bool = False) -> Dict[str, Any]:
        """Read status, listing and facts with one transport budget when given. The host's path moves to
        ``remoteRunDir``. Only a complete snapshot from THIS read is exposed as local ``runDir``; no stale substitute.
        A bounded terminal returns before fact files; its ordinary collector records the end and reads them."""
        deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
        detail = super().get_run(run_id, timeout_sec=time_left(deadline), timeline_facts=timeline_facts)
        from ouroboros.delegate_custody import names_another_run

        if names_another_run(detail, run_id):
            raise _unavailable("remote_run_mismatch", "The engine answered with another run's detail; nothing of it was kept.")
        summary = detail.get("summary")
        if isinstance(summary, dict) and deadline is None:
            from ouroboros.remote_deadline import note_run_end

            note_run_end(run_id, summary, engine_ref=self.engine_ref)  # its end, and whether it had begun, on its card
        if isinstance(summary, dict) and "runDir" in summary:
            moved = {**{k: v for k, v in summary.items() if k != "runDir"}, "remoteRunDir": summary["runDir"]}
            from ouroboros.delegate_custody import TERMINAL_STATES
            from ouroboros.delegate_custody_usage import run_names

            state = str(summary.get("state") or "")
            folder, facts = ((None, {"state": "deferred"}) if deadline is not None and state in TERMINAL_STATES
                             else self.mirror_run_facts(run_id, state, str(summary["runDir"] or ""), deadline=deadline,
                                                        names=run_names(detail)))
            detail["summary"] = {**moved, **({"runDir": str(folder)} if folder is not None else {}),
                                 "remoteArtifacts": facts}
        return detail

    def serves(self, method: str, path: str) -> bool:
        """Whether this engine's implemented-route catalog names ``method path`` (``GET /v2/operations``)."""
        return any(str(row.get("method") or "").upper() == method and row.get("path") == path
                   for row in self.operations())

    def task_group_members(self, group_id: str, *, expected_store: Any = "") -> Tuple[List[str], Dict[str, Any]]:
        """``(identities, facts)`` of the task group ``group_id`` as this engine's store lists it now: each member's
        run id, or its job id while it is queued without one (the engine's run routes answer either), and in
        ``facts`` the run each listed job is bound to (``job_runs``: one member, two names), how many members named
        neither and whether the read stopped at its page bound. The engine lists
        its currently served generations only: an empty or partial answer is never proof that nothing started. It
        refuses another store (``expectedStoreId``) rather than answer for it."""
        from urllib.parse import quote, urlencode

        found, pairs, nameless, cursor, complete = [], {}, 0, "", False
        for _page in range(50):
            query = {"limit": 200, **({"expectedStoreId": str(expected_store)} if expected_store else {}),
                     **({"cursor": cursor} if cursor else {})}
            body = self._request("GET", f"/v2/task-groups/{quote(str(group_id), safe='')}/runs?{urlencode(query)}")
            body = body if isinstance(body, dict) else {}
            if expected_store and str(body.get("storeId") or "") != str(expected_store):
                raise _unavailable("remote_engine_changed", "The task group answer came from another store than the "
                                   "one this start recorded; it speaks for nothing here.")
            for row in body.get("members") or []:
                row = row if isinstance(row, dict) else {}
                run, job = str(row.get("runId") or ""), str(row.get("jobId") or "")
                if run or job:
                    found.append(run or job)
                    if run and job and run != job:  # a job named before its run was bound is found by that run
                        pairs[job] = run
                else:
                    nameless += 1
            cursor = str(body.get("nextCursor") or "")
            if not body.get("hasMore") or not cursor:
                complete = True
                break
        facts = {**({"job_runs": pairs} if pairs else {}),
                 **({"members_without_identity": nameless} if nameless else {}),
                 **({} if complete else {"read_bound_reached": True})}
        return list(dict.fromkeys(found)), facts

    def list_runs(self, *, pages: int = 1) -> List[Dict[str, Any]]:
        """Newest-first run summaries (``GET /v2/runs``), at most ``pages`` pages of 200."""
        from urllib.parse import urlencode

        found, cursor = [], ""
        for _page in range(max(1, pages)):
            body = self._request("GET", "/v2/runs?" + urlencode({"limit": 200, **({"cursor": cursor} if cursor else {})}))
            body = body if isinstance(body, dict) else {}
            found += [row for row in body.get("runs") or [] if isinstance(row, dict)]
            cursor = str(body.get("nextCursor") or "")
            if not cursor:
                break
        return found

    def admit_new(self, *, fresh: bool = False, settings: Optional[Mapping[str, Any]] = None) -> dict:
        """Check the recipient; at egress read Settings outside any pinned route view."""
        from ouroboros.remote_session_policy import live_session_settings

        return admit_new_work(str(self.tunnel.get("connection") or ""), str(self._store_identity or ""),
                              str(self.tunnel.get("principal") or ""), consent=getattr(self, "consent", ("", "")),
                              settings=live_session_settings()[0] if fresh else settings)

    def start_run(self, request: Dict[str, Any], *, idempotency_key: str = "", recovering: bool = False,
                  before_post=None, posting=None, prepared_transfer=None, author_check=None, bound_at=None) -> Dict[str, Any]:
        """Stage once, measure the outgoing body, then hand off; retire a new copy only on proven non-start.
        ``bound_at`` (epoch seconds): an absolute end the caller measured before admission, never part of the body."""
        from ouroboros import remote_deadline
        from ouroboros.delegate_engine_claims import before_create
        from ouroboros.delegate_registration_policy import prepare_remote_scope_trust
        from ouroboros.gateways.claudexor_start_claims import routed
        from ouroboros.owner_pause import OwnerPauseRefused
        from ouroboros.remote_workspace import remove_unstarted_folder

        claimed = routed(idempotency_key) is not None
        staged: Dict[str, Any] = {}
        phase = ""
        try:
            indexed = remote_deadline.check_start(self, idempotency_key, recovering=recovering)
            self.admit_new(fresh=True)  # Before staging, even for continuations and reviewers.
            remote_deadline.start_deadline(self, request, idempotency_key, bound_at=bound_at)
            self._record_phase(idempotency_key, "staging")
            phase = "staging"
            staged = self._prepare_start(request, idempotency_key, prepared_transfer=prepared_transfer)
            if staged.get("access") == "full":
                self.admit_new(fresh=True)  # Preparing the mapped scope may itself write trust there.
                prepare_remote_scope_trust(self, super().ensure_full_access, staged, idempotency_key)
            if before_post is not None:
                before_post()  # staging can outlive the replay's first authority check
            if claimed:
                self.admit_new(fresh=True)  # while custody can still close an unissued claim
                staged["deadline"] = remote_deadline.note_posting(self, idempotency_key, author_check=author_check)
            self._record_phase(idempotency_key, "posting", **({"expected_phase": "staging"} if indexed else {}))
            phase = "posting"
            if not claimed:
                staged["deadline"] = remote_deadline.note_posting(
                    self, idempotency_key, admit=self.admit_new, author_check=author_check)
            before_create(idempotency_key, lambda: self._claim_create_admitted(
                idempotency_key, staged["deadline"]["at"], before_post))
            body = {key: value for key, value in staged.items() if not str(key).startswith("_")}
            if posting is not None:
                try:
                    posting(body)
                except (TypeError, ValueError):
                    log.warning("Remote start %s: its JSON body size was not measured", idempotency_key)
            phase = "send"
            handle = super().start_run(body, idempotency_key=idempotency_key)
        except Exception as exc:
            staged_note = (" A workspace copy or selected inputs had already been staged on the remote computer."
                           if staged.get("_staged_folder") else "")
            if create_error := getattr(exc, "claim_create_error", None):
                unknown = ClaudexorUnavailable(create_error.code, "A run-creation request was attempted; "
                                               f"its outcome is unconfirmed.{staged_note}", status_code=create_error.status_code)
                unknown.engine_claim, unknown.claim_create_error = "unknown", create_error
                raise unknown from exc  # a refused recheck (Pause included) cannot decide the earlier create
            if not isinstance(exc, (ClaudexorUnavailable, OwnerPauseRefused)):
                raise
            if phase and isinstance(exc, ClaudexorUnavailable) and (phase != "send" or isinstance(exc, _AdmissionRefusal)):
                exc.args = (f"{getattr(exc, 'admission_reason', exc)} This call did not send a run-creation request.",)
            if claimed and not getattr(exc, "engine_claim", ""):
                closed = (phase == "staging" and not recovering and self._close_claimed_staging(
                    idempotency_key, exc if isinstance(exc, ClaudexorUnavailable)
                    and not remote_deadline.accepted_job(exc)[0] else None))
                exc.engine_claim = "unsent" if closed else "unknown"
            if not claimed and isinstance(exc, ClaudexorUnavailable):
                if phase == "send":
                    remote_deadline.start_refusal(idempotency_key, exc, store=str(self._store_identity or ""),
                                                  engine_ref=self.engine_ref, at=staged["deadline"].get("at"))
                elif exc.code != "remote_start_not_replayed" and not remote_deadline.accepted_job(exc)[0]:
                    exc.unsent = remote_deadline.note_unsent(self, idempotency_key, exc)
                    if not exc.unsent:
                        exc.args = (f"{exc} The invocation's permission could not be closed.",)
            if staged_note:
                exc.args = (f"{exc}{staged_note}",)
            if claimed or not isinstance(exc, ClaudexorUnavailable):
                raise
            if staged and remote_deadline.start_proven_unrun(exc) and (removed := remove_unstarted_folder(self.tunnel, staged)):
                exc.args = (f"{exc}{removed}",)
            raise
        if isinstance(handle, dict):
            if "runDir" in handle:
                handle = {**{k: v for k, v in handle.items() if k != "runDir"}, "remoteRunDir": handle["runDir"]}
            run_id = str(handle.get("runId") or handle.get("jobId") or "")
            if run_id and not isinstance(handle.get("deadline"), dict) and (snapshot := remote_deadline.read_after_start(self, run_id)):
                handle = {**handle, "deadline": snapshot}
            try:
                remote_deadline.note_started(idempotency_key, handle, clock=self.deadline_clock,
                                             sent=staged.get("_sent"))
            except remote_deadline.RecordUnwritten:  # the start stands; unbound here, its own deadline stops it
                log.warning("Remote start %s: its permission could not record its run", idempotency_key, exc_info=True)
        return handle

    def _close_claimed_staging(self, key: str, error: Optional[ClaudexorUnavailable]) -> bool:
        """The staged source can withdraw before issue. Close only the still-open staging and empty claim together."""
        from ouroboros import config, delegate_custody, store
        from ouroboros.delegate_invocation import CLAIM_SENDER
        from ouroboros.remote_retirement import RUNLESS_DUTIES, RUNLESS_SENDER_RETURNED
        from ouroboros.remote_stops import resolve_unsent_start
        from ouroboros.review_operation import controller_identity

        root = getattr(self, "custody_root", None) or config.DATA_DIR
        try:
            if ((record := delegate_custody.invocation_record(root, key)) and error is not None
                    and error.code != "remote_start_not_replayed" and resolve_unsent_start(
                    root, {**record, "invocation_id": key}, basis="this sender returned before posting the claimed start",
                    error=error)["action"] == "invocation_closed_unsent"):
                return True
            # An offline Stop may have won while the upload was inside this call. The duty can now retain our return
            # under that exact closure; the reducer checks its slot, source and sender without reopening the start.
            with store.open_store(root, write=False) as txn:
                duty = txn.get_row(RUNLESS_DUTIES, key)
            if duty and record:
                delegate_custody.emit(root, delegate_custody.RECONCILED, {"invocation_id": key,
                    "task_id": record["task_id"], "action": RUNLESS_SENDER_RETURNED,
                    "closure_event_id": duty["closure_event_id"], CLAIM_SENDER: controller_identity()})
        except (OSError, TypeError, ValueError, KeyError, RuntimeError):
            log.warning("Remote staging refusal %s could not close custody", key, exc_info=True)
        return False

    def _claim_create_admitted(self, key: str, at: str, before_post=None) -> None:
        """Recheck recipient, replay authority, owner controls and the remote permit before claim egress."""
        from ouroboros import remote_deadline
        from ouroboros.model_wait import current_model_wait

        self.admit_new(fresh=True)
        if before_post is not None:
            before_post()
        owner = current_model_wait()
        permit = remote_deadline.read(key)
        if (not permit or not remote_deadline.bound_to(permit, self.engine_ref)
                or permit.get("state") != "unconfirmed" or permit.get("requested_at") != at
                or self.deadline_clock is None or (remote_deadline._epoch(at) or 0) <= time.time() + self.deadline_clock.offset
                or (owner and (owner.control_reason(strict_current=True) or owner.pre_dispatch_pause()))
                or remote_deadline.stop_wanted(permit)):
            raise _AdmissionRefusal("remote_start_stopped", "Its permit or local controls blocked claimed submission.")

    def cancel_run(self, run_id: str, *, reason: str = "", wait: bool = True) -> Dict[str, Any]:
        """A Stop of a remote run records local intent on this engine and store first (``note_stop_requested``;
        ``wait=False``, Panic's, waits for no writer), then the cancel goes there whatever
        those writes said. What they said rides the answer (``stopIntent``) and a refused or lost cancel alike
        (``stop_intent``): ``recorded`` and ``marked`` bar new renewals; an extension already sent may still land.
        ``no_permission`` and ``unrecorded[:why]`` claim nothing was kept."""
        from ouroboros import config, remote_deadline

        try:
            intent = remote_deadline.note_stop_requested(run_id, engine_ref=self.engine_ref, wait=wait,
                                                         root=getattr(self, "permission_root", None) or config.DATA_DIR)
        except Exception as exc:
            intent = f"unrecorded:{type(exc).__name__}"
        if intent not in ("recorded", "marked"):
            log.warning("The stop of remote run %s is not recorded here (%s); its cancel goes anyway", run_id, intent)
        try:
            receipt = super().cancel_run(run_id, reason=reason)
        except Exception as exc:
            exc.stop_intent = intent  # type: ignore[attr-defined]
            raise
        return {**receipt, "stopIntent": intent} if isinstance(receipt, dict) else receipt

    def _record_phase(self, invocation_id: str, phase: str, **expected: Any) -> None:
        """The invocation's local phase fact (``REMOTE_START_PHASE``) in the custody root its caller bound
        (``custody_root``; the installation's data root when unbound): ``staging`` before anything reaches the host,
        ``posting`` just before the POST. Both land in one root, so a start whose facts were written elsewhere reads
        as unknown there, never as unsent. A fact that did not land stops the start: nothing more is sent, and an
        unrecorded ``posting`` leaves it lookup-only (``expected``: the indexed staging it must still find)."""
        from ouroboros import config
        from ouroboros import delegate_custody as custody

        if not invocation_id:
            return  # an unkeyed start is refused by its staging (``remote_staging_unkeyed``)
        if not custody.emit(getattr(self, "custody_root", None) or config.DATA_DIR, custody.REMOTE_START_PHASE, {
                "run_id": "", "invocation_id": str(invocation_id), "phase": phase, **expected,
                "connection": str(self.tunnel.get("connection") or "")}):
            if phase == "posting":  # never unsent: its staging may have ended another way (``remote_phase_admits``)
                raise _unavailable("remote_start_not_replayed", "The record required to send this start could not be "
                                   "saved. Read the start's outcome on its engine.")
            raise _unavailable("remote_start_phase_unwritten", f"This remote start's {phase} fact could not be saved "
                               "here, so nothing more was sent.")

    def create_thread(self, *_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        """Not offered on a remote engine: a thread owns its project's address, which a staged copy cannot give it,
        and its turns cannot carry the task group a lost answer is looked for by. Plan turns and plan reviews refuse
        here, by name, before anything is sent."""
        raise _unavailable("remote_thread_unsupported", "Plan turns and other thread sessions are not available on a "
                           "remote engine yet; choose a local source for plan work. Nothing was sent.")

    start_thread_turn = create_thread

    def lookup_run(self, *_args: Any, **_kwargs: Any) -> Dict[str, Any]:
        """The engine's body lookup is never asked of a remote engine: it would send the body this computer recorded,
        while the engine accepted the copy staged on its host (other roots, an appended host path map, its
        ``taskGroupId``). A remote start's accepted-start read (``delegate_accepted.locate``) is its task group and run
        folder on its recorded store instead (``remote_stops.locate_started``); this refusal answers any direct ask."""
        raise ClaudexorUnavailable("remote_lookup_unsupported", "A remote engine's start is not looked up by the body "
                                   "this computer recorded; nothing was read or sent.", status_code=501)

    lookup_thread_turn = lookup_run

    def decide_run(self, run_id: str, request: Dict[str, Any], *, idempotency_key: str) -> Dict[str, Any]:
        """A remote run's own dispositions (``discard``, ``taken``) as on any engine; a ``rerun`` is refused here, by
        name: the engine replays no run that held a deadline (``409 run_deadline_replay_refused``), and new work is a
        new start with its own deadline."""
        if str((request or {}).get("action") or "") == "rerun":
            raise _unavailable("remote_rerun_unsupported", "A remote run is not rerun: it held a deadline there. Start "
                               "the work anew; a new start gets a new deadline. Nothing was sent.")
        return super().decide_run(run_id, request, idempotency_key=idempotency_key)

    def check_start_workspace(self, request: Dict[str, Any]) -> Tuple[str, bool]:
        """Validate start geometry without I/O; return (declared workspace, evidence-only folder copy)."""
        execution = request.get("execution") if isinstance(request.get("execution"), dict) else {}
        workspace = str((self.engine_ref or {}).get("workspace") or "")
        folder = execution.get("workspaceKind") == "directory"
        isolation = execution.get("isolation")
        evidence = folder and not workspace and request.get("_evidence_copy") is True and isolation == "envelope"
        if folder and not (evidence or workspace and isolation == "live"):
            raise _unavailable("remote_directory_unsupported", "Only a No-folder room's investigation runs on a remote "
                               "engine from a copy. This folder run (not a Git project) would leave its work, "
                               "a writer's Apply included, in the copy on that host. Choose a Git project or, for a "
                               "writer, one of the engine's declared remote workspaces; nothing was sent.")
        return workspace, evidence

    def _prepare_start(self, request: Dict[str, Any], idempotency_key: str, *, prepared_transfer=None) -> Dict[str, Any]:
        """Stage the request, adding task-group recovery only for one-shots: threads, delegated runs and ``kind`` cannot carry it."""
        from ouroboros.delegate_continuation import unreturned_predecessor
        from ouroboros.remote_directory import directory_request
        from ouroboros.remote_stops import TASK_GROUPS_ROUTE, task_group_id
        from ouroboros.remote_workspace import staged_request

        if request.get("_thread_id") or request.get("threadId"):
            self.create_thread()  # refuses by name
        workspace, evidence = self.check_start_workspace(request)
        if unreturned := unreturned_predecessor(getattr(self, "custody_root", None), request):
            raise _unavailable("continuation_remote_result_unread", unreturned)
        one_shot = not any(key in request for key in ("threadId", "delegatedFromRunId", "kind", "_thread_id"))
        grouped = bool(one_shot and idempotency_key and self.serves(*TASK_GROUPS_ROUTE))
        if not grouped and workspace:  # a staged copy is also found by its run folder; a workspace run is not
            raise _unavailable("remote_engine_too_old" if one_shot else "remote_workspace_thread_unsupported",
                               ("This remote engine cannot find a start again by its task group" if one_shot else
                                "A thread turn or delegated start cannot carry the task group a lost answer is "
                                "looked for by") + ", so a run in a remote workspace could not be stopped by "
                               "Emergency Stop if its answer were lost; nothing was started.")
        stage = directory_request if evidence else staged_request  # a folder copy is staged as plain files
        staged = (prepared_transfer() if prepared_transfer is not None else
                  stage(self, request, idempotency_key=str(idempotency_key or "")))
        if grouped:  # saved before the POST: an answer lost to Emergency Stop is looked for on this store, never re-sent
            staged["taskGroupId"] = task_group_id(str(idempotency_key))
        return staged

    def ensure_full_access(self, root: str, *, temporary: bool = False) -> Dict[str, Any]:
        """Deferred: ``start_run`` settles the trust of the run's own staged copy once it is prepared."""
        return {"repoRoot": str(root), "allowFullAccess": True, "deferred": "remote_staged_copy"}

    def register_project(self, root: str) -> str:
        raise _unavailable("remote_registration_unsupported", "A remote engine runs only staged copies or declared "
                           "remote workspaces; a local root is never registered there.")

    def project_registration(self, root: str) -> Tuple[str, Optional[bool]]:
        return self.register_project(root), None

    def find_project_id(self, root: str) -> str:
        return ""


def gateway(name: str, *, new_work: bool = True, timeout_sec: Optional[float] = None,
            settings: Optional[Mapping[str, Any]] = None, attach: bool | Callable[[], bool] = True) -> RemoteEngineGateway:
    """An authenticated gateway to the remote engine ``name`` (attaching when needed), its handshake done; an
    attaching caller first renews a forward its engine's restart rotated, within its time (``remote_ssh.handshaken``)."""
    row = engine_connection(name, settings, new_work=new_work)
    client = handshaken(row, tunnel(name, new_work=new_work, settings=settings, attach=attach), timeout_sec, attach)
    try:
        if client.engine_ref is None:
            raise _unavailable("remote_engine_identity_unproven", f"The engine on {name} did not prove its store.")
        if new_work:  # new work only for the store and SSH principal the owner trusted
            admit_new_work(name, str(client.store_identity or ""), str(client.tunnel["principal"]), settings=settings)
    except BaseException:
        client.close()
        raise
    return client


def bound_gateway(ref: Mapping[str, Any], *, timeout_sec: Optional[float] = None,
                  attach: bool | Callable[[], bool] = True) -> RemoteEngineGateway:
    """The gateway of the remote engine a record is bound to: the same connection AND its recorded SSH address,
    engine home, store and SSH principal (``remote_ssh``), each named by the record (``remote_deadline.proven_ref``)
    and compared whole (``execution_domain.engine_key``): nothing of today's row or trust stands in for what it lacks,
    and another connection or computer proving the same store is no substitute; a re-pointed row refuses."""
    from ouroboros.execution_domain import engine_key
    from ouroboros.remote_deadline import proven_ref

    name = str(ref.get("connection") or "")
    if not proven_ref(ref):
        raise _unavailable("remote_engine_unproven", "This work's record does not name its engine whole (connection, "
                           "SSH address, engine home, store and SSH principal), so no engine is asked about it: its "
                           "history stays readable here, and nothing was sent.")
    row = engine_connection(name, new_work=False)
    for key in ("ssh_host", "engine_home"):
        if row[key] != ref[key]:
            raise _unavailable("remote_engine_changed", f"The engine connection {name!r} now names another {key} than "
                               "the one this work was recorded on; the work is kept, not moved.")
    client = gateway(name, new_work=False, timeout_sec=timeout_sec, attach=attach)
    if refusal := principal_refusal(client.engine_ref, ref, name):
        client.close()
        raise refusal
    if client.store_identity != ref["store"] or engine_key(dict(client.engine_ref or {})) != engine_key(dict(ref)):
        client.close()
        raise bound_store_refusal("remote_engine_changed", f"The engine behind {name!r} serves another store than "
                                  "the one this work was recorded in; its answers speak only for that store, so "
                                  "nothing was done.", client.engine_ref or {})
    # A recorded staging root or remote workspace stays the run's, whatever the row says now.
    if kept := {key: str(ref[key]) for key in ("remote_root", "workspace") if ref.get(key)}:
        client.tunnel.update(kept)
        client.engine_ref = {**(client.engine_ref or {}), **kept}
    return client


# The capability marker: which remote bindings a body reads. A tree without it reads none. Changing the file (its
# kinds or their meaning) is a change of the contract between generations (docs/architecture §6).
CAPABILITY_MARKER = "ouroboros/remote_capability.json"
BINDING_KINDS = ("placement_default", "placement_agent", "remote_main", "remote_room_model", "remote_sessions")
# A tree without the marker is read by what it holds: one that parses ``claudexor@<name>::`` routes (the remote engines
# contribution before the marker) sends Main and a room's model there itself; one without it reads no remote binding.
_ROUTE_READER = "ouroboros/remote_engines.py"
_ROUTE_READS = frozenset({"remote_main", "remote_room_model"})
STOP_BUDGET_SEC = 6.0  # the whole stop step; the generation's end never waits longer
_HANDLED: set = set()


def capability_kinds(raw: Optional[bytes]) -> Optional[frozenset]:
    """The binding kinds a marker's bytes declare; ``None`` (no guarantee at all) for absent or unreadable bytes."""
    try:
        body = json.loads(raw.decode("utf-8")) if raw else None
    except (ValueError, UnicodeDecodeError):
        return None
    kinds = body.get("reads") if isinstance(body, dict) else None
    return frozenset(kind for kind in kinds if kind in BINDING_KINDS) if isinstance(kinds, list) else None


def target_kinds(repo_dir: Any, target_sha: str) -> Optional[frozenset]:
    """The binding kinds the tree at ``target_sha`` reads (``store_switch.target_file_bytes``, as the pin): its
    marker's, else what the tree holds (``_ROUTE_READER``: one projection, never "may" for a route it plainly serves);
    ``None`` only when the tree cannot be read or its marker is unreadable."""
    from ouroboros.store_switch import target_file_bytes

    if not target_sha:
        return None
    try:
        def holds(what: str) -> bool:
            return subprocess.run(["git", "cat-file", "-e", f"{target_sha}{what}"], cwd=str(repo_dir),
                                  capture_output=True).returncode == 0

        if not holds("^{commit}"):
            return None  # an unresolvable target is unread, never "reads nothing"
        if holds(f":{CAPABILITY_MARKER}"):  # its marker decides; one that cannot be read is no guarantee
            return capability_kinds(target_file_bytes(repo_dir, target_sha, CAPABILITY_MARKER))
        return _ROUTE_READS if holds(f":{_ROUTE_READER}") else frozenset()
    except Exception:
        log.warning("The capability of %s could not be read", target_sha, exc_info=True)
        return None


def next_generation_kinds() -> Tuple[str, Optional[frozenset]]:
    """Ordinary restart: the bound adoption's candidate, otherwise the landed commit, never a pending intent."""
    from ouroboros import body_adoption, config, launch_roots, store_switch

    if launch_roots.packaged_body(config.REPO_DIR):  # it restarts the files in its folder: the marker shipped there answers
        shipped = pathlib.Path(config.REPO_DIR) / CAPABILITY_MARKER
        return "package", capability_kinds(shipped.read_bytes() if shipped.is_file() else None)
    state, raw = body_adoption.candidate_file_state(config.DATA_DIR, CAPABILITY_MARKER)
    if state in ("changed", "unknown"):  # an unknown file carries no bytes: no guarantee
        return "adoption", capability_kinds(raw)
    head = store_switch.rev_parse(config.REPO_DIR, "HEAD")
    return ("adoption" if state == "untouched" else head or "checkout"), target_kinds(config.REPO_DIR, head)


def downgrade_report(next_reads: Optional[frozenset] = None, settings: Optional[Mapping[str, Any]] = None,
                     drive_root: Any = None, *, session_records: Optional[List[dict]] = None) -> Dict[str, Any]:
    """The one comparison of the bindings this installation uses with those the next body reads (``next_reads``;
    ``None``: no guarantee, every binding in use is named), as ``{"lines": [...], "kinds": [...], ...facts}``, from
    settings and local records only: a remote Main (every possible outcome of its next turn is named only when the next
    body cannot be read), rooms whose ordinary model is on another engine (they follow Main's model), placements
    (Settings and agents start on this Mac) and running remote sessions (stopped first, those allowed to finish counted).
    The dialogs before confirmation and the line in Main both come from here."""
    from ouroboros import config, remote_deadline, remote_placement
    from ouroboros.composer_cognition import ordinary_model_choice, project_model_choice
    from ouroboros.provider_models import claudexor_engine
    from ouroboros.route_choice import box_checked

    guaranteed = next_reads is not None
    missing = frozenset(BINDING_KINDS) - (next_reads or frozenset())
    settings = config.load_settings() if settings is None else settings
    root = pathlib.Path(drive_root if drive_root is not None else config.DATA_DIR)
    lines: List[str] = []
    used: List[str] = []
    main = str(settings.get("OUROBOROS_MODEL") or "")
    fallbacks = [item.strip() for item in str(settings.get("OUROBOROS_MODEL_FALLBACKS") or "").split(",")
                 if item.strip()]
    main_engine = claudexor_engine(main, use_local=box_checked(settings.get("USE_LOCAL_MAIN")))
    if main_engine and "remote_main" in missing:
        used.append("remote_main")
        refused = "is refused" if guaranteed else "may be refused"
        lines.append(f"Main runs on {main_engine} ({main}): its next turn {refused}"
                     + (f", or goes to its fallback models from Settings ({', '.join(fallbacks)})" if fallbacks else
                        " (no fallback models are set)")
                     + ("" if guaranteed else f", or still runs on {main_engine} if that version reads such a route "
                        "itself") + ", until you choose Main again.")
    try:
        from ouroboros import projects_registry
        projects = projects_registry._load(root, strict=True)["projects"]
    except Exception:
        projects = []
        if "remote_room_model" in missing:
            lines.append("The room list could not be confirmed. Which rooms may switch to Main's model is unknown.")
    rooms = [{"id": str(row.get("id")), "name": str(row.get("name") or row.get("id")), "model": choice["model"]}
             for row in projects if (choice := ordinary_model_choice(project_model_choice(row)))["kind"] == "model"
             and claudexor_engine(choice["model"], use_local=choice["use_local"])]
    if rooms and "remote_room_model" in missing:
        used.append("remote_room_model")
        lines.append(f"For their ordinary route, {len(rooms)} room(s) with a saved model on another computer "
                     f"({', '.join(r['name'] for r in rooms)}) {'will' if guaranteed else 'may'} "
                     f"follow Main's model ({main or 'unset'}).")
    off_mac = lambda name: name not in ("", remote_placement.LOCAL)  # noqa: E731
    agents = {agent: name for agent, name in remote_placement.subagent_computers(settings).items() if off_mac(name)}
    default = remote_placement.new_sessions_computer(settings)
    places = []
    if "placement_default" in missing and off_mac(default):
        used.append("placement_default")
        places.append(f"Settings: {default}")
    if "placement_agent" in missing and agents:
        used.append("placement_agent")
        places.append(f"agents: {', '.join(sorted(agents))}")
    if places:
        lines.append("New agent sessions placed on a computer (" + "; ".join(places) + ") start on this computer.")
    # A start whose POST left without a confirmed answer may be running there too, and so may a session whose
    # permission cannot be read here: each is counted, never forgotten (custody and the live permissions, never the
    # history).
    sessions = [remote_deadline.view(record) | {"run_id": str(record.get("run_id") or "")}
                for record in (remote_deadline.current_sessions(root) if session_records is None else session_records)
                if remote_deadline.maybe_running(record)] if "remote_sessions" in missing else []
    if sessions:
        used.append("remote_sessions")
        finishing = [view for view in sessions if view["policy"] == remote_deadline.POLICY_FINISH]
        ends = [remote_deadline.promised_end(view) for view in sessions]  # one unknown leaves the group's unknown
        latest = None if None in ends else max(ends)
        unconfirmed = sum(1 for view in sessions if not view["run_id"])
        lines.append(f"{len(sessions)} remote session(s) still running are asked to stop first"
                     + (f" ({unconfirmed} of them without a run id here, a start whose answer never came or a "
                        "permission that cannot be read: if it runs there its own deadline stops it)" if unconfirmed
                        else "")
                     + (f"; their engines stop them by {_clock(latest)} at the latest" if latest else
                        "; when the last of them stops is not confirmed")  # a finish time asked is no proven end
                     + (f"; {len(finishing)} of them were allowed to finish on their own" if finishing else "") + ".")
    return {"lines": lines, "kinds": used, "guaranteed": guaranteed, "main_engine": main_engine, "fallbacks": fallbacks, "rooms": rooms,
            "agents": agents, "new_sessions": default,
            "sessions": sessions}


def _clock(ts: Any) -> str:
    from ouroboros.consciousness_view import clock_at

    return clock_at(float(ts)) if ts else "?"


def stop_remote_sessions(root: Any = None, *, budget_sec: float = STOP_BUDGET_SEC,
                         session_records: Optional[List[dict]] = None) -> List[Dict[str, Any]]:
    """Ask every remote session that may still run (``remote_deadline.current_sessions``) to stop through its own
    engine, all at once and within ``budget_sec`` (the caller never waits longer); each outcome, one per session, is
    the engine's own verdict (``accepted: true`` alone is ``accepted``) or, unanswered, the latest time its deadline
    stops it, with the stop this Mac kept (``stop_intent``). Only a session whose record proves its
    engine, store and run is acted on, through an engine that proves the same (``bound_gateway``, ``bound_to``); any
    other is said and left (``not_sent``), nothing of today's settings standing in for what it lacks. Their
    permissions are marked owed first: nothing renews them."""
    from ouroboros import remote_deadline

    records = remote_deadline.current_sessions(root) if session_records is None else session_records
    sessions = [record for record in records if remote_deadline.maybe_running(record)]
    try:
        remote_deadline.mark_owed(root)  # nothing renews any of them, an unconfirmed start's permission included
    except remote_deadline.RecordUnwritten:  # this generation's end stops its renewer anyway; the stops still go
        log.warning("Remote permissions could not be marked owed before the next generation", exc_info=True)
    outcomes: Dict[str, Dict[str, Any]] = {}

    def stop(key: str, record: dict) -> None:
        said = outcomes[key]
        try:
            client = bound_gateway(record["engine_ref"], timeout_sec=budget_sec, attach=False)
            try:
                if not remote_deadline.bound_to(record, client.engine_ref):
                    raise _unavailable("remote_engine_changed", "another engine answers there now")
                receipt = client.cancel_run(str(record["run_id"]),
                                            reason="the next generation does not manage remote work")
            finally:
                client.close()
        except Exception as exc:
            said.update(code=str(getattr(exc, "code", "") or type(exc).__name__),
                        **({"stop_intent": str(exc.stop_intent)} if getattr(exc, "stop_intent", "") else {}))
            return
        receipt = receipt if isinstance(receipt, dict) else {}
        if receipt.get("stopIntent"):  # what this Mac kept of the stop, said beside the engine's verdict
            said["stop_intent"] = str(receipt["stopIntent"])
        if receipt.get("accepted") is True:
            said["stop"] = "accepted"
        else:  # an empty or negative answer accepted nothing: the session's own deadline still bounds it
            said["code"] = "cancel_not_accepted"

    threads = []
    for record in sessions:
        view, run_id = remote_deadline.view(record), str(record.get("run_id") or "")
        key = str(record.get("invocation_id") or run_id)
        proven = remote_deadline.proven_ref(record.get("engine_ref"))
        outcomes[key] = {"run_id": run_id, "computer": view["computer"],
                         "stop": "unconfirmed" if proven or not run_id else "not_sent",
                         "by": remote_deadline.promised_end(view), "finish_until": view["finish_until"],
                         **({} if run_id else {"start_unconfirmed": True}),
                         **({} if proven or not run_id else {"code": "remote_engine_unproven"})}
        if run_id and proven:
            threads.append(threading.Thread(target=stop, args=(key, record), daemon=True, name="remote-stop-next-gen"))
            threads[-1].start()
    deadline = time.monotonic() + budget_sec
    for thread in threads:
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
    return [dict(item) for item in outcomes.values()]


def before_next_generation(source: str, kinds: Optional[frozenset], *, door: str = "restart", drive_root: Any = None,
                           session_records: Optional[List[dict]] = None,
                           prepared_report: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Report unsupported bindings once and ask affected remote sessions to stop, then close owned tunnels.

    Version switches call this only after confirmed checkout; the frozen session records were still readable
    before retirement of the legacy store. No tunnel is opened. Never raises; the remote Stop wait is bounded.
    """
    key = (str(source), kinds)
    if key in _HANDLED:
        return None
    try:
        report = prepared_report if prepared_report is not None else downgrade_report(kinds, drive_root=drive_root,
                                                                                     session_records=session_records)
        tunnels_unmanaged = kinds is None or "remote_sessions" not in kinds
        if not report["lines"] and not tunnels_unmanaged:
            return None
        _HANDLED.add(key)
        sessions_unmanaged = "remote_sessions" in report["kinds"]
        stops = stop_remote_sessions(drive_root, session_records=session_records) if sessions_unmanaged else []
        tunnels = _close_tunnels() if tunnels_unmanaged else {}
        stopped = [name for name, outcome in tunnels.items() if outcome is True]
        held = [name for name, outcome in tunnels.items() if outcome is None]
        if not (report["lines"] or stopped or held):
            return None  # nothing in use and no forward of ours ran: nothing changed, nothing to say
        said = [f"{item['computer']}: stop accepted" if item["stop"] == "accepted" else
                f"{item['computer'] or 'a computer its record does not name'}: no stop sent, its record does not prove "
                "its engine and store" if item["stop"] == "not_sent" else
                f"{item['computer']}: stop not confirmed, " + (f"its deadline stops it by {_clock(item['by'])}"
                                                               if item["by"] else "when it stops is not confirmed")
                for item in stops]
        if stopped:
            said.append("local tunnels stopped for " + ", ".join(stopped))
        if held:
            said.append("the tunnel to " + ", ".join(held) + " is not confirmed closed and may still be open")
        report.update(stops=stops, closed=stopped, unconfirmed_tunnels=held)
        from supervisor.message_bus import send_with_budget
        from supervisor.state import load_state

        owner = int(load_state().get("owner_chat_id") or 0)
        body = f"The next body ({door}, {str(source)[:12]})"
        head = (f"{body} {'does not read' if report['guaranteed'] else 'may not read'} every remote choice in use: "
                + " ".join(report["lines"]) if report["lines"] else
                f"{body} {'does not' if report['guaranteed'] else 'may not'} manage remote engines.")
        text = head + (" " + "; ".join(said) + "." if said else "")
        report["said"] = bool(owner) and bool(send_with_budget(owner, text, role="system",
                                                                system_type="remote_downgrade"))
        return report
    except Exception:
        log.warning("The remote check before the next generation could not be completed", exc_info=True)
        return None


def check_next_generation() -> Optional[Dict[str, Any]]:
    """Pre-arm restart check for landed HEAD or bound adoption; a pending switch owns its later handoff."""
    try:
        from ouroboros import config, store_switch
        from ouroboros.server_control import panic_termination_requested

        if panic_termination_requested() or store_switch.read_switch_intent(config.DATA_DIR) is not None:
            return None
        return before_next_generation(*next_generation_kinds())
    except Exception:
        log.warning("The remote check before the next generation failed", exc_info=True)
        return None


def _close_tunnels() -> Dict[str, Optional[bool]]:
    """Each saved connection's local stop by ``retire``, which does not attest file cleanup.
    Keyed by name as ``retire`` answers: ``True`` our forward stopped,
    ``False`` none of ours ran, ``None`` not confirmed (its custody row and descriptor stay)."""
    closed: Dict[str, Optional[bool]] = {}
    for row in engine_connection_rows():
        name = str(row["name"])
        try:
            closed[name] = retire(name, reason="next_generation")
        except Exception:
            closed[name] = None  # a close that raised is not confirmed
            log.warning("Closing the tunnel to %s before the next generation failed", name, exc_info=True)
    return closed


def bind_saved_trust(body: Mapping[str, Any], stored: Mapping[str, Any]) -> Tuple[Optional[str], str]:
    """A settings save's ``TRUST_KEY`` as it may be written (the canonical text, ``None`` when this save need not write
    it) and one sentence for a consent that cannot be bound ("" when none). Trust stays only with the store and SSH
    principal its engine proves now (``published``: a local read, no host contact) or the unchanged pair saved for
    the same address and engine home, never completed from a session; a moved, removed or untrusted engine loses it."""
    if ENGINE_CONNECTIONS_KEY not in body and TRUST_KEY not in body:
        return None, ""
    rows = {row["name"]: row for row in normalize_engine_connections(
        body.get(ENGINE_CONNECTIONS_KEY, stored.get(ENGINE_CONNECTIONS_KEY)))[0]}
    before_rows = {row["name"]: row for row in normalize_engine_connections(stored.get(ENGINE_CONNECTIONS_KEY))[0]}
    before, _error = normalize_engine_trust(stored.get(TRUST_KEY))
    asked, error = normalize_engine_trust(body.get(TRUST_KEY, stored.get(TRUST_KEY)))
    if error:
        return None, error
    kept, refused = {}, []
    for name, pair in asked.items():
        row = rows.get(name)
        if row is None or row.get("trusted") is not True:
            continue  # removed or no longer trusted: its consent goes with it
        old = before_rows.get(name)
        same_place = old is not None and all(_resolved(old)[key] == _resolved(row)[key]
                                             for key in ("ssh_host", "engine_home"))
        live = published(name)
        if (same_place and before.get(name) == pair) or (_matches(live, _resolved(row)) and pair["principal"] and all(
                str((live or {}).get(key) or "") == pair[key] for key in ("store", "principal"))):
            kept[name] = pair
        else:
            refused.append(str(row.get("label") or name))
    said = ("Trust could not be bound for " + ", ".join(refused) + ": check it and confirm your trust again, so it "
            "is bound to the engine this Mac proves there.") if refused else ""
    return json.dumps(kept, sort_keys=True, separators=(",", ":")), said


__all__ = [
    "TRUST_KEY", "admit_new_work", "bind_saved_trust", "normalize_engine_trust", "trust_store",
    "CONNECTION_NAME", "DEFAULT_ENGINE_HOME", "DEFAULT_REMOTE_FOLDER", "default_remote_root", "ENGINE_CONNECTIONS_KEY", "REMOTE_ENGINE", "RemoteEngineGateway",
    "bound_gateway", "check", "engine_connection", "engine_connection_rows", "fact_mirror_root", "gateway",
    "normalize_engine_connections", "panic_close", "published", "remote_path_error", "remote_ref", "remote_shell_path",
    "retire", "run_ssh", "status", "tunnel", "tunnel_purpose", "BINDING_KINDS", "CAPABILITY_MARKER",
    "before_next_generation", "capability_kinds", "check_next_generation", "downgrade_report", "next_generation_kinds",
    "stop_remote_sessions", "target_kinds",
]
