"""Windows hosting Setup, Undo and key authorization: what one press changes and how its outcome is judged.

``plan_setup`` turns the readiness view (``win_hosting``) into the elevated actions this server's ownership allows.
The medium-integrity process stages the constant script of ``win_hosting_script`` with its params under
``state/win_hosting_stage/<id>`` and starts it once through the Windows ``runas`` verb (one UAC prompt, titled Windows
PowerShell). The elevated bootstrap creates the result file itself, owned by Administrators and readable by this
account, and binds the result to the SHA-256 of the params it ran. This process reads it back, records in the hosting
state file the earlier value of every part Setup changed (the receipt) and judges the outcome by observing the
computer again. Undo runs only from a receipt that passed every check, before any prompt, and puts back only what the
receipt names. A standard account's own key file is written without elevation, after any elevated step and under one
lock with its record. One operation runs at a time in a worker thread; its view stays in memory until the next one
starts, and the receipt is the durable record.
"""

from __future__ import annotations

import base64
import copy
import hashlib
import json
import logging
import os
import pathlib
import re
import shutil
import sys
import threading
import time
import uuid
from typing import Any, Callable

from ouroboros import win_hosting
from ouroboros import win_hosting_script as script
from ouroboros.utils import utc_now_iso
from ouroboros.win_hosting import HostingError

log = logging.getLogger(__name__)

STAGE_DIR = "win_hosting_stage"
_IS_WINDOWS = sys.platform == "win32"
# The readiness item that shows an elevated action took effect. The administrators key file cannot be read without
# elevation, so ``admin_key`` is judged by the elevated result alone.
_ITEM_OF_ACTION = {"install_capability": "server_installed", "service": "service_running_auto",
                   "firewall": "firewall_rule", "add_585": "account_allowed", "password_off": "password_login_off"}
_SERVER_ACTIONS = ("install_capability", "service", "firewall", "password_off")
_SHA = re.compile(r"[0-9a-f]{64}")
_KEYS_LOCK = threading.Lock()  # one read, change, replace and record of the account's own key file at a time


# --- plan, receipt and Undo params ------------------------------------------------------------------------------------

def plan_setup(view: dict, *, key_line: str = "", interfaces: Any = (), only: tuple | None = None) -> dict:
    """What one Setup press would change: the elevated ``actions`` (only what is missing, only what this server's
    ownership allows), their ``params``, whether the account's own key file is written unelevated, and the steps a
    server set up outside Ouroboros leaves to the owner (``manual``). ``interfaces`` holds the profile ids of the
    Public networks the owner ticked. A key goes only into the file sshd reads for this account (``key_by_hand``
    otherwise: Copy commands name that file)."""
    items = {item.get("id"): item for item in view.get("items", [])}
    account, server = view.get("account") or {}, view.get("server") or {}
    ownership = server.get("ownership", "unknown_needs_admin")
    editable = ownership in ("ours", "adoptable", "absent")
    own = ownership == "absent" or (ownership == "ours" and bool(server.get("own_install")))
    admin = bool(account.get("is_admin_target"))
    writable = account.get("key_file") == ("administrators" if admin else "own")

    def missing(name: str) -> bool:
        return items.get(name, {}).get("state") == "missing"

    ticked = {i for i in interfaces if isinstance(i, str)}
    offer = (items.get("network_category", {}).get("offer") or []) if missing("network_category") else []
    chosen, seen_ids = [], set()
    for entry in offer:
        ident = entry.get("id")
        if ident in ticked and ident not in seen_ids:
            seen_ids.add(ident)
            chosen.append({"id": ident, "name": entry["name"]})
    wanted = {"install_capability": ownership == "absent",
              "service": ownership == "absent" or (editable and missing("service_running_auto")),
              "firewall": ownership == "absent" or (editable and missing("firewall_rule")),
              "network_private": bool(chosen),
              "add_585": missing("account_allowed") and items["account_allowed"].get("code") == "not_in_openssh_users",
              "admin_key": bool(key_line) and admin and writable,
              "password_off": own and (ownership == "absent" or missing("password_login_off"))}
    actions = [name for name in script.ELEVATED_ACTIONS if wanted[name] and (only is None or name in only)]
    key_b64 = base64.b64encode(key_line.encode("ascii")).decode("ascii") if key_line else ""
    params = {"version": 2, "kind": "setup", "actions": actions, "target_sid": str(account.get("sid", "")),
              "is_admin_target": admin, "key_b64": key_b64 if "admin_key" in actions else "",
              "networks": chosen if "network_private" in actions else [], "own_install": own,
              "expect": {"service_exists": server.get("service_exists"), "config_sha256": server.get("config_sha256")}}
    return {"actions": actions, "params": params, "target_sid": params["target_sid"], "key_line": key_line,
            "key_b64": key_b64, "networks": params["networks"], "ownership": ownership, "own_install": own,
            "user_key": bool(key_line) and not admin and writable and (only is None or "user_key" in only),
            "key_by_hand": bool(key_line) and not writable, "key_file": str(account.get("key_file") or "unknown"),
            "key_file_value": str(account.get("key_file_value") or ""), "is_admin_target": admin,
            "foreign": ownership == "foreign", "paths": win_hosting.windows_paths(),
            "manual": [name for name in ("service_running_auto", "firewall_rule") if not editable and missing(name)]}


_RECEIPT_KEYS = frozenset({"version", "op", "at", "target_sid", "rule_name", "server", "own_install", "installed",
                           "service_before", "rule_created", "rule_before", "network_before", "group_added",
                           "key_lines_added", "admin_keys_existed", "keys_set_aside", "config_lines_added",
                           "sshd_config_sha256_before", "sshd_config_sha256_after"})
_START_TYPES = ("Automatic", "Manual", "Disabled", "Boot", "System")
_STATUSES = ("Running", "Stopped", "Paused", "StartPending", "StopPending", "ContinuePending", "PausePending")
_PROFILES = ("Domain", "Private", "Public", "Any")


def _blank_receipt(sid: str, *, own_install: bool = False) -> dict:
    """A receipt that records no change yet (``server``: untouched)."""
    return {"version": 2, "op": "setup", "at": utc_now_iso("seconds"), "target_sid": sid,
            "rule_name": script.RULE_NAME, "server": "untouched", "own_install": own_install, "installed": False,
            "service_before": None, "rule_created": False, "rule_before": None, "network_before": [],
            "group_added": False, "key_lines_added": {"admin": [], "user": []}, "admin_keys_existed": None,
            "keys_set_aside": [], "config_lines_added": [], "sshd_config_sha256_before": "",
            "sshd_config_sha256_after": ""}


def _server_changes(receipt: dict) -> bool:
    return bool(receipt["installed"] or receipt["service_before"] is not None or receipt["rule_created"]
                or receipt["rule_before"] is not None or receipt["config_lines_added"])


def _receipt_problem(receipt: Any, account_sid: str) -> str:
    """Why a stored receipt cannot drive Undo; ``""`` when every field has its expected shape and they agree."""
    if not isinstance(receipt, dict) or set(receipt) != _RECEIPT_KEYS:
        return "it holds unexpected fields"
    if type(receipt["version"]) is not int or receipt["version"] != 2 or receipt["op"] != "setup" \
            or not isinstance(receipt["at"], str) or len(receipt["at"]) > 64:
        return "it is not a setup record of this version"
    sid = receipt["target_sid"]
    if not (isinstance(sid, str) and script.USER_SID.fullmatch(sid) and sid == account_sid):
        return "it names another account"
    if receipt["server"] not in ("installed", "adopted", "untouched") or receipt["rule_name"] != script.RULE_NAME:
        return "it names another server or firewall rule"
    existed = receipt["admin_keys_existed"]
    if not all(isinstance(receipt[name], bool) for name in ("own_install", "installed", "rule_created", "group_added")) \
            or not (existed is None or isinstance(existed, bool)):
        return "a yes/no field holds something else"
    service = receipt["service_before"]
    if service is not None and not (isinstance(service, dict) and set(service) == {"start_type", "status"}
                                    and service["start_type"] in _START_TYPES and service["status"] in _STATUSES):
        return "the service's earlier state is not a service state"
    rule = receipt["rule_before"]
    if rule is not None and not (isinstance(rule, dict) and set(rule) == {"enabled", "profile"}
                                 and isinstance(rule["enabled"], bool) and isinstance(rule["profile"], list)
                                 and 0 < len(rule["profile"]) <= 4 and all(p in _PROFILES for p in rule["profile"])):
        return "the firewall rule's earlier state is not a rule state"
    networks = receipt["network_before"]
    if not (isinstance(networks, list) and len(networks) <= 64 and all(
            isinstance(n, dict) and set(n) == {"id", "name", "category"} and isinstance(n["id"], str)
            and script.NETWORK_ID.fullmatch(n["id"]) and isinstance(n["name"], str) and len(n["name"]) <= 256
            and n["category"] == "Public" for n in networks)):
        return "a network entry is not a network that was Public"
    keys = receipt["key_lines_added"]
    if not (isinstance(keys, dict) and set(keys) == {"admin", "user"} and all(
            isinstance(keys[side], list) and len(keys[side]) <= 256
            and all(isinstance(sha, str) and _SHA.fullmatch(sha) for sha in keys[side]) for side in keys)):
        return "a key entry is not a SHA-256 of a key line"
    aside = receipt["keys_set_aside"]
    if not (isinstance(aside, list) and len(aside) <= 64
            and all(isinstance(path, str) and 0 < len(path) <= 1024 for path in aside)):
        return "a set-aside entry is not a file path"
    if receipt["config_lines_added"] not in ([], list(script.CONFIG_BLOCK)):
        return "its configuration lines are not the ones Setup adds"
    if not all(receipt[name] == "" or (isinstance(receipt[name], str) and _SHA.fullmatch(receipt[name]))
               for name in ("sshd_config_sha256_before", "sshd_config_sha256_after")):
        return "a configuration hash is not a SHA-256"
    if receipt["rule_created"] and rule is not None:
        return "it records the firewall rule as both created and changed"
    if receipt["installed"] != (receipt["server"] == "installed") or (
            receipt["server"] == "untouched" and _server_changes(receipt)):
        return "its server field disagrees with the changes it records"
    if (existed is None) != (not keys["admin"]):
        return "it records administrator keys without whether their file existed, or the reverse"
    return ""


def undo_params(receipt: Any, account_sid: str) -> dict:
    """The Undo params from a receipt that passed every check; ``receipt_invalid`` (409) before any elevation.
    Undo puts back only what the receipt records as changed, with its earlier value."""
    if why := _receipt_problem(receipt, account_sid):
        raise HostingError("receipt_invalid", f"the stored setup record cannot be undone: {why}", 409)
    return {"version": 2, "kind": "undo", "target_sid": receipt["target_sid"], "installed": receipt["installed"],
            "service_before": receipt["service_before"], "rule_created": receipt["rule_created"],
            "rule_before": receipt["rule_before"],
            "networks": [{"id": n["id"], "category": n["category"]} for n in receipt["network_before"]],
            "group_added": receipt["group_added"], "key_sha_admin": list(receipt["key_lines_added"]["admin"]),
            "admin_keys_existed": receipt["admin_keys_existed"],
            "remove_config_block": bool(receipt["config_lines_added"]),
            "sshd_config_sha256_after": receipt["sshd_config_sha256_after"]}


def _elevated_part(receipt: dict) -> bool:
    """Whether Undo of this receipt changes anything besides the account's own key file (and so needs the prompt)."""
    return bool(_server_changes(receipt) or receipt["network_before"] or receipt["group_added"]
                or receipt["key_lines_added"]["admin"])


def _as_list(value: Any) -> Any:
    """Windows PowerShell 5.1 writes a one-element array built inside ``$()`` as that element (Astra A11)."""
    return [value] if isinstance(value, (str, dict)) else value


def _merge_result(previous: dict | None, result: dict, *, target_sid: str, own_install: bool = False) -> dict:
    """The receipt after one elevated Setup run. The first recorded earlier value of each part wins, so Undo returns
    to the computer as it was before Ouroboros; key lines and networks accumulate. The server counts as adopted only
    when a run changed it (install, service, firewall rule or password login), never for a key alone."""
    if previous is not None and (why := _receipt_problem(previous, target_sid)):
        log.warning("Windows hosting: the stored setup record is replaced (%s)", why)
        previous = None
    receipt = copy.deepcopy(previous) if previous is not None else _blank_receipt(target_sid)
    changes = result.get("changes") if isinstance(result.get("changes"), dict) else {}
    actions = result.get("actions") if isinstance(result.get("actions"), dict) else {}
    receipt["at"] = utc_now_iso("seconds")
    receipt["installed"] = receipt["installed"] or changes.get("installed") is True
    if receipt["service_before"] is None and not receipt["installed"]:
        receipt["service_before"] = changes.get("service_before")
    if not receipt["rule_created"] and receipt["rule_before"] is None:
        rule = changes.get("rule_before")
        receipt["rule_created"] = changes.get("rule_created") is True
        if not receipt["rule_created"] and isinstance(rule, dict):
            receipt["rule_before"] = {**rule, "profile": _as_list(rule.get("profile"))}
    seen = {network["id"] for network in receipt["network_before"]}
    for entry in _as_list(changes.get("network_before")) or []:
        if isinstance(entry, dict) and entry.get("id") not in seen:
            seen.add(entry.get("id"))
            receipt["network_before"].append({"id": entry.get("id"), "name": entry.get("name"),
                                              "category": entry.get("category")})
    receipt["group_added"] = receipt["group_added"] or changes.get("group_added") is True
    keys = receipt["key_lines_added"]
    added = [sha for sha in _as_list(result.get("key_lines_added")) or [] if sha not in keys["admin"]]
    if added and receipt["admin_keys_existed"] is None:  # unknown counts as existing: Undo then keeps the file
        existed = changes.get("admin_keys_existed")
        receipt["admin_keys_existed"] = existed if isinstance(existed, bool) else True
    keys["admin"] = keys["admin"] + added
    lines = _as_list(result.get("config_lines_added")) or []
    if lines and not receipt["config_lines_added"]:
        receipt["config_lines_added"] = list(lines)
        receipt["sshd_config_sha256_before"] = result.get("sshd_config_sha256_before", "")
    after = result.get("sshd_config_sha256_after")
    if receipt["config_lines_added"] and isinstance(after, str) and after:
        receipt["sshd_config_sha256_after"] = after
    touched = _server_changes(receipt) or any(actions.get(name) == "applied" for name in _SERVER_ACTIONS)
    receipt["server"] = "installed" if receipt["installed"] else "adopted" if touched else "untouched"
    receipt["own_install"] = bool(receipt["installed"] or (touched and (receipt["own_install"] or own_install)))
    return receipt


def _recordable(result: dict) -> bool:
    """Whether an elevated Setup result reports a change Undo would put back."""
    changes = result.get("changes") if isinstance(result.get("changes"), dict) else {}
    actions = result.get("actions") if isinstance(result.get("actions"), dict) else {}
    return any(value == "applied" for value in actions.values()) or any(
        changes.get(name) is True for name in ("installed", "rule_created", "group_added")) or any(
        changes.get(name) not in (None, [], {}) for name in ("service_before", "rule_before", "network_before")) \
        or bool(result.get("key_lines_added")) or bool(result.get("config_lines_added"))


def _record_setup(root: Any, result: dict, sid: str) -> str:
    """Merge one elevated Setup result into the receipt; ``""`` when recorded, else why not (nothing written).
    ``OSError``: the state file could not be written."""
    problem: list[str] = []

    def change(state: dict) -> dict | None:
        receipt = _merge_result(state["receipt"], result, target_sid=sid,
                                own_install=state["installed_by_ouroboros"])
        if why := _receipt_problem(receipt, sid):
            problem.append(why)
            return None
        return {"receipt": receipt, "installed_by_ouroboros": state["installed_by_ouroboros"] or receipt["installed"]}

    win_hosting.update_state(root, change)
    return problem[0] if problem else ""


def _record_user_key(root: Any, sid: str, written: dict) -> None:
    """Add a key line written for this account, and a set-aside copy, to the receipt (one that records no server
    change when there was none), so Undo removes that line too. The caller holds ``_KEYS_LOCK``."""
    if not written["sha"] and not written["set_aside"]:
        return

    def change(state: dict) -> dict:
        receipt = state["receipt"]
        if receipt is None or _receipt_problem(receipt, sid):
            receipt = _blank_receipt(sid)
        keys = receipt["key_lines_added"]
        users = keys["user"] + ([written["sha"]] if written["sha"] and written["sha"] not in keys["user"] else [])
        aside = receipt["keys_set_aside"] + ([written["set_aside"]] if written["set_aside"] else [])
        return {"receipt": {**receipt, "at": utc_now_iso("seconds"), "key_lines_added": {**keys, "user": users},
                            "keys_set_aside": aside[-64:]}}

    win_hosting.update_state(root, change)


# --- staging, the elevated launch and its result ----------------------------------------------------------------------

def _set_security(path: Any, sddl: str) -> None:
    """Apply ``sddl`` (a protected DACL, and the owner when it names one) to ``path`` (Windows)."""
    import ctypes

    from ouroboros.platform_layer import _advapi32, _kernel32  # declared in platform_win32_abi

    descriptor = ctypes.c_void_p()
    if not _advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(descriptor), None):
        raise ctypes.WinError(ctypes.get_last_error())  # type: ignore[attr-defined]
    try:
        flags = 0x4 | 0x80000000 | (0x1 if sddl.startswith("O:") else 0)  # DACL, protected, and the owner if named
        if not _advapi32.SetFileSecurityW(str(path), flags, descriptor):
            raise ctypes.WinError(ctypes.get_last_error())  # type: ignore[attr-defined]
    finally:
        _kernel32.LocalFree(descriptor)


def _write_new(path: pathlib.Path, data: bytes, sddl: str = "") -> None:
    """Create ``path`` (never an existing one) and write ``data``: 0600, and on Windows ``sddl`` applied before the
    first byte when given."""
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            if sddl and _IS_WINDOWS:
                _set_security(path, sddl)
            handle.write(data)
    except OSError:
        path.unlink(missing_ok=True)
        raise


def stage_files(stage_dir: Any, kind: str, params: dict) -> dict:
    """Write the constant script (UTF-8 with BOM) and its params into ``stage_dir``; return the bootstrap that checks
    both by SHA-256 and creates the result file itself. No result file is staged: the elevated side never opens a
    name this account could have planted."""
    stage = pathlib.Path(stage_dir)
    script_bytes = b"\xef\xbb\xbf" + {"setup": script.SETUP_PS, "undo": script.UNDO_PS}[kind].encode("utf-8")
    params_bytes = json.dumps(params, sort_keys=True, separators=(",", ":")).encode("ascii")
    for name, data in (("script.ps1", script_bytes), ("params.json", params_bytes)):
        _write_new(stage / name, data)
    script_sha, params_sha = (hashlib.sha256(data).hexdigest() for data in (script_bytes, params_bytes))
    return {"bootstrap": script.bootstrap(str(stage), script_sha, params_sha, params["target_sid"]),
            "script_sha256": script_sha, "params_sha256": params_sha}


def shell_parameters(bootstrap: str) -> str:
    """The elevated PowerShell's parameters: no profile, no prompt, the bootstrap as an encoded command."""
    return "-NoProfile -NonInteractive -ExecutionPolicy Bypass -EncodedCommand " + script.ps_encoded(bootstrap)


def _launch_elevated(stage: pathlib.Path, bootstrap: str) -> dict:
    """Start PowerShell with the ``runas`` verb (one UAC prompt, titled Windows PowerShell) and wait for it to end:
    ``{"error": <ShellExecuteExW error or 0>, "exit_code": <process exit code>}``. Blocking; a worker thread calls it."""
    import ctypes
    import ctypes.wintypes as wt

    from ouroboros.platform_layer import _kernel32  # declared in platform_win32_abi

    class _Info(ctypes.Structure):
        _fields_ = [("cbSize", wt.DWORD), ("fMask", wt.ULONG), ("hwnd", wt.HWND), ("lpVerb", wt.LPCWSTR),
                    ("lpFile", wt.LPCWSTR), ("lpParameters", wt.LPCWSTR), ("lpDirectory", wt.LPCWSTR),
                    ("nShow", ctypes.c_int), ("hInstApp", wt.HINSTANCE), ("lpIDList", ctypes.c_void_p),
                    ("lpClass", wt.LPCWSTR), ("hkeyClass", wt.HKEY), ("dwHotKey", wt.DWORD),
                    ("hIconOrMonitor", wt.HANDLE), ("hProcess", wt.HANDLE)]

    shell32 = ctypes.WinDLL("shell32", use_last_error=True)  # type: ignore[attr-defined]
    ole32 = ctypes.WinDLL("ole32")  # type: ignore[attr-defined]
    shell32.ShellExecuteExW.restype, shell32.ShellExecuteExW.argtypes = wt.BOOL, (ctypes.POINTER(_Info),)
    ole32.CoInitializeEx.restype, ole32.CoInitializeEx.argtypes = ctypes.c_long, (ctypes.c_void_p, wt.DWORD)
    ole32.CoUninitialize.restype, ole32.CoUninitialize.argtypes = None, ()
    paths = win_hosting.windows_paths()
    info = _Info(cbSize=ctypes.sizeof(_Info), fMask=0x40 | 0x100 | 0x400, lpVerb="runas", lpFile=paths["powershell"],
                 lpParameters=shell_parameters(bootstrap), lpDirectory=os.path.dirname(paths["icacls"]), nShow=0)
    initialized = ole32.CoInitializeEx(None, 0x2 | 0x4) >= 0  # apartment-threaded, no OLE1 DDE
    try:
        if not shell32.ShellExecuteExW(ctypes.byref(info)):
            return {"error": ctypes.get_last_error() or 1, "exit_code": -1}  # type: ignore[attr-defined]
    finally:
        if initialized:
            ole32.CoUninitialize()
    if not info.hProcess:
        return {"error": 0, "exit_code": -1}
    try:
        _kernel32.WaitForSingleObject(info.hProcess, 0xFFFFFFFF)
        code = wt.DWORD(0)
        ended = _kernel32.GetExitCodeProcess(info.hProcess, ctypes.byref(code))
        return {"error": 0, "exit_code": int(code.value) if ended else -1}
    finally:
        _kernel32.CloseHandle(info.hProcess)


def _launch_outcome(error: int) -> str:
    if error == 1223:  # ERROR_CANCELLED: the owner answered No
        return "uac_cancelled"
    return "policy_blocked" if error in (5, 740, 1260) else "elevation_failed"


def result_custody_problem(owner: bytes, acl: bytes | None) -> str:
    """Why an elevated result file cannot be trusted; ``""`` when Administrators own it (only an elevated process can
    name them owner) and no one but SYSTEM, Administrators or the owner may change it. Pure."""
    from ouroboros.platform_tcp_owner import OWNER_RIGHTS_SID, dacl_entries

    admins = win_hosting.sid_bytes(script.SID_ADMINS)
    if owner != admins:
        return "the result file was not created by the elevated step"
    if acl is None:
        return "the result file lets every account change it"
    if (entries := dacl_entries(acl)) is None:
        return "the result file's access list could not be read"
    trusted = {admins, win_hosting.sid_bytes(script.SID_SYSTEM), OWNER_RIGHTS_SID}
    for kind, mask, sid in entries:
        if kind not in (0, 1):
            return "the result file has an access entry this check does not read"
        if kind == 0 and mask & win_hosting._WRITE_BITS and sid not in trusted:
            return "another account may change the result file"
    return ""


def _result_custody_problem(fd: int, user_sid: str) -> str:
    """:func:`result_custody_problem` for the open result file (off Windows: owned by this account)."""
    if not _IS_WINDOWS:
        return "" if os.fstat(fd).st_uid == os.getuid() else "the result file is owned by another account"
    from ouroboros.platform_tcp_owner import _handle_security

    return result_custody_problem(*_handle_security(fd))


def _read_result(stage: pathlib.Path, user_sid: str, params_sha: str) -> dict | None:
    """The elevated step's complete result for exactly the params whose SHA-256 is ``params_sha``, read as this
    account; ``None`` when absent, partial, bound to other params or in a file the elevated step did not create."""
    from ouroboros import confined_files

    try:
        handle, _observed = confined_files.open_regular_file(stage, "result.json")
        with handle:
            if problem := _result_custody_problem(handle.fileno(), user_sid):
                log.warning("Windows hosting result not used: %s", problem)
                return None
            document = json.loads(handle.read(1 << 20))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("Windows hosting result unreadable: %s", exc)
        return None
    if not (isinstance(document, dict) and document.get("complete") is True
            and document.get("params_sha256") == params_sha):
        return None
    return document


def _stage_parent(root: Any) -> pathlib.Path:
    """``state/win_hosting_stage``: a real folder this account owns, owner-only (Windows) or 0700."""
    parent = pathlib.Path(root) / "state" / STAGE_DIR
    if not _IS_WINDOWS:
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        return parent
    from ouroboros.platform_tcp_owner import PrivatePathViolation, ensure_windows_owner_only_dir

    try:
        return ensure_windows_owner_only_dir(parent)
    except PrivatePathViolation as exc:
        raise HostingError("stage_unsafe", f"the folder for the elevated step cannot be used: {exc}", 409) from None


def _remove(path: pathlib.Path) -> None:
    try:
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("Windows hosting: %s could not be removed: %s", path.name, exc)


def _stale_result(stage: pathlib.Path, sid: str) -> dict | None:
    """A complete Setup result an earlier run left in ``stage`` for this account, bound to the params beside it."""
    from ouroboros import confined_files

    try:
        if stage.is_symlink() or not stage.is_dir():
            return None
        handle, _observed = confined_files.open_regular_file(stage, "params.json")
        with handle:
            data = handle.read((1 << 20) + 1)
        params = json.loads(data)
    except (OSError, ValueError):
        return None
    if not (isinstance(params, dict) and params.get("kind") == "setup" and params.get("target_sid") == sid):
        return None
    return _read_result(stage, sid, hashlib.sha256(data).hexdigest())


def _reconcile(root: Any, sid: str) -> bool:
    """Before a new step: record a complete Setup result an earlier run left behind (the app stopped before it was
    recorded), then remove the earlier stage folders. A folder whose result could not be written to the state file
    stays for the next attempt. Whether anything was recorded."""
    if not sid or not os.path.lexists(pathlib.Path(root) / "state" / STAGE_DIR):
        return False
    recorded = False
    for stale in sorted(_stage_parent(root).iterdir()):
        if stale.name == _OPS.active_id():
            continue
        result = _stale_result(stale, sid)
        if result is not None and _recordable(result):
            try:
                if why := _record_setup(root, result, sid):
                    log.warning("Windows hosting: an earlier result was not recorded: %s", why)
                recorded = recorded or not why
            except OSError as exc:
                log.warning("Windows hosting: an earlier result stays until the state file can be written: %s", exc)
                continue
        if stale.name != _OPS.active_id():
            _remove(stale)
    return recorded


def _elevate(root: Any, op_id: str, kind: str, params: dict, sid: str) -> dict:
    """Stage, launch and read back one elevated run: ``{"outcome": <launch or refusal outcome; "" when the script
    answered>, "result", "code": <Win32 error>, "unrecorded": <why a Setup result was not recorded>}``. A Setup result
    is recorded before its stage folder is removed; the folder stays when the state file could not be written."""
    stage = _stage_parent(root) / op_id
    stage.mkdir(mode=0o700)
    keep = False
    try:
        if _IS_WINDOWS:  # the account's own folder; Administrators may read it and add the result file
            _set_security(stage, f"D:P(A;OICI;FA;;;{sid})(A;OICI;FA;;;SY)(A;OICI;0x1200a9;;;BA)(A;;0x2;;;BA)")
        staged = stage_files(stage, kind, {**params, "operation": op_id})
        launch = _launch_elevated(stage, staged["bootstrap"])
        if launch.get("error"):
            code = int(launch["error"])
            return {"outcome": _launch_outcome(code), "result": None, "code": code, "unrecorded": ""}
        result = _read_result(stage, sid, staged["params_sha256"])
        if result is None:  # exit code 3: the bootstrap refused before the script ran
            return {"outcome": "script_tampered" if launch.get("exit_code") == 3 else "", "result": None, "code": 0,
                    "unrecorded": ""}
        unrecorded = ""
        if kind == "setup" and _recordable(result):
            try:
                unrecorded = _record_setup(root, result, sid)
            except OSError as exc:
                keep, unrecorded = True, f"the state file could not be written: {exc}"
        return {"outcome": "", "result": result, "code": 0, "unrecorded": unrecorded}
    finally:
        if not keep:
            shutil.rmtree(stage, ignore_errors=True)


# --- the account's own key file (no elevation) ------------------------------------------------------------------------

def _replace_user_keys(account: dict, data: bytes) -> None:
    """Replace this account's own authorized_keys with ``data``: owned by the account, writable only by the account,
    SYSTEM and Administrators (what sshd's StrictModes accepts)."""
    folder = pathlib.Path(account["profile"]) / ".ssh"
    temp = folder / f".authorized_keys.tmp.{uuid.uuid4().hex[:8]}"
    sid = account["sid"]
    try:
        folder.mkdir(parents=True, exist_ok=True)
        _write_new(temp, data, f"O:{sid}D:P(A;;FA;;;{sid})(A;;FA;;;SY)(A;;FA;;;BA)")
        os.replace(temp, folder / "authorized_keys")
    except OSError as exc:
        raise HostingError("keys_write_failed", f"the key file could not be written: {exc}", 409) from None
    finally:
        try:
            temp.unlink()
        except OSError:
            pass


def _set_aside(folder: pathlib.Path, data: bytes, sid: str) -> pathlib.Path:
    """Keep the bytes of a key file sshd would refuse in an owner-only file beside it; that file's path."""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for attempt in range(100):
        path = folder / (f"authorized_keys.set-aside-{stamp}" + (f"-{attempt}" if attempt else ""))
        try:
            _write_new(path, data, f"O:{sid}D:P(A;;FA;;;{sid})")
            return path
        except FileExistsError:
            continue
        except OSError as exc:
            raise HostingError("keys_write_failed", f"the earlier key file could not be set aside: {exc}", 409) from None
    raise HostingError("keys_write_failed", "the earlier key file could not be set aside", 409)


def _write_user_key(account: dict, line: str) -> dict:
    """Add ``line`` to this account's own key file: ``{"sha": <SHA-256 of the added line; "" when it was there>,
    "set_aside": <path; "" when none>}``. A file sshd would refuse (another owner, or another account may change it)
    is not copied line by line: its bytes go to an owner-only file beside it and the new file holds only ``line``.
    A file over the read limit is refused, never cut. The caller holds ``_KEYS_LOCK``."""
    if not account.get("profile") or not account.get("sid"):
        raise HostingError("account_unreadable", "this account's profile folder could not be read", 503)
    current = win_hosting.read_user_keys(account)
    if "error" in current:
        raise HostingError("keys_unreadable", f"the key file could not be read: {current['error']}", 409)
    data, aside = current["data"], ""
    if current.get("problem") and data:
        aside = str(_set_aside(pathlib.Path(account["profile"]) / ".ssh", data, account["sid"]))
        data = None
    written = win_hosting.normalise_keys(data, add=line)
    if written["changed"]:  # always so after a set-aside: the new file starts empty
        _replace_user_keys(account, written["data"])
    return {"sha": written["added_sha"], "set_aside": aside}


def _remove_user_keys(account: dict, shas: list[str]) -> bool:
    """Remove exactly the listed lines from this account's own key file; whether that succeeded."""
    current = win_hosting.read_user_keys(account)
    if "error" in current:
        return False
    written = win_hosting.normalise_keys(current["data"], remove_sha=set(shas))
    if written["changed"]:
        try:
            _replace_user_keys(account, written["data"])
        except HostingError:
            return False
    return True


def _write_and_record(root: Any, sid: str, line: str) -> dict:
    """Write this account's key and record it, as one step under the key lock."""
    with _KEYS_LOCK:
        written = _write_user_key(win_hosting.read_account(), line)
        _record_user_key(root, sid, written)
    return written


# --- operations -------------------------------------------------------------------------------------------------------

class _Operations:
    """One Setup, Undo or key authorization at a time; the latest stays readable until the next starts. In memory:
    a restart forgets it, and the receipt in the state file is the durable record."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.idle = threading.Event()
        self.idle.set()
        self.current: dict | None = None
        self.view: dict | None = None
        self._live_id: str = ""

    def claim(self) -> None:
        """Reserve the one slot atomically before reading the computer or cleaning earlier stage folders."""
        with self.lock:
            if not self.idle.is_set():
                raise HostingError("setup_running", "another Windows hosting step is still running", 409)
            self.view = None
            self.idle.clear()

    def release(self) -> None:
        """Free a slot claimed by a synchronous step or one that stopped before launching a worker."""
        with self.lock:
            self.view = None
            self._live_id = ""
            self.idle.set()

    def active_id(self) -> str:
        with self.lock:
            return self._live_id

    def launch(self, kind: str, view: dict | None, work: Callable[[dict], None]) -> str:
        """Hand a claimed slot to one worker thread; the worker's ``finally`` frees it."""
        with self.lock:
            op = {"id": uuid.uuid4().hex[:16], "kind": kind, "state": "running", "outcome": "", "actions": [],
                  "error_code": 0, "error": ""}
            self.current, self.view, self._live_id = op, view, op["id"]
        try:
            threading.Thread(target=self._run, args=(op, work), name=f"windows-hosting-{kind}", daemon=True).start()
        except Exception:
            self.release()
            raise
        return op["id"]

    def _run(self, op: dict, work: Callable[[dict], None]) -> None:
        try:
            work(op)
        except HostingError as exc:
            _set(op, state="failed", outcome=exc.code, error=exc.message)
        except Exception as exc:
            log.warning("Windows hosting %s stopped: %s", op["kind"], exc, exc_info=True)
            _set(op, state="failed", outcome="unknown", error=str(exc)[:500])
        finally:
            with self.lock:
                if op["state"] == "running":
                    op.update(state="failed", outcome="unknown")
                self.view = None
                self._live_id = ""
                self.idle.set()

    def snapshot(self) -> dict | None:
        with self.lock:
            return None if self.current is None else json.loads(json.dumps(self.current))


_OPS = _Operations()


def _set(op: dict, **fields: Any) -> None:
    with _OPS.lock:
        op.update(fields)


def operation_view() -> dict | None:
    """The latest operation: ``{"id", "kind", "state", "outcome", "actions", "error_code", "error"}``."""
    return _OPS.snapshot()


def running_view() -> dict | None:
    """The readiness an operation started from, while it runs (the status answers it instead of probing again)."""
    with _OPS.lock:
        return None if _OPS.idle.is_set() else _OPS.view


def wait_operation(timeout: float) -> bool:
    return _OPS.idle.wait(timeout)


def _supported_view(root: Any) -> dict:
    view = win_hosting.detect(root)
    if not view.get("supported"):
        raise HostingError("windows_hosting_unsupported", "Windows hosting is available only on Windows", 501)
    if not (view.get("account") or {}).get("sid"):
        raise HostingError("account_unreadable", "this Windows account could not be read", 503)
    return view


def _rows(actions: Any, order: list[str]) -> list[dict]:
    reported = actions if isinstance(actions, dict) else {}
    names = [name for name in order if name in reported] + [name for name in reported if name not in order]
    return [{"name": str(name)[:64], "result": str(reported[name])[:64]} for name in names]


def _still_missing(view: dict, plan: dict) -> list[str]:
    items = {item.get("id"): item for item in view.get("items", [])}
    left = [action for action in plan["actions"] if action in _ITEM_OF_ACTION
            and items.get(_ITEM_OF_ACTION[action], {}).get("state") == "missing"]
    offered = {entry.get("id") for entry in items.get("network_category", {}).get("offer") or []}
    return left + (["network_private"] if offered & {network["id"] for network in plan["networks"]} else [])


def _key_row(written: dict) -> dict:
    result = "applied:set_aside" if written["set_aside"] else "applied" if written["sha"] else "already"
    return {"name": "user_key", "result": result}


def _run_setup(root: Any, op: dict, plan: dict) -> None:
    """The elevated steps first; the account's own key only after their result was recorded, so a cancelled, blocked
    or refused prompt writes nothing. A plan with no step ends as ``nothing_to_do`` without asking Windows."""
    rows, result = [], {}
    if not plan["actions"] and not plan["user_key"]:
        _set(op, state="done", outcome="nothing_to_do", actions=[])
        return
    if plan["actions"]:
        run = _elevate(root, op["id"], "setup", plan["params"], plan["target_sid"])
        if run["outcome"] or run["result"] is None:
            _set(op, state="failed", outcome=run["outcome"] or "unknown", error_code=run["code"])
            return
        result = run["result"]
        rows = _rows(result.get("actions"), plan["actions"])
        _set(op, actions=rows)
        if run["unrecorded"]:
            _set(op, state="failed", outcome="unknown", error=f"the result could not be recorded: {run['unrecorded']}"[:500])
            return
        reported = result.get("outcome")
        if reported not in ("applied", "incomplete"):
            named = reported if reported in ("script_tampered", "capability_install_failed", "changed_since_check",
                                             "error") else "unknown"
            _set(op, state="failed", outcome=named, error=str(result.get("error") or "")[:500])
            return
    if plan["user_key"]:
        rows = [*rows, _key_row(_write_and_record(root, plan["target_sid"], plan["key_line"]))]
        _set(op, actions=rows)
    left = _still_missing(win_hosting.detect(root), plan)
    errors = result.get("errors") if isinstance(result.get("errors"), dict) else {}
    if result.get("outcome") == "incomplete" or left:
        _set(op, state="failed", outcome="incomplete", error="; ".join([*left, *map(str, errors.values())])[:500])
    else:
        _set(op, state="done", outcome="applied")


def _undo_clean(result: dict) -> bool:
    """Undo put everything back: it says so, reports no error and finds no difference in what it read again."""
    return result.get("outcome") == "undone" and not result.get("error") and not result.get("errors") \
        and result.get("differences") == {}


def _run_undo(root: Any, op: dict, params: dict, elevated: bool) -> None:
    """The elevated part (when the receipt records one), then the account's own key lines; the receipt goes only
    after both put everything back."""
    rows: list[dict] = []
    if elevated:
        run = _elevate(root, op["id"], "undo", params, params["target_sid"])
        result = run["result"]
        if run["outcome"] or result is None:
            _set(op, state="failed", outcome=run["outcome"] or "unknown", error_code=run["code"])
            return
        rows = _rows(result.get("actions"), [])
        found = result.get("differences")
        _set(op, actions=rows, differences=sorted(map(str, found))[:32] if isinstance(found, dict) else [])
        if not _undo_clean(result):
            errors = result.get("errors") if isinstance(result.get("errors"), dict) else {}
            reported = result.get("outcome")
            _set(op, state="failed", outcome=reported if reported in ("error", "script_tampered") else "undo_incomplete",
                 error="; ".join(str(text) for text in (result.get("error"), *errors.values()) if text)[:500])
            return
    with _KEYS_LOCK:
        receipt = win_hosting.load_state(root)["receipt"]
        if receipt is None or _receipt_problem(receipt, params["target_sid"]):
            _set(op, state="failed", outcome="receipt_invalid", error="the setup record changed while Undo ran")
            return
        if users := list(receipt["key_lines_added"]["user"]):
            removed = _remove_user_keys(win_hosting.read_account(), users)
            rows = [*rows, {"name": "user_key", "result": "applied" if removed else "failed"}]
            if not removed:
                _set(op, actions=rows, differences=["user_key_lines"], state="failed", outcome="undo_incomplete")
                return
        win_hosting.update_state(root, lambda state: {"receipt": None})
    _set(op, actions=rows, state="done", outcome="undone")


def _checked_key(key: Any) -> dict | None:
    return None if key in (None, "") else win_hosting.validate_key(key)


def _refuse_unwritable(view: dict) -> None:
    """Refuse (409, before any prompt or write) a key for a file Setup does not write for this account."""
    account = view.get("account") or {}
    found = account.get("key_file")
    if found == ("administrators" if account.get("is_admin_target") else "own"):
        return
    if found == "unknown":
        raise HostingError("key_file_unknown", "which file sshd reads this account's keys from could not be read "
                           "without an administrator; Copy commands show where the key goes", 409)
    raise HostingError("custom_key_file", "sshd reads this account's keys from a file Setup does not write; Copy "
                       "commands name it", 409)


def _validate_interfaces(interfaces: Any) -> list[str]:
    if not isinstance(interfaces, (list, tuple)) or len(interfaces) > 64 or not all(
            isinstance(entry, str) and win_hosting.NETWORK_ID.fullmatch(entry) for entry in interfaces):
        raise HostingError("invalid_request",
                           '"interfaces" must be a list of at most 64 network profile id strings', 400)
    return list(interfaces)


def start_setup(root: Any, *, key: Any = "", interfaces: Any = ()) -> dict:
    """Start one Setup press in a worker thread: ``{"operation_id", "comment_dropped"}``."""
    _OPS.claim()
    launched = False
    try:
        checked = _checked_key(key)
        valid_interfaces = _validate_interfaces(interfaces)
        view = _supported_view(root)
        if checked:
            _refuse_unwritable(view)
        if _reconcile(root, view["account"]["sid"]):
            view = _supported_view(root)
        plan = plan_setup(view, key_line=checked["line"] if checked else "", interfaces=valid_interfaces)
        op_id = _OPS.launch("setup", view, lambda op: _run_setup(root, op, plan))
        launched = True
        return {"operation_id": op_id, "comment_dropped": bool(checked and checked["comment_dropped"])}
    finally:
        if not launched:
            _OPS.release()


def start_undo(root: Any) -> str:
    """Start Undo of the recorded setup; ``receipt_missing`` or ``receipt_invalid`` (409) before any elevation. A
    record of the account's own key lines alone is undone without a prompt."""
    _OPS.claim()
    launched = False
    try:
        sid = win_hosting.read_account().get("sid", "")
        _reconcile(root, sid)
        state = win_hosting.load_state(root)
        if not state["readable"]:
            raise HostingError("state_unreadable", "the hosting state file could not be read", 503)
        if state["receipt"] is None:
            raise HostingError("receipt_missing", "there is no setup by Ouroboros to undo", 409)
        params = undo_params(state["receipt"], sid)
        elevated = _elevated_part(state["receipt"])
        op_id = _OPS.launch("undo", None, lambda op: _run_undo(root, op, params, elevated))
        launched = True
        return op_id
    finally:
        if not launched:
            _OPS.release()


def authorize_key(root: Any, key: Any) -> tuple[int, dict]:
    """Authorize one pasted key: for an administrator account one elevated step (202 with its operation id); for a
    standard account a write of its own key file, unelevated (200). Both answer ``comment_dropped`` and refuse (409)
    before any change when sshd reads this account's keys from a file Setup does not write."""
    _OPS.claim()
    launched = False
    try:
        checked = win_hosting.validate_key(key)
        view = _supported_view(root)
        _refuse_unwritable(view)
        sid = view["account"]["sid"]
        _reconcile(root, sid)
        if view["account"].get("is_admin_target"):
            plan = plan_setup(view, key_line=checked["line"], only=("admin_key",))
            op_id = _OPS.launch("authorize_key", view, lambda op: _run_setup(root, op, plan))
            launched = True
            return 202, {"operation_id": op_id, "comment_dropped": checked["comment_dropped"]}
        written = _write_and_record(root, sid, checked["line"])
        pending = {item["id"] for item in win_hosting.pending_items(view)}
        return 200, {"written": bool(written["sha"]), "comment_dropped": checked["comment_dropped"],
                     "needs_setup": bool(pending & {"server_installed", "service_running_auto", "firewall_rule",
                                                    "account_allowed"}),
                     "set_aside": pathlib.Path(written["set_aside"]).name if written["set_aside"] else ""}
    finally:
        if not launched:
            _OPS.release()


def copy_text(root: Any, *, key: Any = "", interfaces: Any = ()) -> dict:
    """The Copy commands for this computer's missing steps; changes nothing."""
    checked = _checked_key(key)
    valid_interfaces = _validate_interfaces(interfaces)
    plan = plan_setup(_supported_view(root), key_line=checked["line"] if checked else "", interfaces=valid_interfaces)
    return {"text": script.copy_commands(plan), "comment_dropped": bool(checked and checked["comment_dropped"])}
