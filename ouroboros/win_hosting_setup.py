"""Windows hosting Setup, Undo and key authorization: what one press changes and how its outcome is judged.

``plan_setup`` turns the readiness view (``win_hosting``) into the elevated actions this server's ownership allows.
The medium-integrity process stages the constant script of ``win_hosting_script`` with its params under
``state/win_hosting_stage/<id>``, starts it once through the Windows ``runas`` verb (one UAC prompt, titled Windows
PowerShell), reads the result back from a file this account created and owns, keeps the receipt in the hosting
state file and judges the outcome by observing the computer again. Undo runs only from a receipt that passed every
check, before any prompt. A standard account's own key file is written without elevation. One operation runs at a
time in a worker thread; its view stays in memory until the next one starts, and the receipt is the durable record.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import pathlib
import re
import shutil
import sys
import threading
import uuid
from typing import Any, Callable

from ouroboros import win_hosting
from ouroboros import win_hosting_script as script
from ouroboros.utils import utc_now_iso
from ouroboros.win_hosting import HostingError

log = logging.getLogger(__name__)

STAGE_DIR = "win_hosting_stage"
_IS_WINDOWS = sys.platform == "win32"
_ITEM_OF_ACTION = {"install_capability": "server_installed", "service": "service_running_auto",
                   "firewall": "firewall_rule", "add_585": "account_allowed", "admin_key": "key_authorized",
                   "password_off": "password_login_off"}
_USER_SID = re.compile(r"S-1-(5-21|12-1)(-\d{1,10}){4}")
_SHA = re.compile(r"[0-9a-f]{64}")


# --- plan, receipt and Undo params ------------------------------------------------------------------------------------

def plan_setup(view: dict, *, key_line: str = "", interfaces: Any = (), only: tuple | None = None) -> dict:
    """What one Setup press would change: the elevated ``actions`` (only what is missing, only what this server's
    ownership allows), their ``params``, whether the account's own key file is written unelevated, and the steps a
    server set up outside Ouroboros leaves to the owner (``manual``)."""
    items = {item.get("id"): item for item in view.get("items", [])}
    account, server = view.get("account") or {}, view.get("server") or {}
    ownership = server.get("ownership", "unknown_needs_admin")
    editable = ownership in ("ours", "adoptable", "absent")
    own = ownership == "absent" or (ownership == "ours" and bool(server.get("own_install")))
    admin = bool(account.get("is_admin_target"))

    def missing(name: str) -> bool:
        return items.get(name, {}).get("state") == "missing"

    ticked = {i for i in interfaces if isinstance(i, int) and not isinstance(i, bool)}
    offer = (items.get("network_category", {}).get("offer") or []) if missing("network_category") else []
    chosen = [entry["index"] for entry in offer if entry.get("index") in ticked]
    wanted = {"install_capability": ownership == "absent",
              "service": ownership == "absent" or (editable and missing("service_running_auto")),
              "firewall": ownership == "absent" or (editable and missing("firewall_rule")),
              "network_private": bool(chosen),
              "add_585": missing("account_allowed") and items["account_allowed"].get("code") == "not_in_openssh_users",
              "admin_key": bool(key_line) and admin,
              "password_off": own and (ownership == "absent" or missing("password_login_off"))}
    actions = [name for name in script.ELEVATED_ACTIONS if wanted[name] and (only is None or name in only)]
    key_b64 = base64.b64encode(key_line.encode("ascii")).decode("ascii") if key_line else ""
    params = {"version": 1, "kind": "setup", "actions": actions, "target_sid": str(account.get("sid", "")),
              "is_admin_target": admin, "key_b64": key_b64 if "admin_key" in actions else "",
              "interfaces": chosen if "network_private" in actions else []}
    return {"actions": actions, "params": params, "target_sid": params["target_sid"], "key_line": key_line,
            "key_b64": key_b64, "interfaces": params["interfaces"], "ownership": ownership, "own_install": own,
            "user_key": bool(key_line) and not admin and (only is None or "user_key" in only),
            "foreign": ownership == "foreign", "paths": win_hosting.windows_paths(),
            "manual": [name for name in ("service_running_auto", "firewall_rule") if not editable and missing(name)]}


_BASELINE = ("capability_installed_by_us", "service_existed", "start_type_before", "status_before", "rule_existed",
             "rule_enabled_before", "rule_profile_before", "admin_keys_existed")
_RECEIPT_KEYS = frozenset({"version", "op", "at", "target_sid", "server", "own_install", "rule_name", "network_before",
                           "group_added", "key_lines_added", "config_lines_added", "sshd_config_sha256_before",
                           "sshd_config_sha256_after", *_BASELINE})
_START_TYPES = ("Automatic", "Manual", "Disabled", "Boot", "System")
_STATUSES = ("Running", "Stopped", "Paused", "StartPending", "StopPending", "ContinuePending", "PausePending")


def _receipt_problem(receipt: Any, account_sid: str) -> str:
    """Why a stored receipt cannot drive Undo; ``""`` when every field has its expected shape."""
    if not isinstance(receipt, dict) or set(receipt) != _RECEIPT_KEYS:
        return "it holds unexpected fields"
    if type(receipt["version"]) is not int or receipt["version"] != 1 or receipt["op"] != "setup" \
            or not isinstance(receipt["at"], str) or len(receipt["at"]) > 64:
        return "it is not a setup record of this version"
    sid = receipt["target_sid"]
    if not (isinstance(sid, str) and _USER_SID.fullmatch(sid) and sid == account_sid):
        return "it names another account"
    if receipt["server"] not in ("installed", "adopted", "foreign") or receipt["rule_name"] != script.RULE_NAME:
        return "it names another server or firewall rule"
    flags = ("own_install", "capability_installed_by_us", "service_existed", "rule_existed", "group_added",
             "admin_keys_existed")
    if not all(isinstance(receipt[name], bool) for name in flags) or not (
            receipt["rule_enabled_before"] is None or isinstance(receipt["rule_enabled_before"], bool)):
        return "a yes/no field holds something else"
    if not (receipt["start_type_before"] is None or receipt["start_type_before"] in _START_TYPES) or not (
            receipt["status_before"] is None or receipt["status_before"] in _STATUSES):
        return "the service's earlier state is not a service state"
    profiles = receipt["rule_profile_before"]
    if not (profiles is None or (isinstance(profiles, list) and 0 < len(profiles) <= 4 and all(
            p in ("Domain", "Private", "Public", "Any") for p in profiles))):
        return "the firewall rule's earlier profile is not a profile"
    networks = receipt["network_before"]
    if not (isinstance(networks, list) and len(networks) <= 64 and all(
            isinstance(n, dict) and set(n) == {"index", "alias", "category"} and type(n["index"]) is int
            and 0 <= n["index"] < 2 ** 31 and isinstance(n["alias"], str) and len(n["alias"]) <= 256
            and n["category"] in ("Public", "Private") for n in networks)):
        return "a network entry is not an interface and a Public or Private category"
    keys = receipt["key_lines_added"]
    if not (isinstance(keys, dict) and set(keys) == {"admin", "user"} and all(
            isinstance(keys[side], list) and len(keys[side]) <= 256
            and all(isinstance(sha, str) and _SHA.fullmatch(sha) for sha in keys[side]) for side in keys)):
        return "a key entry is not a SHA-256 of a key line"
    if receipt["config_lines_added"] not in ([], list(script.CONFIG_BLOCK)):
        return "its configuration lines are not the ones Setup adds"
    if not all(receipt[name] == "" or (isinstance(receipt[name], str) and _SHA.fullmatch(receipt[name]))
               for name in ("sshd_config_sha256_before", "sshd_config_sha256_after")):
        return "a configuration hash is not a SHA-256"
    return ""


def undo_params(receipt: Any, account_sid: str) -> dict:
    """The Undo params from a receipt that passed every check; ``receipt_invalid`` (409) before any elevation."""
    if why := _receipt_problem(receipt, account_sid):
        raise HostingError("receipt_invalid", f"the stored setup record cannot be undone: {why}", 409)
    return {"version": 1, "kind": "undo", "target_sid": receipt["target_sid"],
            "server_changes": receipt["server"] in ("installed", "adopted"),
            **{name: receipt[name] for name in _BASELINE}, "group_added": receipt["group_added"],
            "network_before": [{"index": n["index"], "category": n["category"]} for n in receipt["network_before"]],
            "key_sha_admin": list(receipt["key_lines_added"]["admin"]),
            "remove_config_block": bool(receipt["config_lines_added"]),
            "sshd_config_sha256_after": receipt["sshd_config_sha256_after"]}


def _merge_receipt(previous: dict | None, result: dict, *, target_sid: str, ownership: str, user_sha: str) -> dict:
    """The receipt after one Setup: the earliest baseline wins, so Undo returns to the computer before Ouroboros."""
    base = result.get("baseline") if isinstance(result.get("baseline"), dict) else {}
    networks = [{"index": n.get("index"), "alias": n.get("alias"), "category": n.get("category")}
                for n in base.get("network_before") or [] if isinstance(n, dict)]
    receipt = {"version": 1, "op": "setup", "at": utc_now_iso("seconds"), "target_sid": target_sid,
               **{name: base.get(name) for name in _BASELINE}, "rule_name": script.RULE_NAME,
               "network_before": networks, "group_added": base.get("group_added"),
               "key_lines_added": {"admin": list(result.get("key_lines_added") or []),
                                   "user": [user_sha] if user_sha else []},
               "config_lines_added": list(result.get("config_lines_added") or []),
               "sshd_config_sha256_before": result.get("sshd_config_sha256_before", ""),
               "sshd_config_sha256_after": result.get("sshd_config_sha256_after", "")}
    own = bool(base.get("own_install") or base.get("capability_installed_by_us"))
    if previous and previous.get("target_sid") == target_sid and not _receipt_problem(previous, target_sid):
        receipt.update({name: previous[name] for name in _BASELINE})
        receipt["capability_installed_by_us"] = previous["capability_installed_by_us"] or bool(
            base.get("capability_installed_by_us"))
        seen = {n["index"] for n in previous["network_before"]}
        receipt["network_before"] = previous["network_before"] + [n for n in networks if n["index"] not in seen]
        receipt["group_added"] = previous["group_added"] or bool(base.get("group_added"))
        for side, added in receipt["key_lines_added"].items():
            older = previous["key_lines_added"][side]
            receipt["key_lines_added"][side] = older + [sha for sha in added if sha not in older]
        receipt["config_lines_added"] = previous["config_lines_added"] or receipt["config_lines_added"]
        receipt["sshd_config_sha256_before"] = previous["sshd_config_sha256_before"]
        own = own or previous["own_install"]
    receipt["own_install"] = own
    receipt["server"] = "installed" if own else "adopted" if ownership in ("ours", "adoptable", "absent") else "foreign"
    return receipt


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


def _write_new(path: pathlib.Path, data: bytes) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


def stage_files(stage_dir: Any, kind: str, params: dict) -> dict:
    """Write the constant script (UTF-8 with BOM), its params and an empty result file into ``stage_dir``; return the
    bootstrap that checks both by SHA-256. On Windows the result file is owned by the target account (named, since an
    elevated creator's default owner is Administrators) and also lets Administrators write it, so an administrator
    approving for a standard account can answer."""
    stage = pathlib.Path(stage_dir)
    script_bytes = b"\xef\xbb\xbf" + {"setup": script.SETUP_PS, "undo": script.UNDO_PS}[kind].encode("utf-8")
    params_bytes = json.dumps(params, sort_keys=True, separators=(",", ":")).encode("ascii")
    for name, data in (("script.ps1", script_bytes), ("params.json", params_bytes), ("result.json", b"")):
        _write_new(stage / name, data)
    if _IS_WINDOWS:
        sid = params["target_sid"]
        _set_security(stage / "result.json", f"O:{sid}D:P(A;;FA;;;{sid})(A;;FA;;;SY)(A;;0x1301bf;;;BA)")
    script_sha, params_sha = (hashlib.sha256(data).hexdigest() for data in (script_bytes, params_bytes))
    return {"bootstrap": script.bootstrap(str(stage), script_sha, params_sha), "script_sha256": script_sha,
            "params_sha256": params_sha}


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


def _result_custody_problem(fd: int, user_sid: str) -> str:
    """Why the result file cannot be trusted: owned by another account, or open to anyone besides this account,
    SYSTEM and Administrators. ``""`` when it can."""
    if not _IS_WINDOWS:
        return "" if os.fstat(fd).st_uid == os.getuid() else "the result file is owned by another account"
    from ouroboros.platform_tcp_owner import _handle_security, private_dacl_problem

    owner, acl = _handle_security(fd)
    user = win_hosting.sid_bytes(user_sid)
    if owner != user:
        return "the result file is not owned by this account"
    trusted = {user, win_hosting.sid_bytes(script.SID_SYSTEM), win_hosting.sid_bytes(script.SID_ADMINS)}
    why = private_dacl_problem(acl, trusted)
    return f"the result file {why}" if why else ""


def _read_result(stage: pathlib.Path, user_sid: str) -> dict | None:
    """The elevated script's complete result, read as this account; ``None`` when absent, partial or foreign."""
    from ouroboros import confined_files

    try:
        handle, _observed = confined_files.open_regular_file(stage, "result.json")
        with handle:
            if problem := _result_custody_problem(handle.fileno(), user_sid):
                log.warning("Windows hosting result not used: %s", problem)
                return None
            document = json.loads(handle.read(1 << 20))
    except (OSError, ValueError) as exc:
        log.warning("Windows hosting result unreadable: %s", exc)
        return None
    return document if isinstance(document, dict) and document.get("complete") is True else None


def _elevate(root: Any, op_id: str, kind: str, params: dict, sid: str) -> tuple[str, dict | None, int]:
    """Stage, launch and read back one elevated run: ``(launch outcome or "", result, Win32 error)``. The stage
    folder is removed afterwards, with any a stopped server left behind."""
    parent = pathlib.Path(root) / "state" / STAGE_DIR
    parent.mkdir(parents=True, exist_ok=True)
    for stale in parent.iterdir():
        shutil.rmtree(stale, ignore_errors=True)
    stage = parent / op_id
    stage.mkdir(mode=0o700)
    try:
        if _IS_WINDOWS:
            _set_security(stage, f"D:P(A;OICI;FA;;;{sid})(A;OICI;FA;;;SY)(A;OICI;0x1200a9;;;BA)")
        staged = stage_files(stage, kind, params)
        launch = _launch_elevated(stage, staged["bootstrap"])
        if launch.get("error"):
            return _launch_outcome(int(launch["error"])), None, int(launch["error"])
        return "", _read_result(stage, sid), 0
    finally:
        shutil.rmtree(stage, ignore_errors=True)


# --- the account's own key file (no elevation) ------------------------------------------------------------------------

def _replace_user_keys(account: dict, data: bytes) -> None:
    """Replace this account's own authorized_keys with ``data``: owned by the account, writable only by the account,
    SYSTEM and Administrators (what sshd's StrictModes accepts)."""
    folder = pathlib.Path(account["profile"]) / ".ssh"
    temp = folder / f".authorized_keys.tmp.{uuid.uuid4().hex[:8]}"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        _write_new(temp, data)
        if _IS_WINDOWS:
            sid = account["sid"]
            _set_security(temp, f"O:{sid}D:P(A;;FA;;;{sid})(A;;FA;;;SY)(A;;FA;;;BA)")
        os.replace(temp, folder / "authorized_keys")
    except OSError as exc:
        raise HostingError("keys_write_failed", f"the key file could not be written: {exc}", 409) from None
    finally:
        try:
            temp.unlink()
        except OSError:
            pass


def _write_user_key(account: dict, line: str) -> str:
    """Add ``line`` to this account's own key file; the added line's SHA-256, ``""`` when it was already there. A file
    whose ownership or access sshd would refuse is rewritten with the same lines."""
    if not account.get("profile") or not account.get("sid"):
        raise HostingError("account_unreadable", "this account's profile folder could not be read", 503)
    current = win_hosting.read_user_keys(account)
    if "error" in current:
        raise HostingError("keys_unreadable", f"the key file could not be read: {current['error']}", 409)
    written = win_hosting.normalise_keys(current["data"], add=line)
    if written["changed"]:
        _replace_user_keys(account, written["data"])
    elif current.get("problem"):
        lines = win_hosting.decode_key_lines(current["data"])
        _replace_user_keys(account, "".join(f"{kept}\r\n" for kept in lines).encode("ascii", "replace"))
    return written["added_sha"]


def _record_user_key(root: Any, sha: str) -> None:
    """Add a key line written for this account to an existing receipt, so Undo removes it too."""
    def change(state: dict) -> tuple | None:
        receipt = state["receipt"]
        lines = (receipt or {}).get("key_lines_added")
        if not isinstance(lines, dict) or not isinstance(lines.get("user"), list) or sha in lines["user"]:
            return None
        return state["hosting"], {**receipt, "key_lines_added": {**lines, "user": [*lines["user"], sha]}}

    win_hosting.update_state(root, change)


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

    def check(self) -> None:
        if not self.idle.is_set():
            raise HostingError("setup_running", "another Windows hosting step is still running", 409)

    def start(self, kind: str, view: dict | None, work: Callable[[dict], None]) -> str:
        with self.lock:
            self.check()
            op = {"id": uuid.uuid4().hex[:16], "kind": kind, "state": "running", "outcome": "", "actions": [],
                  "error_code": 0, "error": ""}
            self.current, self.view = op, view
            self.idle.clear()
        threading.Thread(target=self._run, args=(op, work), name=f"windows-hosting-{kind}", daemon=True).start()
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
            if op["state"] == "running":
                _set(op, state="failed", outcome="unknown")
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
    offered = {entry.get("index") for entry in items.get("network_category", {}).get("offer") or []}
    return left + (["network_private"] if offered & set(plan["interfaces"]) else [])


def _run_setup(root: Any, op: dict, plan: dict) -> None:
    sid, user_sha, user_rows = plan["target_sid"], "", []
    if plan["user_key"]:
        user_sha = _write_user_key(win_hosting.read_account(), plan["key_line"])
        user_rows = [{"name": "user_key", "result": "applied" if user_sha else "already"}]
        if user_sha:
            _record_user_key(root, user_sha)
    if not plan["actions"]:
        _set(op, actions=user_rows, state="done", outcome="applied")
        return
    outcome, result, code = _elevate(root, op["id"], "setup", plan["params"], sid)
    if outcome or result is None:
        _set(op, actions=user_rows, state="failed", outcome=outcome or "unknown", error_code=code)
        return
    _set(op, actions=_rows(result.get("actions"), plan["actions"]) + user_rows)
    reported = result.get("outcome")
    if reported not in ("applied", "incomplete"):
        named = reported if reported in ("script_tampered", "capability_install_failed", "error") else "unknown"
        _set(op, state="failed", outcome=named, error=str(result.get("error") or "")[:500])
        return
    receipt: dict = {}

    def merge(state: dict) -> tuple | None:
        receipt.update(_merge_receipt(state["receipt"], result, target_sid=sid, ownership=plan["ownership"],
                                      user_sha=user_sha))
        return None if _receipt_problem(receipt, sid) else (state["hosting"], receipt)

    win_hosting.update_state(root, merge)
    if why := _receipt_problem(receipt, sid):
        _set(op, state="failed", outcome="unknown", error=f"the result could not be recorded: {why}")
        return
    left = _still_missing(win_hosting.detect(root), plan)
    if reported == "incomplete" or left:
        errors = result.get("errors") if isinstance(result.get("errors"), dict) else {}
        _set(op, state="failed", outcome="incomplete", error="; ".join([*left, *map(str, errors.values())])[:500])
    else:
        _set(op, state="done", outcome="applied")


def _run_undo(root: Any, op: dict, params: dict, user_shas: list[str]) -> None:
    outcome, result, code = _elevate(root, op["id"], "undo", params, params["target_sid"])
    if outcome or result is None or not isinstance(result.get("differences"), dict):
        _set(op, state="failed", outcome=outcome or "unknown", error_code=code)
        return
    differences = sorted(map(str, result["differences"]))
    rows = _rows(result.get("actions"), [])
    if not differences and user_shas:
        removed = _remove_user_keys(win_hosting.read_account(), user_shas)
        rows.append({"name": "user_key", "result": "applied" if removed else "failed"})
        differences += [] if removed else ["user_key_lines"]
    _set(op, actions=rows, differences=differences[:32])
    if differences:
        _set(op, state="failed", outcome="undo_incomplete")
        return
    win_hosting.update_state(root, lambda state: (state["hosting"], None))
    _set(op, state="done", outcome="undone")


def _checked_key(key: Any) -> dict | None:
    return None if key in (None, "") else win_hosting.validate_key(key)


def start_setup(root: Any, *, key: Any = "", interfaces: Any = ()) -> dict:
    """Start one Setup press in a worker thread: ``{"operation_id", "comment_dropped"}``."""
    _OPS.check()
    checked = _checked_key(key)
    view = _supported_view(root)
    plan = plan_setup(view, key_line=checked["line"] if checked else "", interfaces=interfaces)
    return {"operation_id": _OPS.start("setup", view, lambda op: _run_setup(root, op, plan)),
            "comment_dropped": bool(checked and checked["comment_dropped"])}


def start_undo(root: Any) -> str:
    """Start Undo of the recorded setup; ``receipt_missing`` or ``receipt_invalid`` (409) before any elevation."""
    _OPS.check()
    state = win_hosting.load_state(root)
    if not state["readable"]:
        raise HostingError("state_unreadable", "the hosting state file could not be read", 503)
    if state["receipt"] is None:
        raise HostingError("receipt_missing", "there is no setup by Ouroboros to undo", 409)
    params = undo_params(state["receipt"], win_hosting.read_account().get("sid", ""))
    users = list(state["receipt"]["key_lines_added"]["user"])
    return _OPS.start("undo", None, lambda op: _run_undo(root, op, params, users))


def authorize_key(root: Any, key: Any) -> tuple[int, dict]:
    """Authorize one pasted key: for an administrator account one elevated step (202 with its operation id); for a
    standard account a write of its own key file, unelevated (200)."""
    _OPS.check()
    checked = win_hosting.validate_key(key)
    view = _supported_view(root)
    if view["account"].get("is_admin_target"):
        plan = plan_setup(view, key_line=checked["line"], only=("admin_key",))
        return 202, {"operation_id": _OPS.start("authorize_key", view, lambda op: _run_setup(root, op, plan))}
    sha = _write_user_key(win_hosting.read_account(), checked["line"])
    if sha:
        _record_user_key(root, sha)
    pending = {item["id"] for item in win_hosting.pending_items(view)}
    return 200, {"written": bool(sha), "comment_dropped": checked["comment_dropped"],
                 "needs_setup": bool(pending & {"server_installed", "service_running_auto", "firewall_rule",
                                                "account_allowed"})}


def copy_text(root: Any, *, key: Any = "", interfaces: Any = ()) -> dict:
    """The Copy commands for this computer's missing steps; changes nothing."""
    checked = _checked_key(key)
    plan = plan_setup(_supported_view(root), key_line=checked["line"] if checked else "", interfaces=interfaces)
    return {"text": script.copy_commands(plan), "comment_dropped": bool(checked and checked["comment_dropped"])}
