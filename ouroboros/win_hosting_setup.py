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
import contextlib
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
from typing import Any, Callable, Iterator

from ouroboros import win_hosting, win_hosting_copy
from ouroboros import win_hosting_script as script
from ouroboros.utils import utc_now_iso
from ouroboros.win_hosting import HostingError

log = logging.getLogger(__name__)

STAGE_DIR = "win_hosting_stage"
# In the stage folder while a removal of this account's own key lines is under way (``_forget_then_remove``).
REMOVAL_NOTE = "own-key-removal.json"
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
              "expect": {"service_exists": server.get("service_exists"), "config_sha256": server.get("config_sha256"),
                         "admin_keys_exists": server.get("admin_keys_exists")}}
    return {"actions": actions, "params": params, "target_sid": params["target_sid"], "key_line": key_line,
            "key_b64": key_b64, "networks": params["networks"], "ownership": ownership, "own_install": own,
            "user_key": bool(key_line) and not admin and writable and (only is None or "user_key" in only),
            "key_by_hand": bool(key_line) and not writable, "key_file": str(account.get("key_file") or "unknown"),
            "key_file_value": str(account.get("key_file_value") or ""), "login_name": str(account.get("name") or ""),
            "key_file_by_match": bool(account.get("key_file_by_match")), "is_admin_target": admin,
            "foreign": ownership == "foreign", "paths": win_hosting.windows_paths(),
            "manual": [name for name in ("service_running_auto", "firewall_rule") if not editable and missing(name)]}


_RECEIPT_KEYS = frozenset({"version", "op", "at", "target_sid", "rule_name", "server", "own_install", "installed",
                           "service_before", "rule_created", "rule_before", "rule_scope_sha256", "rule_after",
                           "network_before",
                           "group_added",
                           "key_lines_added", "admin_keys_existed", "config_lines_added",
                           "sshd_config_sha256_before", "sshd_config_sha256_after"})
# The public draft of #5013 (1407d66df) stored records without the rule's scope and with ``keys_set_aside`` (key files
# it had moved aside, a path each). Such a record stays readable as stored, both fields optional: Undo leaves a rule
# whose scope it does not hold as it is, never moves those files and names both in its preview
# (``win_hosting_consent._undo_lines``); every other recorded change is undone as usual. ``rule_after`` (the rule's
# Enabled and Profile as Setup left it) is optional too: a record without it, from an earlier version, keeps the rule
# as it is the same way, since it cannot tell the rule Setup left from one whose profiles changed since.
_DRAFT_FIELD = "keys_set_aside"
_OPTIONAL = frozenset({"rule_scope_sha256", "rule_after"})
_START_TYPES = ("Automatic", "Manual", "Disabled", "Boot", "System")
_STATUSES = ("Running", "Stopped", "Paused", "StartPending", "StopPending", "ContinuePending", "PausePending")
_PROFILES = ("Domain", "Private", "Public", "Any")


def _blank_receipt(sid: str, *, own_install: bool = False) -> dict:
    """A receipt that records no change yet (``server``: untouched)."""
    return {"version": 2, "op": "setup", "at": utc_now_iso("seconds"), "target_sid": sid,
            "rule_name": script.RULE_NAME, "server": "untouched", "own_install": own_install, "installed": False,
            "service_before": None, "rule_created": False, "rule_before": None, "rule_scope_sha256": "",
            "rule_after": None, "network_before": [],
            "group_added": False, "key_lines_added": {"admin": [], "user": []}, "admin_keys_existed": None,
            "config_lines_added": [], "sshd_config_sha256_before": "",
            "sshd_config_sha256_after": ""}


def _server_changes(receipt: dict) -> bool:
    return bool(receipt["installed"] or receipt["service_before"] is not None or receipt["rule_created"]
                or receipt["rule_before"] is not None or receipt["config_lines_added"])


def _receipt_problem(receipt: Any, account_sid: str) -> str:
    """Why a stored receipt cannot drive Undo; ``""`` when every field has its expected shape and they agree."""
    fields = set(receipt) if isinstance(receipt, dict) else set()
    if not (_RECEIPT_KEYS - _OPTIONAL <= fields <= _RECEIPT_KEYS | {_DRAFT_FIELD}) \
            or not ({"rule_scope_sha256", _DRAFT_FIELD} & fields):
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
    rule, after = receipt["rule_before"], receipt.get("rule_after")
    if not all(state is None or _rule_state(state) for state in (rule, after)):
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
    aside = receipt.get(_DRAFT_FIELD, [])
    if not (isinstance(aside, list) and len(aside) <= 64
            and all(isinstance(path, str) and 0 < len(path) <= 1024 for path in aside)):
        return "a set-aside entry is not a file path"
    scope = receipt.get("rule_scope_sha256", "")
    if receipt["config_lines_added"] not in ([], list(script.CONFIG_BLOCK)):
        return "its configuration lines are not the ones Setup adds"
    if not all(value == "" or (isinstance(value, str) and _SHA.fullmatch(value))
               for value in (receipt["sshd_config_sha256_before"], receipt["sshd_config_sha256_after"], scope)):
        return "a configuration or firewall hash is not a SHA-256"
    if (scope or after is not None) and not (receipt["rule_created"] or rule is not None):
        return "it records a firewall rule's scope without a change to that rule"
    if receipt["rule_created"] and rule is not None:
        return "it records the firewall rule as both created and changed"
    if receipt["installed"] != (receipt["server"] == "installed") or (
            receipt["server"] == "untouched" and _server_changes(receipt)):
        return "its server field disagrees with the changes it records"
    if (existed is None) != (not keys["admin"]):
        return "it records administrator keys without whether their file existed, or the reverse"
    return ""


def _rule_state(state: Any) -> bool:
    """A firewall rule's Enabled and Profile as recorded: ``{"enabled": bool, "profile": [1-4 profile names]}``."""
    return isinstance(state, dict) and set(state) == {"enabled", "profile"} and isinstance(state["enabled"], bool) \
        and isinstance(state["profile"], list) and 0 < len(state["profile"]) <= 4 \
        and all(p in _PROFILES for p in state["profile"])


def undo_params(receipt: Any, account_sid: str) -> dict:
    """The Undo params from a receipt that passed every check; ``receipt_invalid`` (409) before any elevation.
    Undo puts back only what the receipt records as changed, with its earlier value."""
    if why := _receipt_problem(receipt, account_sid):
        raise HostingError("receipt_invalid", f"the stored setup record cannot be undone: {why}", 409)
    return {"version": 2, "kind": "undo", "target_sid": receipt["target_sid"], "installed": receipt["installed"],
            "service_before": receipt["service_before"], "rule_created": receipt["rule_created"],
            "rule_before": receipt["rule_before"], "rule_scope_sha256": receipt.get("rule_scope_sha256", ""),
            "rule_after": receipt.get("rule_after"),
            "networks": [{"id": n["id"], "name": n["name"], "category": n["category"]} for n in receipt["network_before"]],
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
        raise ValueError(f"the stored setup record is kept as it is: {why}")  # callers check first (RR2 A13)
    receipt = copy.deepcopy(previous) if previous is not None else _blank_receipt(target_sid)
    changes = result.get("changes") if isinstance(result.get("changes"), dict) else {}
    actions = result.get("actions") if isinstance(result.get("actions"), dict) else {}
    receipt["at"] = utc_now_iso("seconds")
    receipt["installed"] = receipt["installed"] or changes.get("installed") is True
    if receipt["service_before"] is None and not receipt["installed"]:
        receipt["service_before"] = changes.get("service_before")
    rule = changes.get("rule_before")
    if not receipt["rule_created"] and receipt["rule_before"] is None:
        receipt["rule_created"] = changes.get("rule_created") is True
        if not receipt["rule_created"] and isinstance(rule, dict):
            receipt["rule_before"] = {**rule, "profile": _as_list(rule.get("profile"))}
    if changes.get("rule_created") is True or isinstance(rule, dict):  # this run changed the rule: how it left it
        scope, after = changes.get("rule_scope_sha256"), changes.get("rule_after")
        after = {**after, "profile": _as_list(after.get("profile"))} if isinstance(after, dict) else None
        known = isinstance(scope, str) and _SHA.fullmatch(scope) and _rule_state(after)
        receipt["rule_scope_sha256"], receipt["rule_after"] = (scope, after) if known else ("", None)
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


_NO_ROOM = (f"256 earlier step folders in state/{STAGE_DIR} whose results are recorded could not be removed yet, so "
            "this result stays beside its params until one of them is")


def _once(root: Any, state: dict, step: str) -> dict | None:
    """The ``recorded_steps`` that name ``step``, the stage folder whose result this write records, in the same write
    as its record: its folder, if it outlives this (a failed removal, a restart), is never applied again. A step is
    dropped only when its folder is gone (an error reading it keeps it); ``None`` when 256 others stay, and the caller
    records nothing (``_NO_ROOM``): the result waits as an unrecorded one until a folder goes."""
    parent = pathlib.Path(root) / "state" / STAGE_DIR

    def gone(name: str) -> bool:
        try:
            os.lstat(parent / name)
        except (FileNotFoundError, NotADirectoryError):
            return True
        except OSError:
            pass
        return False

    kept = [name for name in state["recorded_steps"] if name != step and not gone(name)]
    return {"recorded_steps": kept + [step]} if len(kept) < 256 else None


def _record_setup(root: Any, result: dict, sid: str, step: str) -> str:
    """Merge one elevated Setup result (of stage folder ``step``) into the receipt once; ``""`` when recorded or
    already recorded, else why not (nothing written). ``OSError``: the state file could not be written."""
    problem: list[str] = []

    def change(state: dict) -> dict | None:
        if step in state["recorded_steps"]:
            return None
        if state["receipt"] is not None and (why := _receipt_problem(state["receipt"], sid)):
            problem.append(f"the stored setup record is kept as it is: {why}")
            return None
        receipt = _merge_result(state["receipt"], result, target_sid=sid,
                                own_install=state["installed_by_ouroboros"])
        if why := _receipt_problem(receipt, sid):
            problem.append(why)
            return None
        if (steps := _once(root, state, step)) is None:
            problem.append(_NO_ROOM)
            return None
        return {"receipt": receipt, "installed_by_ouroboros": state["installed_by_ouroboros"] or receipt["installed"],
                **steps}

    win_hosting.update_state(root, change, refuse_unreadable=True)
    return problem[0] if problem else ""


def _records_nothing(receipt: dict) -> bool:
    return not (_elevated_part(receipt) or receipt["key_lines_added"]["user"] or receipt.get(_DRAFT_FIELD))


def _record_user_key(root: Any, sid: str, written: dict, *, drop: bool = False) -> bool:
    """Add a key line about to be written for this account to the receipt (one that records no server change when
    there was none), so Undo removes that line too; with ``drop``, take it back after the write failed. Before any change: a stored record that fails its checks is kept as it is
    (``receipt_invalid``), one without room refuses (``receipt_full``) and an unreadable state file raises
    ``OSError``. Whether the line's SHA-256 was new in the record. The caller holds the key file lock."""
    if not written["sha"]:
        return False
    added: list[bool] = []

    def change(state: dict) -> dict | None:
        receipt = state["receipt"]
        if receipt is None:
            if drop:
                return None
            receipt = _blank_receipt(sid)
        elif why := _receipt_problem(receipt, sid):
            raise HostingError("receipt_invalid", f"the stored setup record is kept as it is; nothing was changed: "
                               f"{why}", 409)
        keys = receipt["key_lines_added"]
        users = list(keys["user"])
        if drop:
            users = [sha for sha in users if not (written.get("new_sha") and sha == written["sha"])]
        else:
            added.append(written["sha"] not in users)
            users += [written["sha"]] if added[0] else []
        if len(users) > 256:
            raise HostingError("receipt_full", "the setup record has no room for another key change; Undo first", 409)
        changed = {**receipt, "at": utc_now_iso("seconds"), "key_lines_added": {**keys, "user": users}}
        return {"receipt": None if drop and _records_nothing(changed) else changed}

    win_hosting.update_state(root, change, refuse_unreadable=True)
    return bool(added and added[0])


def _check_room(root: Any, sid: str, plan: dict) -> None:
    """Before any change (prompt or write): the state file reads, a stored record passes its checks and is kept as
    it is otherwise, and it has room for everything this plan could record (RR2 A13/A14)."""
    state = win_hosting.load_state(root)
    if not state["readable"]:
        raise HostingError("state_unreadable", "the hosting state file could not be read; nothing was changed", 503)
    receipt = state["receipt"]
    if receipt is None:
        return
    if why := _receipt_problem(receipt, sid):
        raise HostingError("receipt_invalid", f"the stored setup record is kept as it is; nothing was changed: {why}",
                           409)
    keys, user = receipt["key_lines_added"], 1 if plan.get("user_key") else 0
    networks = {network["id"] for network in plan.get("networks") or []} - {n["id"] for n in receipt["network_before"]}
    if len(keys["admin"]) + (1 if "admin_key" in plan.get("actions", ()) else 0) > 256 \
            or len(keys["user"]) + user > 256 \
            or len(receipt["network_before"]) + len(networks) > 64:
        raise HostingError("receipt_full", "the setup record has no room for another change; Undo first", 409)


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


class _Unsettled(Exception):
    """A staged result or its params that cannot be read now (in use, a transient error, an access list this check
    does not read): the folder stays, the only copy of what the elevated step did, until a later read settles it."""


class _Unfinished(_Unsettled):
    """The elevated step started but left no complete result for its params. The bootstrap creates ``result.json``
    before the script runs, so a file it created that holds no final answer (empty, partial, bound to other params,
    or one another account may change) means the script ran an unknown part: a retry could take another line with
    the same text. The folder stays, nothing new runs over it, and nothing of it counts as done or undone until the
    owner compares the computer with it and removes the folder (``_unfinished_text``)."""


_CUSTODY_UNREAD = ("the result file's access list could not be read",
                   "the result file has an access entry this check does not read")
# The bootstrap could not have created a result file it does not own (its ``CreateNew`` refuses, exit 3): the script
# never ran. Every other custody problem is of a file it did create.
_CUSTODY_NOT_RUN = ("the result file was not created by the elevated step", "the result file is owned by another account")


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
        return _CUSTODY_UNREAD[0]
    trusted = {admins, win_hosting.sid_bytes(script.SID_SYSTEM), OWNER_RIGHTS_SID}
    for kind, mask, sid in entries:
        if kind not in (0, 1):
            return _CUSTODY_UNREAD[1]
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
    account; ``None`` when the script never ran: no result file, or one the elevated step did not create.
    ``_Unfinished`` when it ran without a final answer: not JSON, partial, bound to other params, or in a file
    another account may change. ``_Unsettled`` when it cannot be read now: open by the elevated step still running
    (Windows refuses a shared open), another read error, or an access list this check does not read."""
    from ouroboros import confined_files

    try:
        handle, _observed = confined_files.open_regular_file(stage, "result.json")
        with handle:
            if problem := _result_custody_problem(handle.fileno(), user_sid):
                if problem in _CUSTODY_UNREAD:
                    raise _Unsettled(problem)
                if problem in _CUSTODY_NOT_RUN:
                    log.warning("Windows hosting result not used: %s", problem)
                    return None
                raise _Unfinished(problem)
            document = json.loads(handle.read(1 << 20))
    except FileNotFoundError:
        return None
    except ValueError:
        raise _Unfinished("the result file holds no complete answer") from None
    except OSError as exc:
        raise _Unsettled(f"the result file could not be read now: {exc}") from None
    if not (isinstance(document, dict) and document.get("complete") is True):
        raise _Unfinished("the result file holds no complete answer")
    if document.get("params_sha256") != params_sha:
        raise _Unfinished("the result is bound to other params than the ones beside it")
    return document


def _unfinished_text(stage: pathlib.Path, kind: str, params: dict, why: str) -> str:
    """What the owner reads about a step that ran without a final result, and how to settle it by hand."""
    folder = f"state/{STAGE_DIR}/{stage.name}"
    text = (f"the earlier Windows {kind} ({folder}) ran but left no final result ({why}), so what it changed cannot "
            "be told and none of it counts as done or undone")
    if kind == "undo" and params.get("key_sha_admin"):
        text += (f". In an elevated PowerShell compare the SHA-256 of each line of "
                 f"{win_hosting.windows_paths()['admin_keys']} with key_sha_admin in its params.json: an identical "
                 "copy cannot be told from the line Setup added, and the next Undo takes out one line per listed "
                 "SHA-256 still there")
    return text + f". Once the computer is checked, delete {folder} to go on"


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


def _stale_result(stage: pathlib.Path, sid: str) -> tuple[str, dict] | None:
    """``(kind, result)``: a complete Setup or Undo result an earlier run left in ``stage`` for this account, bound to
    the params beside it; ``None`` when there is none. ``_Unsettled`` as ``_read_result``, and when the params cannot
    be read now."""
    from ouroboros import confined_files

    if stage.is_symlink() or not stage.is_dir():
        return None
    try:
        handle, _observed = confined_files.open_regular_file(stage, "params.json")
        with handle:
            data = handle.read((1 << 20) + 1)
        params = json.loads(data)
    except FileNotFoundError:
        return None  # stopped before staging: nothing was launched
    except ValueError:
        return None
    except OSError as exc:
        raise _Unsettled(f"the params file could not be read now: {exc}") from None
    if not (isinstance(params, dict) and params.get("kind") in ("setup", "undo") and params.get("target_sid") == sid):
        return None
    try:
        result = _read_result(stage, sid, hashlib.sha256(data).hexdigest())
    except _Unfinished as exc:
        raise _Unfinished(_unfinished_text(stage, params["kind"], params, str(exc))) from None
    return None if result is None else (params["kind"], result)


def _record_result(root: Any, sid: str, step: str, kind: str, result: dict, *, settle: bool = False) \
        -> tuple[str, bool]:
    """Record the elevated result of stage folder ``step`` once (``_once``): ``(why it was not recorded, "" when it
    was; whether an Undo left no elevated part)``. A Setup result merges into the receipt; an Undo result takes from
    it what it put back (``_keep_left``). An Undo its own catch ended read nothing back, but the administrators key file
    edit it reports took out one line per recorded SHA (a retry would take an identical copy): only that part is
    taken, once; every other part stays for the next Undo, whose steps find what is already back.
    ``OSError``: the state file could not be written."""
    if kind == "setup":
        return (_record_setup(root, result, sid, step) if _recordable(result) else ""), False
    if result.get("outcome") not in ("undone", "undo_incomplete") or result.get("error"):
        actions = result.get("actions") if isinstance(result.get("actions"), dict) else {}
        errors = result.get("errors") if isinstance(result.get("errors"), dict) else {}
        if result.get("outcome") not in ("error", "undone", "undo_incomplete") or "admin_key" in errors \
                or actions.get("admin_key") not in ("applied", "already"):
            return "", False  # it verifies nothing: the receipt stays whole
        result = {"outcome": "undo_incomplete", "actions": {"admin_key": actions["admin_key"]}, "errors": {},
                  "differences": {}}
    return _keep_left(root, sid, result, step, settle=settle)


def _reconcile(root: Any, sid: str) -> tuple[bool, list[str]]:
    """Before a new step: record a complete Setup or Undo result an earlier run left behind (the app stopped before
    it was recorded), then remove the earlier stage folders. Nothing runs again: a result only updates the receipt,
    once (a folder whose result is recorded but that outlived its removal is only removed).
    A folder stays for a later attempt when its result cannot be read yet (``_Unsettled``) or could not be recorded
    (state file unwritable, stored record invalid or full). ``(whether anything was recorded, the folders that stay)``:
    while one stays, no new elevated step starts (``_refuse_pending``)."""
    if not sid or not os.path.lexists(pathlib.Path(root) / "state" / STAGE_DIR):
        return False, []
    recorded, pending = False, []
    for stale in sorted(_stage_parent(root).iterdir()):
        if stale.name in (_OPS.active_id(), REMOVAL_NOTE):  # the note is settled under the key file lock
            continue
        try:
            found = _stale_result(stale, sid)
        except _Unsettled as exc:
            log.warning("Windows hosting: an earlier result stays until it can be read: %s", exc)
            pending.append(stale.name)
            continue
        if found is not None:
            try:
                why, _back = _record_result(root, sid, stale.name, *found, settle=True)
            except OSError as exc:
                why = f"the state file could not be written: {exc}"
            if why:
                log.warning("Windows hosting: an earlier result stays until it can be recorded: %s", why)
                pending.append(stale.name)
                continue
            recorded = True
        _remove(stale)
    return recorded, pending


def _refuse_pending(root: Any, sid: str, pending: list[str]) -> None:
    """Refuse (409, before any prompt) a new elevated step while an earlier one's result is unread or unrecorded. That
    result is applied to the record it ran from: a new step would repeat what it already did (a second Undo taking
    another copy of a key line) or be counted against it (its late Undo result taking a newer change off the record).
    A step that ran without a final result (``_Unfinished``) says how the owner settles it by hand."""
    if not pending:
        return
    try:
        _stale_result(_stage_parent(root) / pending[0], sid)
    except _Unfinished as exc:
        raise HostingError("earlier_result_pending", f"nothing new runs: {exc}", 409) from None
    except _Unsettled:
        pass
    raise HostingError("earlier_result_pending", "the result of an earlier Windows step is not recorded yet "
                       f"(state/{STAGE_DIR}/{pending[0]}), so nothing new runs until it is: try again in a moment", 409)


def _elevate(root: Any, op_id: str, kind: str, params: dict, sid: str) -> dict:
    """Stage, launch and read back one elevated run: ``{"outcome": <launch or refusal outcome; "" when the script
    answered>, "result", "code": <Win32 error>, "unrecorded": <why the result was not recorded>, "back": <an Undo
    left no elevated part>}``. The result is recorded (``_record_result``) before its stage folder is removed; the
    folder stays when the result could not be read or recorded, for ``_reconcile`` to settle later."""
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
            return {"outcome": _launch_outcome(code), "result": None, "code": code, "unrecorded": "", "back": False}
        try:
            result = _read_result(stage, sid, staged["params_sha256"])
        except _Unsettled as exc:
            keep = True
            said = _unfinished_text(stage, kind, params, str(exc)) if isinstance(exc, _Unfinished) else str(exc)
            log.warning("Windows hosting: the result stays until it can be read: %s", said)
            return {"outcome": "", "result": None, "code": 0, "unrecorded": said, "back": False}
        if result is None:  # exit code 3: the bootstrap refused before the script ran
            return {"outcome": "script_tampered" if launch.get("exit_code") == 3 else "", "result": None, "code": 0,
                    "unrecorded": "", "back": False}
        try:
            unrecorded, back = _record_result(root, sid, op_id, kind, result)
        except OSError as exc:
            unrecorded, back = f"the state file could not be written: {exc}", False
        keep = bool(unrecorded)  # the result stays beside its params for the next attempt (RR2 A13)
        return {"outcome": "", "result": result, "code": 0, "unrecorded": unrecorded, "back": back}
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


KEYS_CUSTODY = ("the key file stays as it is: other accounts may change it, so the SSH server ignores it. Make it "
                "owned by this account and changeable only by this account, SYSTEM and Administrators, then add the "
                "key again")


def _write_user_key(account: dict, line: str, *, record: Callable[[dict], Any] | None = None) -> dict:
    """Add ``line`` to this account's own key file: ``{"sha": <SHA-256 of the added line; "" when it was there>}``.
    Only an addition: every line already there keeps its bytes. A file sshd would refuse (another owner, or another
    account may change it) is refused (``keys_file_custody``), and so is a file over the read limit or one the edit
    would bring over it: never set aside, replaced or cut. ``record`` is called with the answer before any change, so
    the receipt names a change before it happens (RR2 A13); it raises to refuse. The caller holds the key lock."""
    if not account.get("profile") or not account.get("sid"):
        raise HostingError("account_unreadable", "this account's profile folder could not be read", 503)
    current = win_hosting.read_user_keys(account)
    if "error" in current:
        raise HostingError("keys_unreadable", f"the key file could not be read: {current['error']}", 409)
    if current.get("problem"):
        raise HostingError("keys_file_custody", f"{KEYS_CUSTODY} ({current['problem']})", 409)
    data = current["data"] or b""
    try:
        written = win_hosting.normalise_keys(current["data"], add=line)
    except ValueError as exc:  # a line it could not keep byte for byte, or a file too large: nothing is written
        raise HostingError("keys_unpreservable", f"the key file stays as it is: {exc}", 409) from None
    if written["removed"] or (written["changed"] and not written["data"].startswith(data)):
        raise HostingError("keys_unpreservable", "the key file stays as it is: the edit would change a line", 409)
    answer = {"sha": written["added_sha"]}
    if record is not None:
        record(answer)
    if written["changed"]:
        _replace_user_keys(account, written["data"])
    return answer


def _planned_removal(account: dict, shas: list[str]) -> tuple[str, bytes | None, bytes | None]:
    """``(why the lines stay, "" when they may go; the key file's bytes now; its bytes without them, None when none
    of them is in it)``. A file another account could have changed is left as it is (rewriting it would carry its
    other lines into a file only this account may change, the one trust rule of ``_write_user_key``)."""
    current = win_hosting.read_user_keys(account)
    if "error" in current:
        return f"the key file could not be read: {current['error']}", None, None
    try:
        if current.get("problem") and current["data"]:
            if not set(win_hosting.key_line_shas(current["data"])) & set(shas):
                return "", current["data"], None  # none of the recorded lines is in it any more
            return f"the key file stays as it is: {current['problem']}", None, None
        written = win_hosting.normalise_keys(current["data"], remove_sha=set(shas))
    except ValueError as exc:
        return f"the key file stays as it is: {exc}", None, None
    return "", current["data"], written["data"] if written["changed"] else None


def _remove_user_keys(account: dict, shas: list[str]) -> str:
    """Remove exactly the listed lines from this account's own key file: ``""`` when none is left, else why they
    stay (``_planned_removal``)."""
    why, _now, without = _planned_removal(account, shas)
    if why or without is None:
        return why
    try:
        _replace_user_keys(account, without)
    except HostingError as exc:
        return exc.message
    return ""


def _note_path(root: Any) -> pathlib.Path:
    return pathlib.Path(root) / "state" / STAGE_DIR / REMOVAL_NOTE


def _read_note(root: Any) -> dict | None:
    """The removal note left under way, ``None`` when there is none; ``ValueError`` when it cannot be used now."""
    from ouroboros import confined_files

    path = _note_path(root)
    try:
        handle, _observed = confined_files.open_regular_file(path.parent, path.name)
        with handle:
            note = json.loads(handle.read(1 << 20))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise ValueError(f"it could not be read: {exc}") from None
    if not (isinstance(note, dict) and isinstance(note.get("shas"), list) and isinstance(note.get("receipt"), dict)
            and all(isinstance(note.get(name), str) and _SHA.fullmatch(note[name]) for name in ("before", "after"))
            and all(isinstance(sha, str) and _SHA.fullmatch(sha) for sha in note["shas"])):
        raise ValueError("it is not a removal note")
    return note


def _removal_unknown(note: dict, account: dict) -> str:
    folder = f"state/{STAGE_DIR}/{REMOVAL_NOTE}"
    return (f"an earlier key removal ({folder}) was interrupted and the key file changed since, so whether it took "
            f"out the line with SHA-256 {', '.join(note['shas'])} cannot be told; nothing is removed or counted as "
            f"removed. Compare the SHA-256 of each line of {account.get('profile', '')}\\.ssh\\authorized_keys with "
            f"it, remove the line by hand if it should go, then delete {folder}")


def pending_removal(root: Any, data: bytes | None, account: dict) -> tuple[list[str], str]:
    """For a key file now holding ``data``: the SHA-256 of key lines a removal stopped before the file changed (still
    this account's to list and remove), and why a stopped removal cannot be told from the file. Passive."""
    try:
        note = _read_note(root)
    except ValueError as exc:
        return [], f"an earlier key removal (state/{STAGE_DIR}/{REMOVAL_NOTE}) cannot be settled: {exc}"
    digest = hashlib.sha256(data or b"").hexdigest()
    if note is None or digest == note["after"]:
        return [], ""
    return (list(note["shas"]), "") if digest == note["before"] else ([], _removal_unknown(note, account))


def _drop_note(root: Any) -> None:
    try:
        _note_path(root).unlink(missing_ok=True)
    except OSError as exc:  # the next removal settles it again from the key file: the same answer
        log.warning("Windows hosting: the key removal note could not be removed: %s", exc)


def _restore_record(root: Any, sid: str, shas: list[str], saved: dict) -> bool:
    """Put the lines ``shas`` back in the record they were taken from (``saved`` when it went whole); ``False`` when
    the stored record fails its checks and stays as it is. ``OSError``: the state file could not be written."""
    done: list[bool] = []

    def restore(state: dict) -> dict | None:
        current = state["receipt"]
        if current is not None and _receipt_problem(current, sid):
            return None
        done.append(True)
        if current is None:
            return {"receipt": saved}
        keys, back = current["key_lines_added"], [sha for sha in shas if sha in saved["key_lines_added"]["user"]]
        return {"receipt": {**current, "key_lines_added": {
            **keys, "user": keys["user"] + [sha for sha in back if sha not in keys["user"]]}}}

    win_hosting.update_state(root, restore, refuse_unreadable=True)
    return bool(done)


def _confirm_forgotten(root: Any, sid: str, shas: list[str]) -> None:
    """The record no longer names ``shas`` (a removal the key file shows done). ``OSError``."""
    def change(state: dict) -> dict | None:
        receipt = state["receipt"]
        if receipt is None or _receipt_problem(receipt, sid) or not set(shas) & set(receipt["key_lines_added"]["user"]):
            return None
        keys = receipt["key_lines_added"]
        changed = {**receipt, "key_lines_added": {**keys, "user": [sha for sha in keys["user"] if sha not in shas]}}
        return {"receipt": None if _records_nothing(changed) else changed}

    win_hosting.update_state(root, change, refuse_unreadable=True)


def _forget(shas: list[str], sid: str, *, whole: bool, saved: list[dict], note: Callable[[dict], None]) \
        -> Callable[[dict], dict | None]:
    """The record change that stops naming ``shas`` (with ``whole`` the record goes); ``note`` sees the record first."""
    def change(state: dict) -> dict | None:
        receipt = state["receipt"]
        if receipt is None or _receipt_problem(receipt, sid):
            raise HostingError("receipt_invalid", "the setup record changed or fails its checks; nothing was removed",
                               409)
        saved.append(receipt)
        note(receipt)
        keys = receipt["key_lines_added"]
        changed = {**receipt, "at": utc_now_iso("seconds"),
                   "key_lines_added": {**keys, "user": [sha for sha in keys["user"] if sha not in shas]}}
        return {"receipt": None if whole or _records_nothing(changed) else changed}

    return change


def _settle_removal(root: Any, sid: str, account: dict) -> str:
    """Settle a removal an earlier run left under way (the app stopped between the record and the key file): ``""``
    when settled, else why it stays. The note holds the SHA-256 of the whole file before and after that one edit:
    a file as it was after it confirms the removal; a file as it was before puts the lines back in the record, so the
    ordinary removal can run again; any other file cannot tell whether the line that is there is the one recorded or
    a copy, so the file and the note stay and the owner checks by hand. The caller holds the key file lock."""
    folder = f"state/{STAGE_DIR}/{REMOVAL_NOTE}"
    try:
        note = _read_note(root)
    except ValueError as exc:
        return f"an earlier key removal ({folder}) cannot be settled: {exc}"
    if note is None:
        return ""
    current = win_hosting.read_user_keys(account)
    if "error" in current:
        return f"an earlier key removal ({folder}) waits: the key file could not be read now: {current['error']}"
    digest = hashlib.sha256(current["data"] or b"").hexdigest()
    try:
        if digest == note["after"]:
            _confirm_forgotten(root, sid, note["shas"])
        elif digest == note["before"]:
            if not _restore_record(root, sid, note["shas"], note["receipt"]):
                return f"an earlier key removal ({folder}) waits: the stored setup record fails its checks"
        else:
            return _removal_unknown(note, account)
    except (HostingError, OSError) as exc:
        return f"an earlier key removal ({folder}) waits: the setup record could not be settled: {exc}"
    _drop_note(root)
    return ""


def _forget_then_remove(root: Any, sid: str, account: dict, shas: list[str], *, whole: bool = False) -> str:
    """Take this account's own key lines ``shas`` back, the record first: it stops naming them (with ``whole`` the
    record goes) before the file changes, so no retry after a failure anywhere later finds them recorded and takes
    another line with the same text. Before the record changes, a note beside the stage folders names the lines and
    the file's SHA-256 before and after the edit; it goes once the file is written or the record put back, and a run
    stopped in between is settled from the file by the next removal (``_settle_removal``), so a line is never left
    out of the record while it may still be in the file. ``""`` when the record and the file both changed, else why
    the lines stay. A stored record that fails its checks is kept as it is (``receipt_invalid``). The caller holds the
    key file lock."""
    if why := _settle_removal(root, sid, account):
        return why
    why, now, without = _planned_removal(account, shas) if shas else ("", None, None)
    if why:
        return why
    saved: list[dict] = []
    noted: list[bool] = []

    def note(receipt: dict) -> None:
        if without is None:
            return
        _write_new(_stage_parent(root) / REMOVAL_NOTE, json.dumps(
            {"version": 1, "shas": list(shas), "before": hashlib.sha256(now or b"").hexdigest(),
             "after": hashlib.sha256(without).hexdigest(), "receipt": receipt}, sort_keys=True).encode("utf-8"))
        noted.append(True)

    try:
        win_hosting.update_state(root, _forget(shas, sid, whole=whole, saved=saved, note=note), refuse_unreadable=True)
    except OSError as exc:
        if noted:
            _drop_note(root)
        return f"the setup record could not be written, so nothing was removed: {exc}"
    if without is None:
        return ""
    try:
        _replace_user_keys(account, without)
    except HostingError as exc:
        try:
            restored = _restore_record(root, sid, shas, saved[0])
        except OSError as failed:
            restored = False
            log.warning("Windows hosting: the record of key lines that stay could not be put back: %s", failed)
        if restored:
            _drop_note(root)  # otherwise it stays: the next removal finds the file as it was and puts them back
        return exc.message
    _drop_note(root)
    return ""


@contextlib.contextmanager
def _keys_file_lock(account: dict) -> Iterator[None]:
    """One writer of this account's own key file at a time, across this process (``_KEYS_LOCK``) and every other
    Ouroboros installation of the account: a kernel lock on a file in the shared ``.ssh`` folder, released when the
    holder ends (RR2 A14). ``keys_busy`` (409) when another one holds it for longer than 30 seconds."""
    from ouroboros.platform_layer import file_lock_exclusive_nb, file_unlock

    with _KEYS_LOCK:
        if not account.get("profile"):
            yield
            return
        folder, deadline, fd = pathlib.Path(account["profile"]) / ".ssh", time.monotonic() + 30, -1
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise HostingError("keys_write_failed", f"the key file lock could not be opened: {exc}", 409) from None
        try:
            while True:  # the PowerShell ``Lock-KeysFile`` holds the same file open unshared: a refused open waits too
                try:
                    if fd < 0:
                        fd = os.open(str(folder / ".ouroboros-keys.lock"),
                                     os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)
                    file_lock_exclusive_nb(fd)
                    break
                except OSError:
                    if time.monotonic() > deadline:
                        raise HostingError("keys_busy", "another Ouroboros is changing this account's key file", 409)
                    time.sleep(0.1)
            try:
                yield
            finally:
                file_unlock(fd)
        finally:
            if fd >= 0:
                os.close(fd)


def _write_and_record(root: Any, sid: str, line: str) -> dict:
    """Record, then write this account's key, as one step under the key file lock; a failed write takes back the
    record of its line (RR2 A13)."""
    account = win_hosting.read_account()
    with _keys_file_lock(account):
        if why := _settle_removal(root, sid, account):  # an addition changes the file the note was checked against
            raise HostingError("keys_write_failed", f"the key was not added: {why}", 409)
        noted: list[dict] = []

        def record(answer: dict) -> None:
            noted.append({**answer, "new_sha": _record_user_key(root, sid, answer)})

        try:
            return _write_user_key(account, line, record=record)
        except HostingError:
            if noted:
                try:
                    _record_user_key(root, sid, noted[0], drop=True)
                except (HostingError, OSError) as exc:
                    log.warning("Windows hosting: the record of an unwritten key stays: %s", exc)
            raise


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
    return {"name": "user_key", "result": "applied" if written["sha"] else "already"}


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
            _set(op, state="failed", outcome=run["outcome"] or "unknown", error_code=run["code"],
                 error=run["unrecorded"][:500])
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


_UNDO_DIFFERENCES = frozenset({"key_lines", "admin_keys_file", "config_block", "group", "rule", "rule_changed",
                                "rule_profile", "rule_enabled", "service", "service_start_type", "service_status"})


def _keep_left(root: Any, sid: str, result: dict, step: str, *, settle: bool = False) -> tuple[str, bool]:
    """Store what this Undo run left (``_prune_receipt``) in place of the receipt it ran from: ``(why not, "" when
    stored or when there is no receipt; whether that left no elevated part, the step that stops an installed server
    included)``. With ``settle`` (an earlier run read back later), a clean result that left nothing, not even this
    account's own key lines, ends the receipt as Undo would. A result of stage folder ``step`` already recorded
    changes nothing again (``_once``). ``OSError``: the state file could not be written."""
    service = (result.get("actions") or {}).get("service") if isinstance(result.get("actions"), dict) else None
    kept: list[dict] = []
    problem: list[str] = []

    def change(state: dict) -> dict | None:
        receipt = state["receipt"]
        if step in state["recorded_steps"]:
            return None
        if (steps := _once(root, state, step)) is None:
            problem.append(_NO_ROOM)
            return None
        if receipt is None:
            return steps
        if why := _receipt_problem(receipt, sid):
            problem.append(f"the stored setup record is kept as it is: {why}")
            return None
        left = _prune_receipt(receipt, result)
        if why := _receipt_problem(left, sid):
            problem.append(why)
            return None
        kept.append(left)
        done = not (_elevated_part({**left, "installed": False}) or left["config_lines_added"]) \
            and (not left["installed"] or service in ("applied", "already"))
        if settle and done and _undo_clean(result) and not left["key_lines_added"]["user"]:
            return {"receipt": None, **steps}
        return {"receipt": left, **steps}

    win_hosting.update_state(root, change, refuse_unreadable=True)
    if problem:
        return problem[0], False
    return "", bool(kept) and not (_elevated_part({**kept[0], "installed": False}) or kept[0]["config_lines_added"]) \
        and (not kept[0]["installed"] or service in ("applied", "already"))


def _prune_receipt(receipt: dict, result: dict) -> dict:
    """The receipt without the parts this Undo run put back and read again unchanged; every part with a difference
    or an error stays, and so does every part whose step the result does not report as applied or already: a
    partial result verifies nothing it does not name, so the next Undo starts from what is still left (RR2 A12)."""
    found = result.get("differences") if isinstance(result.get("differences"), dict) else {}
    errors = result.get("errors") if isinstance(result.get("errors"), dict) else {}
    actions = result.get("actions") if isinstance(result.get("actions"), dict) else {}

    def back(action: str, *differences: str) -> bool:
        return action not in errors and not any(name in found for name in differences) and \
            actions.get(action) in ("applied", "already")

    left = copy.deepcopy(receipt)
    if any(not (name in _UNDO_DIFFERENCES or name.startswith("network_")) for name in found):
        return left  # a difference this reading does not know: nothing counts as put back
    # One file write took out one line per recorded SHA, or none was there: those SHAs leave the record whatever the
    # later reading found, so a retry never takes another line with the same text.
    if back("admin_key"):
        left.update(key_lines_added={**left["key_lines_added"], "admin": []}, admin_keys_existed=None)
    if back("password_off", "config_block"):
        left.update(config_lines_added=[], sshd_config_sha256_before="", sshd_config_sha256_after="")
    if back("add_585", "group"):
        left["group_added"] = False
    left["network_before"] = [n for n in left["network_before"] if not back(f"network_{n['id']}", f"network_{n['id']}")]
    if back("firewall", "rule", "rule_changed", "rule_profile", "rule_enabled"):
        left.update(rule_created=False, rule_before=None, rule_scope_sha256="", rule_after=None)
    if back("service", "service", "service_start_type", "service_status"):
        left["service_before"] = None
    if not left["installed"]:
        left["server"] = "adopted" if _server_changes(left) else "untouched"
    return left


def _run_undo(root: Any, op: dict, params: dict, elevated: bool) -> None:
    """The elevated part (when the receipt records one), then the account's own key lines; the receipt goes only
    after both put everything back. A complete recorded result that left something behind (a changed firewall rule,
    defect 1 of #6659) still goes on to the account's own key lines the preview promised, and stays undo_incomplete."""
    rows: list[dict] = []
    diffs: list[str] = []
    left_over = ""  # what the elevated part could not put back: the outcome stays undo_incomplete and the record keeps that part
    if elevated:
        run = _elevate(root, op["id"], "undo", params, params["target_sid"])
        result = run["result"]
        if run["outcome"] or result is None:
            _set(op, state="failed", outcome=run["outcome"] or "unknown", error_code=run["code"],
                 error=run["unrecorded"][:500])
            return
        rows = _rows(result.get("actions"), [])
        found = result.get("differences")
        diffs = sorted(map(str, found))[:32] if isinstance(found, dict) else []
        _set(op, actions=rows, differences=diffs)
        if run["unrecorded"]:  # Windows did run: its stage folder keeps the result for a later read (_reconcile)
            _set(op, state="failed", outcome="unknown", error=f"the result could not be recorded: {run['unrecorded']}"[:500])
            return
        if not (_undo_clean(result) and run["back"]):  # a step the result does not report keeps the receipt (RR2 A12)
            errors = result.get("errors") if isinstance(result.get("errors"), dict) else {}
            reported = result.get("outcome")
            said = [str(text) for text in (result.get("error"), *errors.values()) if text]
            outcome = reported if reported in ("error", "script_tampered") else "undo_incomplete"
            error = "; ".join(said or ["the result does not report every recorded step put back"])[:500]
            _set(op, state="failed", outcome=outcome, error=error)
            if outcome != "undo_incomplete":
                return
            left_over = error  # #6659 defect 1: the preview also promised the account's own key lines; take them back too
    account = win_hosting.read_account()
    with _keys_file_lock(account):
        if why := _settle_removal(root, params["target_sid"], account):
            _set(op, actions=rows, state="failed", outcome="undo_incomplete",
                 error="; ".join(part for part in (left_over, why) if part)[:500])
            return
        receipt = win_hosting.load_state(root)["receipt"]
        if receipt is None or _receipt_problem(receipt, params["target_sid"]):
            _set(op, state="failed", outcome="receipt_invalid", error="the setup record changed while Undo ran")
            return
        users = list(receipt["key_lines_added"]["user"])
        try:  # the record goes first; a failure puts it back (_forget_then_remove). What the elevated part left stays
              # in the record (whole only when nothing is left over): just the account's own lines go.
            left = _forget_then_remove(root, params["target_sid"], account, users, whole=not left_over)
        except HostingError as exc:
            left = exc.message
        if users:
            rows = [*rows, {"name": "user_key", "result": "failed" if left else "applied"}]
        if left:
            _set(op, actions=rows, differences=[*diffs, "user_key_lines"] if users else diffs, state="failed",
                 outcome="undo_incomplete", error="; ".join(part for part in (left_over, left) if part)[:500])
            return
        if left_over:  # the key lines are back; the elevated part still could not put everything back
            _set(op, actions=rows)
            return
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


def subject(root: Any, kind: str, *, key: Any = "", interfaces: Any = ()) -> dict:
    """What one ``kind`` press (``setup``, ``authorize_key``, ``undo``) would act on now, read without a change: the
    account and the plan or the Undo record. The owner's approval preview and the press read it alike, so an approval
    binds exactly the plan that runs (``win_hosting_consent``)."""
    if kind == "undo":
        account = win_hosting.read_account()
        state = win_hosting.load_state(root)
        if not state["readable"]:
            raise HostingError("state_unreadable", "the hosting state file could not be read", 503)
        if state["receipt"] is None:
            raise HostingError("receipt_missing", "there is no setup by Ouroboros to undo", 409)
        return {"kind": kind, "installation": str(root), "account": account, "receipt": state["receipt"],
                "params": undo_params(state["receipt"], account.get("sid", "")),
                "elevated": _elevated_part(state["receipt"])}
    checked = win_hosting.validate_key(key) if kind == "authorize_key" else _checked_key(key)
    valid_interfaces = _validate_interfaces(interfaces) if kind == "setup" else []
    view = _supported_view(root)
    if checked:
        _refuse_unwritable(view)
    line = checked["line"] if checked else ""
    if kind == "authorize_key" and not view["account"].get("is_admin_target"):
        plan = {"actions": [], "user_key": True, "key_line": line, "target_sid": view["account"]["sid"]}
    else:
        plan = plan_setup(view, key_line=line, interfaces=valid_interfaces,
                          only=("admin_key",) if kind == "authorize_key" else None)
    return {"kind": kind, "installation": str(root), "account": view["account"], "view": view, "plan": plan,
            "comment_dropped": bool(checked and checked["comment_dropped"])}


def start_setup(root: Any, *, key: Any = "", interfaces: Any = (), consent: Callable[[dict], Any]) -> dict:
    """Start one Setup press in a worker thread: ``{"operation_id", "comment_dropped"}``. ``consent`` sees the plan
    that runs, right before it starts, and raises to refuse it."""
    _OPS.claim()
    launched = False
    try:
        press = subject(root, "setup", key=key, interfaces=interfaces)
        recorded, pending = _reconcile(root, press["account"]["sid"])
        if recorded:
            press = subject(root, "setup", key=key, interfaces=interfaces)
        view, plan = press["view"], press["plan"]
        if plan["actions"]:
            _refuse_pending(root, press["account"]["sid"], pending)
        _check_room(root, view["account"]["sid"], plan)
        consent(press)
        op_id = _OPS.launch("setup", view, lambda op: _run_setup(root, op, plan))
        launched = True
        return {"operation_id": op_id, "comment_dropped": press["comment_dropped"]}
    finally:
        if not launched:
            _OPS.release()


def start_undo(root: Any, *, consent: Callable[[dict], Any]) -> str:
    """Start Undo of the recorded setup; ``receipt_missing`` or ``receipt_invalid`` (409) before any elevation. A
    record of the account's own key lines alone is undone without a prompt. ``consent`` as in ``start_setup``."""
    _OPS.claim()
    launched = False
    try:
        sid = win_hosting.read_account().get("sid", "")
        _recorded, pending = _reconcile(root, sid)
        press = subject(root, "undo")
        params, elevated = press["params"], press["elevated"]
        if elevated:
            _refuse_pending(root, sid, pending)
        consent(press)
        op_id = _OPS.launch("undo", None, lambda op: _run_undo(root, op, params, elevated))
        launched = True
        return op_id
    finally:
        if not launched:
            _OPS.release()


def authorize_key(root: Any, key: Any, *, consent: Callable[[dict], Any]) -> tuple[int, dict]:
    """Authorize one pasted key: for an administrator account one elevated step (202 with its operation id); for a
    standard account a write of its own key file, unelevated (200). Both answer ``comment_dropped`` and refuse (409)
    before any change when sshd reads this account's keys from a file Setup does not write. ``consent`` as in
    ``start_setup``."""
    _OPS.claim()
    launched = False
    try:
        press = subject(root, "authorize_key", key=key)
        view, plan, sid = press["view"], press["plan"], press["account"]["sid"]
        _recorded, pending = _reconcile(root, sid)
        if view["account"].get("is_admin_target"):
            _refuse_pending(root, sid, pending)
            _check_room(root, sid, plan)
            consent(press)
            op_id = _OPS.launch("authorize_key", view, lambda op: _run_setup(root, op, plan))
            launched = True
            return 202, {"operation_id": op_id, "comment_dropped": press["comment_dropped"]}
        _check_room(root, sid, {"user_key": True})
        consent(press)
        written = _write_and_record(root, sid, plan["key_line"])
        pending = {item["id"] for item in win_hosting.pending_items(view)}
        return 200, {"written": bool(written["sha"]), "comment_dropped": press["comment_dropped"],
                     "needs_setup": bool(pending & {"server_installed", "service_running_auto", "firewall_rule",
                                                    "account_allowed"})}
    finally:
        if not launched:
            _OPS.release()


def copy_text(root: Any, *, key: Any = "", interfaces: Any = ()) -> dict:
    """The Copy commands for this computer's missing steps; changes nothing."""
    checked = _checked_key(key)
    valid_interfaces = _validate_interfaces(interfaces)
    plan = plan_setup(_supported_view(root), key_line=checked["line"] if checked else "", interfaces=valid_interfaces)
    return {"text": win_hosting_copy.copy_commands(plan), "comment_dropped": bool(checked and checked["comment_dropped"])}
