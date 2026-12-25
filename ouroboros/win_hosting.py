"""Windows hosting: what this computer needs before the owner's other Ouroboros can connect to it over SSH.

Detection is unelevated: one PowerShell probe reads the ``sshd`` service, the OpenSSH firewall rule, the network
profiles and the OpenSSH Users members; files are read in-process. ``sshd -T`` is never run unelevated (it needs host
keys only an administrator reads), so access is judged by parsing ``sshd_config`` (``parse_sshd_access``); anything
unread is ``unknown`` or ``unknown_needs_admin``, never ``ready``. ``readiness`` turns the facts into the card's items.
The owner's hosting switch and the receipt of the last Setup live in one owner-only state file,
``state/win_hosting.json``. Key lines are validated and normalised here. Setup, Undo and key authorization, which
change the computer, live in ``win_hosting_setup``.
"""

from __future__ import annotations

import base64
import binascii
import errno
import hashlib
import json
import logging
import ntpath
import os
import pathlib
import re
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable

from ouroboros import win_hosting_script as script
from ouroboros.utils import append_jsonl, utc_now_iso, write_owner_only_bytes

log = logging.getLogger(__name__)

STATE_NAME = "win_hosting.json"
PROBE_TIMEOUT_SEC = 30
KEY_MAX_BYTES = 16 * 1024
_READ_LIMIT = 1 << 20  # a key or configuration file is read whole up to this size, and never rewritten above it
ITEM_ORDER = ("server_installed", "server_ownership", "service_running_auto", "firewall_rule", "network_category",
              "account_allowed", "key_authorized", "password_login_off", "cli_installed", "starts_at_sign_in",
              "keeps_running", "hosting_on")
PENDING = ("missing", "unknown", "unknown_needs_admin")
NETWORK_ID = re.compile(r"[A-Za-z0-9{}-]{1,64}")  # a connection profile's InstanceID, as the probe reports it
_IS_WINDOWS = sys.platform == "win32"  # what the operating system is; ``supported`` is what the feature offers
_STOCK_GROUPS = ("administrators", "openssh users")


def supported() -> bool:
    """Whether this computer can host through the Windows OpenSSH Server."""
    return _IS_WINDOWS


class HostingError(Exception):
    """A typed refusal the routes answer with ``code`` and ``status``; ``reason`` refines ``key_invalid``."""

    def __init__(self, code: str, message: str, status: int = 400, *, reason: str = "") -> None:
        super().__init__(message)
        self.code, self.message, self.status, self.reason = code, message, status, reason


def _join(root: str, *parts: str) -> str:
    return (ntpath.join if ntpath.splitdrive(root)[0] else os.path.join)(root, *parts)


def _system_root() -> str:
    if _IS_WINDOWS:
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        call = kernel32.GetSystemWindowsDirectoryW
        call.restype, call.argtypes = ctypes.c_uint, (ctypes.c_wchar_p, ctypes.c_uint)
        buffer = ctypes.create_unicode_buffer(512)
        if 0 < call(buffer, 512) < 512:
            return buffer.value
    return os.environ.get("SystemRoot") or "C:\\Windows"


def windows_paths(system_root: str | None = None, program_data: str | None = None) -> dict:
    """The fixed locations of PowerShell, the OpenSSH Server and its configuration."""
    system = _join(system_root or _system_root(), "System32")
    ssh_dir = _join(program_data or os.environ.get("ProgramData") or "C:\\ProgramData", "ssh")
    return {"powershell": _join(system, "WindowsPowerShell", "v1.0", "powershell.exe"),
            "sshd": _join(system, "OpenSSH", "sshd.exe"),
            "sshd_config_default": _join(system, "OpenSSH", "sshd_config_default"),
            "ssh_keygen": _join(system, "OpenSSH", "ssh-keygen.exe"),
            "icacls": _join(system, "icacls.exe"), "ssh_dir": ssh_dir,
            "sshd_config": _join(ssh_dir, "sshd_config"), "admin_keys": _join(ssh_dir, "administrators_authorized_keys")}


# --- keys -----------------------------------------------------------------------------------------------------------

def _key_error(reason: str, message: str) -> HostingError:
    return HostingError("key_invalid", message, 400, reason=reason)


def validate_key(text: Any) -> dict:
    """One public key line as authorized_keys may hold it: ``{"line", "type", "comment_dropped"}``.

    Exactly one line of printable ASCII up to 16 KiB, no options prefix, a supported type whose base64 blob decodes
    and names that same type. A comment that is not printable ASCII is dropped and the key kept."""
    if not isinstance(text, str) or not text.strip(" \t"):
        raise _key_error("empty", "paste the other computer's public key")
    if "\n" in text or "\r" in text:
        raise _key_error("more_than_one_line", "paste exactly one key line")
    if any(ord(ch) < 32 and ch != "\t" or ord(ch) == 127 for ch in text):
        raise _key_error("not_printable_ascii", "the key holds a control character")
    if len(text.encode("utf-8")) > KEY_MAX_BYTES:
        raise _key_error("too_long", "the key line is longer than 16 KiB")
    match = re.fullmatch(r"\s*(\S+)(?:\s+(\S+))?(?:\s+(.*?))?\s*", text)
    kind, blob, comment = match.group(1), match.group(2), match.group(3) or ""
    if kind not in script.KEY_TYPES:
        later = (blob or "", *comment.split())
        if "=" in kind or any(token in script.KEY_TYPES for token in later):
            raise _key_error("options_prefix", "a key with options (command=, from=, restrict ...) is not accepted")
        raise _key_error("unsupported_type", f"{kind[:40]} keys are not supported")
    if not blob:
        raise _key_error("blob_missing", "the key has no base64 part")
    if not blob.isascii() or not blob.isprintable():
        raise _key_error("not_printable_ascii", "the key's base64 part is not printable ASCII")
    try:
        raw = base64.b64decode(blob, validate=True)
        size = struct.unpack(">I", raw[:4])[0]
        embedded = raw[4:4 + size].decode("ascii")
    except (binascii.Error, struct.error, UnicodeDecodeError, ValueError):
        raise _key_error("blob_invalid", "the key's base64 part does not decode") from None
    if size + 4 > len(raw) or embedded != kind:
        raise _key_error("type_mismatch", "the key's base64 part is a different key type")
    dropped = bool(comment) and not (comment.isascii() and comment.isprintable())
    line = f"{kind} {blob}" + (f" {comment}" if comment and not dropped else "")
    return {"line": line, "type": kind, "comment_dropped": dropped}


def line_sha256(line: str) -> str:
    """The SHA-256 of one key line Ouroboros writes (ASCII), as ``key_line_shas`` and the PowerShell ``Get-ByteSha``
    hash a stored line: its bytes without surrounding blanks and line end."""
    return hashlib.sha256(line.encode("ascii", "replace")).hexdigest()


# A key file edit keeps every line it does not add or remove as its exact bytes. Bytes UTF-8 text never holds (NUL,
# 0xFE, 0xFF; UTF-16 text has them) could not be kept line by line, so such a file is refused, never rewritten.
UNPRESERVABLE = ("the key file holds bytes UTF-8 text never does (it may be UTF-16), and sshd reads UTF-8 only: save it "
                 "as UTF-8, then run this again")
_NOT_UTF8 = re.compile(rb"[\x00\xfe\xff]")
_BLANK = b" \t\r\n"


def key_file_lines(data: bytes | None) -> list[bytes]:
    """Every line of an authorized_keys file as its own bytes, line end included (the PowerShell
    ``Split-KeyBytes``). ``ValueError`` (``UNPRESERVABLE``, or over the read limit) when no edit could keep them."""
    if not data:
        return []
    if len(data) > _READ_LIMIT:
        raise ValueError("the key file is over 1 MiB, so it stays as it is")
    if _NOT_UTF8.search(data):
        raise ValueError(UNPRESERVABLE)
    parts = data.split(b"\n")
    return [part + b"\n" for part in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def key_line_shas(data: bytes | None) -> list[str]:
    """The SHA-256 of each non-blank line of ``data`` (``ValueError`` as ``key_file_lines``)."""
    return [hashlib.sha256(core).hexdigest() for core in (line.strip(_BLANK) for line in key_file_lines(data)) if core]


def decode_key_lines(data: bytes | None) -> list[str]:
    """The non-blank lines of an authorized_keys file in UTF-8 or UTF-16, with or without BOM."""
    if not data:
        return []
    if data[:3] == b"\xef\xbb\xbf":
        text = data[3:].decode("utf-8", "replace")
    elif data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = data[2:].decode("utf-16-le" if data[:1] == b"\xff" else "utf-16-be", "replace")
    elif len(data) >= 2 and (data[0] == 0) != (data[1] == 0):
        text = data.decode("utf-16-le" if data[1] == 0 else "utf-16-be", "replace")
    else:
        text = data.decode("utf-8", "replace")
    return [kept for kept in (line.strip(" \t\r") for line in re.split(r"\r?\n", text)) if kept]


_KEY_TYPE = re.compile(r"(?:ssh-|ecdsa-|sk-)[A-Za-z0-9@._+-]+")


def parse_key_entry(line: str) -> dict | None:
    """One active authorized_keys entry as sshd reads it: ``{"options", "type", "blob", "comment"}``, or ``None`` for
    a blank line, a ``#`` line or a line without a key type and base64 blob. Options come first and run to the first
    blank outside double quotes (``\\"`` inside quotes is a quote). The PowerShell ``Get-KeyId`` follows this rule."""
    text = line.strip(" \t\r")
    if not text or text.startswith("#"):
        return None
    options = ""
    if not _KEY_TYPE.fullmatch(text.split(None, 1)[0]):
        quoted, index = False, 0
        while index < len(text) and (quoted or text[index] not in " \t"):
            if quoted and text[index] == "\\" and index + 1 < len(text):
                index += 2
                continue
            quoted = quoted != (text[index] == '"')
            index += 1
        if quoted:
            return None
        options, text = text[:index], text[index:].lstrip(" \t")
    parts = text.split(None, 2)
    if len(parts) < 2 or not _KEY_TYPE.fullmatch(parts[0]) or not re.fullmatch(r"[A-Za-z0-9+/]+={0,3}", parts[1]):
        return None
    return {"options": options, "type": parts[0], "blob": parts[1], "comment": parts[2] if len(parts) > 2 else ""}


def _key_id(line: str) -> str:
    entry = parse_key_entry(line)
    return f"{entry['type']} {entry['blob']}" if entry else ""


def normalise_keys(data: bytes | None, *, add: str = "", remove_sha: Any = ()) -> dict:
    """The edited file (the PowerShell ``Update-KeysFile``): for each SHA-256 in ``remove_sha`` one line with that
    SHA dropped (``_owned_lines``: a record owns one line per SHA, so another line with the same text stays), and
    ``add`` appended with CRLF unless an active entry with the same type and blob is present; every other line keeps
    its bytes and line end, and a last line without one gets a CRLF before ``add``. ``data`` is ``None`` when nothing
    changes; ``empty`` when no non-blank line is left. ``ValueError`` when the file cannot be kept (``key_file_lines``),
    the edited file would be over the read limit (it could not be read back, so not undone) or ``add`` is not one line
    of printable ASCII."""
    if add and not re.fullmatch(r"[ -~]+", add):
        raise ValueError("a key line Ouroboros adds is printable ASCII")
    lines = key_file_lines(data)
    drop = _owned_lines(lines, remove_sha)
    ident, keep, added, found = _key_id(add) if add else "", [], "", False
    for index, line in enumerate(lines):
        if index in drop:
            continue
        core = line.strip(_BLANK)
        found = found or bool(ident and core and _key_id(core.decode("utf-8", "replace").lstrip("\ufeff")) == ident)
        keep.append(line)
    if add and not found:
        if keep and not keep[-1].endswith(b"\n"):
            keep.append(b"\r\n")
        keep.append(add.encode("ascii") + b"\r\n")
        added = line_sha256(add)
    changed = bool(added or drop)
    if changed and sum(map(len, keep)) > _READ_LIMIT:  # a file this reader would refuse could not be undone later
        raise ValueError("the key file would grow over 1 MiB, so it stays as it is")
    return {"changed": changed, "data": b"".join(keep) if changed else None, "added_sha": added, "removed": len(drop),
            "created": bool(added) and data is None, "empty": not any(line.strip(_BLANK) for line in keep)}


def _owned_lines(lines: list[bytes], shas: Any) -> set[int]:
    """The indexes of the lines a record of ``shas`` owns: for each SHA-256 one line whose stripped bytes have it, the
    last one written exactly as Ouroboros writes a line (those bytes and CRLF) or else the last one. Ouroboros adds a
    line only while no entry with its key is there, so a record owns at most one line per SHA; a copy made since is
    someone else's and stays (the PowerShell ``Get-OwnedLines``)."""
    cores = [line.strip(_BLANK) for line in lines]
    digests = [hashlib.sha256(core).hexdigest() if core else "" for core in cores]
    owned: set[int] = set()
    for sha in dict.fromkeys(shas or ()):
        found = [index for index, digest in enumerate(digests) if digest and digest == sha]
        exact = [index for index in found if lines[index] == cores[index] + b"\r\n"]
        if found:
            owned.add((exact or found)[-1])
    return owned


def fingerprint(text: str) -> str:
    """``SHA256:<base64>`` of a public key line, as ``ssh-keygen -l`` prints it."""
    tokens = text.split()
    if len(tokens) < 2:
        raise ValueError("not a public key line")
    digest = hashlib.sha256(base64.b64decode(tokens[1], validate=True)).digest()
    return "SHA256:" + base64.b64encode(digest).decode("ascii").rstrip("=")


def host_fingerprints(ssh_dir: str) -> list[str] | None:
    """The fingerprints of this computer's SSH host keys (``ssh_host_*_key.pub``); ``None`` when unreadable."""
    try:
        names = sorted(os.listdir(ssh_dir))
    except OSError:
        return None
    found = []
    for name in names:
        if re.fullmatch(r"ssh_host_[a-z0-9]+_key\.pub", name):
            try:
                with open(os.path.join(ssh_dir, name), "rb") as handle:
                    found.append(fingerprint(handle.read(16384).decode("ascii")))
            except (OSError, ValueError):
                continue
    return found


# --- sshd_config (D5) -------------------------------------------------------------------------------------------------

_DIRECTIVE = re.compile(r"\s*([A-Za-z]+)(?:\s*=\s*|\s+)(.*?)\s*$")


def _arguments(rest: str) -> list[str]:
    return [a or b or c for a, b, c in re.findall(r'"([^"]*)"|\'([^\']*)\'|(\S+)', rest)]


_ADMIN_KEYS_VALUE = "__programdata__/ssh/administrators_authorized_keys"


def _keys_value(args: list[str]) -> str:
    """An AuthorizedKeysFile value as Copy commands may quote it in a comment: printable ASCII, at most 200 bytes."""
    return re.sub(r"[^A-Za-z0-9 _./\\:%@{}-]", "?", " ".join(args))[:200]


def parse_sshd_access(text: str) -> dict:
    """Who sshd admits by this configuration text and which key file it reads, without running sshd.

    Top-level AllowUsers/AllowGroups accumulate and the first PasswordAuthentication, KbdInteractiveAuthentication
    and ChallengeResponseAuthentication win, each on its own (before OpenSSH 8.7 the last is a separate switch), as
    in sshd. ``Include``, any Deny*, access directives inside a Match block other than the stock
    ``Match Group administrators`` and groups beyond the stock pair make the result ``unknown_needs_admin``.
    ``admin_keys_file`` is ``administrators`` when the stock Match block names the stock file and no other Match
    block names one; ``user_keys_file`` is ``own`` when the top-level AuthorizedKeysFile includes
    ``.ssh/authorized_keys`` (the default does); otherwise ``custom``, and ``unknown`` with an ``Include``. The
    ``*_keys_value`` name the configured file only where it applies to that account whatever its Match criteria; when
    another Match block sets AuthorizedKeysFile, which file sshd reads depends on that block, so they are ``""`` and
    ``keys_by_match`` is true (the effective file is what ``sshd -T`` reports for the account)."""
    result = {"state": "known", "code": "parsed", "allow_groups": [], "allow_users": [],
              "password_authentication": None, "kbd_interactive_authentication": None,
              "challenge_response_authentication": None, "password_code": ""}
    issue, block, included = "", "", False
    keys: dict[str, list[str] | None] = {"top": None, "stock": None, "other": None}
    for raw in text.lstrip("\ufeff").replace("\u00ef\u00bb\u00bf", "", 1).splitlines():
        line = raw.strip()
        found = _DIRECTIVE.match(line) if line and not line.startswith("#") else None
        if found is None:
            continue
        word, args = found.group(1).lower(), _arguments(found.group(2))
        if word == "include":
            issue, included = issue or "include", True
        elif word == "match":
            block = "stock" if [a.lower() for a in args] == ["group", "administrators"] else "other"
        elif word == "authorizedkeysfile":
            keys[block or "top"] = keys[block or "top"] or args or [""]
        elif word in ("denyusers", "denygroups"):
            issue = issue or "deny"
        elif word in ("allowusers", "allowgroups"):
            if block:
                issue = issue or "match_access"
            else:
                result["allow_users" if word == "allowusers" else "allow_groups"].extend(a.lower() for a in args)
        elif word in ("passwordauthentication", "kbdinteractiveauthentication", "challengeresponseauthentication"):
            name = {"passwordauthentication": "password_authentication",
                    "kbdinteractiveauthentication": "kbd_interactive_authentication"}.get(
                word, "challenge_response_authentication")
            if block:
                result["password_code"] = result["password_code"] or "match_password"
            elif result[name] is None:
                if included:
                    result["password_code"] = result["password_code"] or "include"
                else:
                    result[name] = (args or [""])[0].lower()
    if not issue and (result["allow_users"] or any(g not in _STOCK_GROUPS for g in result["allow_groups"])):
        issue = "custom_access"
    if issue:
        result.update(state="unknown_needs_admin", code=issue)
    top = keys["top"] or [".ssh/authorized_keys"]
    own = any(value.replace("\\", "/").lower() in (".ssh/authorized_keys", "%h/.ssh/authorized_keys") for value in top)
    stock = [value.replace("\\", "/").lower() for value in keys["stock"] or []] == [_ADMIN_KEYS_VALUE]
    result.update(admin_keys_file="unknown" if included else "administrators" if stock and not keys["other"] else "custom",
                  user_keys_file="unknown" if included else "own" if own and not keys["other"] else "custom",
                  keys_by_match=bool(keys["other"]),
                  admin_keys_value="" if keys["other"] else _keys_value(keys["stock"] or top),
                  user_keys_value="" if keys["other"] else _keys_value(top))
    return result


# --- facts ------------------------------------------------------------------------------------------------------------

def uac_admin(elevation_type: int, member_admins: bool, admins_deny_only: bool) -> bool:
    """An administrator whose current token UAC filtered: Limited, or Default with Administrators present for deny."""
    return elevation_type == 3 or (elevation_type == 1 and not member_admins and admins_deny_only)


def _sid_text(raw: bytes) -> str:
    count = raw[1]
    authority = int.from_bytes(raw[2:8], "big")
    return "-".join(["S", str(raw[0]), str(authority), *map(str, struct.unpack(f"<{count}I", raw[8:8 + 4 * count]))])


def sid_bytes(text: str) -> bytes:
    parts = text.split("-")
    subs = [int(part) for part in parts[3:]]
    return bytes([int(parts[1]), len(subs)]) + int(parts[2]).to_bytes(6, "big") + struct.pack(f"<{len(subs)}I", *subs)


def _token_facts() -> dict:
    """This process token's user SID, elevation type and groups (Windows)."""
    import ctypes
    import ctypes.wintypes as wt

    from ouroboros.platform_layer import _advapi32, _kernel32  # declared in platform_win32_abi
    from ouroboros.platform_tcp_owner import _sid_bytes as sid_at

    token = wt.HANDLE()
    if not _advapi32.OpenProcessToken(_kernel32.GetCurrentProcess(), 0x0008, ctypes.byref(token)):
        raise OSError("this process token could not be opened")
    try:
        def read(info_class: int) -> Any:
            size = wt.DWORD(0)
            _advapi32.GetTokenInformation(token, info_class, None, 0, ctypes.byref(size))
            buffer = ctypes.create_string_buffer(max(size.value, 64))
            if not _advapi32.GetTokenInformation(token, info_class, buffer, ctypes.sizeof(buffer), ctypes.byref(size)):
                raise OSError(f"token information {info_class} could not be read")
            return buffer

        class _Group(ctypes.Structure):
            _fields_ = [("sid", ctypes.c_void_p), ("attributes", wt.DWORD)]

        token_user = read(1)  # its SID points into this buffer: kept referenced until the SID bytes are copied
        user = _sid_text(sid_at(ctypes.c_void_p.from_buffer(token_user).value))
        elevation = ctypes.c_uint32.from_buffer(read(18)).value
        buffer = read(2)
        count = ctypes.c_uint32.from_buffer(buffer).value
        groups = [(_sid_text(sid_at(group.sid)), group.attributes)
                  for group in (_Group * count).from_buffer(buffer, ctypes.sizeof(ctypes.c_void_p))]
    finally:
        _kernel32.CloseHandle(token)
    admins = [attributes for sid, attributes in groups if sid == script.SID_ADMINS]
    return {"sid": user, "elevation_type": elevation,
            "member_admins": any(a & 0x4 and not a & 0x10 for a in admins), "admins_deny_only": any(a & 0x10 for a in admins),
            "groups": [sid for sid, attributes in groups if attributes & 0x4 and not attributes & 0x10]}


def read_account() -> dict:
    """The account this process runs as: SID, name, profile folder and its administrator facts."""
    account = {"sid": "", "name": os.environ.get("USERNAME", ""), "domain": os.environ.get("USERDOMAIN", ""),
               "profile": os.environ.get("USERPROFILE", ""), "elevation_type": 0, "member_admins": False,
               "admins_deny_only": False, "groups": [], "error": ""}
    try:
        account.update(_token_facts() if _IS_WINDOWS else {"error": "not_windows"})
    except OSError as exc:
        account["error"] = str(exc) or "token_unreadable"
    return account


def _run_probe(argv: list[str], timeout: int) -> str:
    env = {name: value for name, value in os.environ.items() if name.upper() != "PSMODULEPATH"}
    completed = subprocess.run(argv, capture_output=True, timeout=timeout, stdin=subprocess.DEVNULL, env=env,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return completed.stdout.decode("ascii", "replace")


def probe_system(paths: dict, prober: Callable[[list, int], str]) -> dict:
    """The unelevated PowerShell facts: service, firewall rule, network profiles, OpenSSH Users members, name."""
    argv = [paths["powershell"], "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand",
            script.ps_encoded(script.DETECT_PS)]
    try:
        document = json.loads(base64.b64decode("".join(str(prober(argv, PROBE_TIMEOUT_SEC)).split()), validate=True))
        if not isinstance(document, dict):
            raise ValueError("the probe printed no object")
    except (subprocess.TimeoutExpired, OSError, ValueError, binascii.Error) as exc:
        log.warning("Windows hosting probe failed: %s", exc)
        document = {}
    def part(name: str, kind: type) -> Any:
        value = document.get(name)
        return value if isinstance(value, kind) else {"error": "probe_failed"}
    members = document.get("members_585")
    return {"service": part("service", dict), "rule": part("rule", dict), "profiles": part("profiles", list),
            "members_585": [str(m) for m in members] if isinstance(members, list) else None,
            "computer_name": str(document.get("computer_name") or os.environ.get("COMPUTERNAME", ""))}


def _text_fact(path: str) -> dict:
    """The file's text and the SHA-256 of its bytes (the elevated step compares it); a file over 1 MiB is unread."""
    try:
        with open(path, "rb") as handle:
            data = handle.read(_READ_LIMIT + 1)
    except FileNotFoundError:
        return {"absent": True}
    except OSError as exc:
        return {"error": str(exc) or "unreadable"}
    if len(data) > _READ_LIMIT:
        return {"error": "it is larger than 1 MiB"}
    return {"text": data.decode("latin-1"), "sha256": hashlib.sha256(data).hexdigest()}


def _exists_fact(path: str) -> bool | None:
    try:
        os.stat(path)
        return True
    except FileNotFoundError:
        return False
    except OSError:
        return None


_WRITE_BITS = 0x2 | 0x4 | 0x10 | 0x100 | 0x10000 | 0x40000 | 0x80000 | 0x10000000 | 0x40000000
_SYSTEM, _ADMINS = sid_bytes(script.SID_SYSTEM), sid_bytes(script.SID_ADMINS)


def keys_file_problem(owner: bytes, acl: bytes | None, user: bytes) -> str:
    """Why sshd's StrictModes would refuse a user's key file: an owner other than the user, SYSTEM or Administrators,
    or a write grant to anyone else (a read grant is fine). ``""`` when it would accept it. Pure."""
    from ouroboros.platform_tcp_owner import OWNER_RIGHTS_SID, dacl_entries

    trusted = {user, _SYSTEM, _ADMINS}
    if owner not in trusted:
        return "the key file is owned by another account"
    if acl is None:
        return "the key file lets every account write it"
    if (entries := dacl_entries(acl)) is None:
        return "the key file's access list could not be read"
    trusted.add(OWNER_RIGHTS_SID)  # Owner Rights stands for the owner, already one of the three
    for kind, mask, sid in entries:
        if kind not in (0, 1):
            return "the key file has an access entry this check does not read"
        if kind == 0 and mask & _WRITE_BITS and sid not in trusted:
            return "another account may write the key file"
    return ""


def read_user_keys(account: dict) -> dict:
    from ouroboros import confined_files

    if not account.get("profile"):
        return {"error": "profile_unknown"}
    folder = os.path.join(account["profile"], ".ssh")
    try:
        handle, _observed = confined_files.open_regular_file(folder, "authorized_keys")
    except OSError as exc:
        if isinstance(exc, FileNotFoundError) or exc.errno in (errno.ENOENT, errno.ENOTDIR):
            return {"data": None, "problem": ""}
        return {"error": str(exc) or "unreadable"}
    with handle:
        problem = ""
        if _IS_WINDOWS and account.get("sid"):
            from ouroboros.platform_tcp_owner import _handle_security

            owner, acl = _handle_security(handle.fileno())
            problem = keys_file_problem(owner, acl, sid_bytes(account["sid"]))
        data = handle.read(_READ_LIMIT + 1)
    if len(data) > _READ_LIMIT:
        return {"error": "it is larger than 1 MiB"}
    return {"data": data, "problem": problem}


def read_files(paths: dict, account: dict) -> dict:
    """The in-process facts: the server's files, the account's own key file and the host key fingerprints."""
    return {"sshd_exe": os.path.isfile(paths["sshd"]), "config": _text_fact(paths["sshd_config"]),
            "config_default": _text_fact(paths["sshd_config_default"]), "admin_keys": _exists_fact(paths["admin_keys"]),
            "user_keys": read_user_keys(account), "host_fingerprints": host_fingerprints(paths["ssh_dir"])}


_SHIM_TAILS = (("LOCALAPPDATA", "Ouroboros"), ("LOCALAPPDATA", "Programs", "Ouroboros"), ("ProgramFiles", "Ouroboros"))


def _cli_fact() -> dict:
    """Whether one of the fixed command locations holds this app's own ``ouroboros.cmd``."""
    from ouroboros import packaged_cli, packaged_cli_install

    try:
        runtime = packaged_cli.resolve_packaged_runtime()
        source = packaged_cli_install._packaged_wrapper_source(runtime.bundle_root, windows=True)
    except (packaged_cli.PackagedCLIError, OSError):
        return {"state": "not_applicable", "code": "source_install"}
    for variable, *tail in _SHIM_TAILS:
        if not os.environ.get(variable):
            continue
        target = pathlib.Path(os.environ[variable], *tail, "bin", "ouroboros.cmd")
        try:
            if packaged_cli_install._existing_action(target, source, force=False) == "refresh":
                return {"state": "ready", "code": "installed"}
        except (packaged_cli.PackagedCLIError, OSError):
            continue
    return {"state": "missing", "code": "not_installed"}


def _sign_in_fact() -> dict:
    from ouroboros import desktop_autostart

    try:
        return desktop_autostart.autostart_status()
    except OSError as exc:
        return {"state": "error", "error": str(exc)}


def _background_fact() -> dict:
    from ouroboros import desktop_autostart

    return desktop_autostart.background_status()


def detect(root: Any, *, prober: Callable | None = None, paths: dict | None = None, account: dict | None = None) -> dict:
    """The readiness view of this computer for ``root``; ``{"supported": False}`` off Windows."""
    if not supported():
        return {"supported": False}
    paths = paths or windows_paths()
    account = read_account() if account is None else account
    facts = {**probe_system(paths, prober or _run_probe), **read_files(paths, account), "account": account,
             "cli": _cli_fact(), "sign_in": _sign_in_fact(), "background": _background_fact()}
    return readiness(facts, load_state(root))


# --- readiness --------------------------------------------------------------------------------------------------------

def _ownership(facts: dict, receipt: dict | None, installed: bool = False) -> str:
    """``installed``: Ouroboros installed this server once (kept through Undo), so a stock one is still its own."""
    service = facts.get("service") or {}
    if "error" in service:
        return "unknown_needs_admin"
    if not service.get("exists"):
        return "absent"
    if not facts.get("sshd_exe"):
        return "foreign"  # an sshd service whose program lives elsewhere
    if receipt and receipt.get("server") in ("installed", "adopted"):
        return "ours"
    config, default = facts.get("config") or {}, facts.get("config_default") or {}
    if "error" in config or facts.get("admin_keys") is None:
        return "unknown_needs_admin"
    if facts.get("admin_keys"):
        return "foreign"
    stock = "adoptable"
    if not config.get("absent"):
        if "error" in default:
            return "unknown_needs_admin"
        stock = "adoptable" if "text" in default and config.get("text") == default["text"] else "foreign"
    return "ours" if stock == "adoptable" and installed else stock


_STOCK_CONFIG = ('AllowGroups administrators "openssh users"\nMatch Group administrators\n'
                 "  AuthorizedKeysFile __PROGRAMDATA__/ssh/administrators_authorized_keys\n")


def _effective_access(facts: dict, ownership: str) -> dict | None:
    if ownership == "absent":
        return parse_sshd_access(_STOCK_CONFIG)  # what the install's own sshd_config_default says
    config = facts.get("config") or {}
    if config.get("absent"):
        config = facts.get("config_default") or {}
    return parse_sshd_access(config["text"]) if "text" in config else None


def _service_item(facts: dict, ownership: str) -> tuple:
    service = facts.get("service") or {}
    if "error" in service:
        return "unknown", "service_unreadable"
    if ownership == "absent":
        return "missing", "not_installed"
    if service.get("status") != "Running":
        return "missing", "not_running"
    return ("ready", "running_automatic") if service.get("start_type") == "Automatic" else ("missing", "not_automatic")


def _rule_item(rule: dict) -> tuple:
    if "error" in rule:
        return "unknown", "rule_unreadable"
    if not rule.get("exists"):
        return "missing", "rule_absent"
    if not rule.get("enabled"):
        return "missing", "rule_disabled"
    if (rule.get("direction"), rule.get("action"), str(rule.get("protocol")).upper()) != ("Inbound", "Allow", "TCP") \
            or [str(port) for port in rule.get("local_ports") or []] != ["22"]:  # Set-SshRule's own test
        return "missing", "rule_not_tcp22"
    profiles = set(rule.get("profiles") or [])
    if profiles & {"Any", "Public"}:
        return "missing", "open_on_public"
    return ("ready", "domain_private") if "Private" in profiles else ("missing", "private_closed")


def _network_item(profiles: Any) -> tuple:
    if not isinstance(profiles, list):
        return "unknown", "profiles_unreadable", []
    if not profiles:
        return "unknown", "no_network", []
    public = [p for p in profiles if isinstance(p, dict) and p.get("category") == "Public"]
    # Consent names the network itself (its profile id and name), with every interface attached to it.
    grouped: dict[str, dict] = {}
    aliases: dict[str, list[str]] = {}
    for p in public:
        ident = p.get("instance_id")
        if not (isinstance(ident, str) and NETWORK_ID.fullmatch(ident)):
            continue
        alias = str(p.get("alias", "")).strip()
        if ident not in grouped:
            grouped[ident] = {"id": ident, "name": str(p.get("name", "")), "alias": alias,
                              "index": int(p.get("index", -1)), "to": "Private"}
            aliases[ident] = [alias] if alias else []
        else:
            if not grouped[ident]["name"] and p.get("name"):
                grouped[ident]["name"] = str(p.get("name", ""))
            if alias and alias not in aliases[ident]:
                aliases[ident].append(alias)
    for ident, entry in grouped.items():
        entry["alias"] = ", ".join(aliases[ident])
    offer = list(grouped.values())
    return ("missing", "public_network", offer) if public else ("ready", "private_or_domain", [])


def _account_item(facts: dict, account: dict, access: dict | None, ownership: str, admin: bool) -> tuple:
    if account.get("error") or not account.get("sid"):
        return "unknown", "account_unreadable"
    if access is None:
        return "unknown_needs_admin", "config_unreadable"
    if access["state"] != "known":
        return "unknown_needs_admin", access["code"]
    groups = access["allow_groups"]
    members = facts.get("members_585")
    member = script.SID_OPENSSH_USERS in (account.get("groups") or []) or account["sid"] in (members or [])
    if not groups or (admin and "administrators" in groups) or (member and "openssh users" in groups):
        return "ready", "allowed"
    if "openssh users" not in groups:
        return "missing", "group_not_allowed"
    return ("unknown", "membership_unreadable") if members is None else ("missing", "not_in_openssh_users")


def _key_file(access: dict | None, admin: bool) -> str:
    """The key file sshd reads for this account: ``administrators`` or ``own`` (the files Setup writes),
    ``custom``, or ``unknown`` when the configuration is unread or includes other files."""
    if access is None:
        return "unknown"
    return access["admin_keys_file" if admin else "user_keys_file"]


def _key_item(facts: dict, account: dict, receipt: dict | None, admin: bool, key_file: str) -> tuple:
    if account.get("error") or not account.get("sid"):
        return "unknown", "account_unreadable"
    if key_file == "unknown":
        return "unknown_needs_admin", "key_file_unknown"
    if key_file == "custom":
        return "missing", "custom_key_file"
    if admin:
        present = facts.get("admin_keys")
        if present is None:
            return "unknown_needs_admin", "admin_keys_unreadable"
        if not present:
            return "missing", "admin_keys_absent"
        written = receipt and receipt.get("target_sid") == account["sid"] and \
            (receipt.get("key_lines_added") or {}).get("admin")
        return ("ready", "authorized_by_receipt") if written else ("unknown_needs_admin", "admin_keys_unreadable")
    keys = facts.get("user_keys") or {}
    if "error" in keys:
        return "unknown", "keys_unreadable"
    if keys.get("data") is None:
        return "missing", "keys_absent"
    if keys.get("problem"):
        return "missing", "keys_file_custody"
    present = any(parse_key_entry(line) for line in decode_key_lines(keys["data"]))
    return ("ready", "keys_present") if present else ("missing", "no_keys")


def _password_item(facts: dict, ownership: str, own_install: bool, access: dict | None) -> tuple:
    if ownership == "foreign":
        return "not_applicable", "foreign_server"
    if ownership == "adoptable" or (ownership == "ours" and not own_install):
        return "not_applicable", "adopted_server"
    if ownership == "absent":
        return "missing", "after_install"
    if access is None or ownership == "unknown_needs_admin":
        return "unknown_needs_admin", "config_unreadable"
    if access["password_code"]:
        return "unknown_needs_admin", access["password_code"]
    off = all(access[name] == "no" for name in ("password_authentication", "kbd_interactive_authentication",
                                                  "challenge_response_authentication"))
    return ("ready", "password_off") if off else ("missing", "password_on")


def _switch_item(fact: dict) -> tuple:
    state = (fact or {}).get("state")
    if state == "unavailable":
        return "not_applicable", "not_packaged_desktop"
    return {"on": ("ready", "on"), "off": ("missing", "off")}.get(state, ("unknown", str(state or "unreadable")))


def _login_name(account: dict, computer: str) -> str:
    name, domain = account.get("name", ""), account.get("domain", "")
    return name if not domain or domain.upper() == computer.upper() else f"{name}@{domain}"


def readiness(facts: dict, state: dict) -> dict:
    """The card's items from the gathered facts and the stored state. Pure."""
    receipt = state.get("receipt") if state.get("readable", True) else None
    account = facts.get("account") or {}
    installed_once = bool(state.get("installed_by_ouroboros")) and state.get("readable", True)
    ownership = _ownership(facts, receipt, installed_once)
    own_install = ownership == "ours" and (bool(receipt and receipt.get("own_install")) or installed_once)
    filtered = uac_admin(int(account.get("elevation_type") or 0), bool(account.get("member_admins")),
                         bool(account.get("admins_deny_only")))
    admin = filtered or bool(account.get("member_admins"))
    access = _effective_access(facts, ownership)
    key_file = _key_file(access, admin)
    config = facts.get("config") or {}
    network = _network_item(facts.get("profiles"))
    service = facts.get("service") or {}
    if "error" in service:
        installed = ("unknown", "service_unreadable")
    elif service.get("exists"):
        installed = ("ready", "installed" if facts.get("sshd_exe") else "installed_elsewhere")
    else:
        installed = ("missing", "service_absent" if facts.get("sshd_exe") else "not_installed")
    owned = {"ours": ("ready", "ours"), "adoptable": ("ready", "adoptable"),
             "foreign": ("not_applicable", "foreign_server"), "absent": ("not_applicable", "not_installed")}
    cli = facts.get("cli") or {}
    hosting = (("ready", "on") if state.get("hosting") else ("missing", "off")) if state.get("readable", True) \
        else ("unknown", "state_unreadable")
    entries = {
        "server_installed": installed,
        "server_ownership": owned.get(ownership, ("unknown_needs_admin", "unreadable")),
        "service_running_auto": _service_item(facts, ownership),
        "firewall_rule": _rule_item(facts.get("rule") or {}),
        "network_category": network[:2],
        "account_allowed": _account_item(facts, account, access, ownership, admin),
        "key_authorized": _key_item(facts, account, receipt, admin, key_file),
        "password_login_off": _password_item(facts, ownership, own_install, access),
        "cli_installed": (cli.get("state") if cli.get("state") in ("ready", "missing", "not_applicable") else "unknown",
                          str(cli.get("code") or "unreadable")),
        "starts_at_sign_in": _switch_item(facts.get("sign_in")),
        "keeps_running": _switch_item(facts.get("background")),
        "hosting_on": hosting,
    }
    items = [{"id": name, "state": entries[name][0], "code": entries[name][1]} for name in ITEM_ORDER]
    items[ITEM_ORDER.index("network_category")]["offer"] = network[2]
    computer = str(facts.get("computer_name") or "")
    prints = facts.get("host_fingerprints")
    first = None if ownership == "absent" else {
        "user": _login_name(account, computer), "computer": computer, "fingerprints": list(prints or []),
        "state": "ready" if prints else "unknown"}
    return {"supported": True, "items": items, "hosting": bool(state.get("hosting")) and state.get("readable", True),
            "receipt_present": receipt is not None, "first_connect": first,
            "account": {"sid": account.get("sid", ""), "name": _login_name(account, computer),
                        "is_admin_target": admin, "uac_admin": filtered,
                        "elevation_type": int(account.get("elevation_type") or 0), "key_file": key_file,
                        "key_file_value": (access or {}).get("admin_keys_value" if admin else "user_keys_value", ""),
                        "key_file_by_match": bool((access or {}).get("keys_by_match"))},
            # What the elevated step checks again before it changes anything (``None``: the file was not read).
            "server": {"ownership": ownership, "own_install": own_install,
                       "service_exists": bool(service.get("exists")) if "error" not in service else None,
                       "config_sha256": "" if config.get("absent") else config.get("sha256"),
                       "admin_keys_exists": facts.get("admin_keys")}}


def pending_items(view: dict) -> list[dict]:
    """The items the card lists: missing, unknown or needing an administrator to read."""
    return [item for item in view.get("items", []) if item.get("state") in PENDING]


# --- persisted switch and receipt -------------------------------------------------------------------------------------

_STATE_LOCK = threading.RLock()
_NOTED: dict[str, tuple] = {}


def _state_path(root: Any) -> pathlib.Path:
    return pathlib.Path(root) / "state" / STATE_NAME


def _read_private(path: pathlib.Path) -> bytes:
    """The file's bytes from one descriptor, after its owner and permissions passed (owner-only)."""
    from ouroboros import confined_files

    handle, observed = confined_files.open_regular_file(path.parent, path.name)
    with handle:
        if _IS_WINDOWS:
            from ouroboros.platform_tcp_owner import verify_windows_private_handle

            verify_windows_private_handle(handle.fileno())
        elif observed.st_uid != os.getuid() or observed.st_mode & 0o077:
            raise PermissionError("another account owns it or may read it")
        return handle.read(1 << 20)


_STEP_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")


def load_state(root: Any) -> dict:
    """``{"version", "hosting", "receipt", "installed_by_ouroboros", "recorded_steps", "readable"}``; an absent file
    is hosting off with no receipt. ``installed_by_ouroboros`` says this Ouroboros installed the OpenSSH Server once;
    Undo keeps it. ``recorded_steps`` names the stage folders whose elevated result is already in the receipt and that
    may still be on disk, so a folder that could not be removed never applies its result twice. A present file that
    could not be read is ``readable: False`` with ``read_failed``; one whose bytes are no state document, without."""
    empty = {"version": 1, "hosting": False, "receipt": None, "installed_by_ouroboros": False, "recorded_steps": [],
             "readable": True}
    try:
        document = json.loads(_read_private(_state_path(root)))
    except OSError as exc:
        if isinstance(exc, FileNotFoundError) or exc.errno in (errno.ENOENT, errno.ENOTDIR):
            return empty
        return {**empty, "readable": False, "read_failed": True, "error": str(exc) or "unreadable"}
    except ValueError as exc:
        return {**empty, "readable": False, "error": f"not JSON: {exc}"}
    if not (isinstance(document, dict) and document.get("version") == 1 and isinstance(document.get("hosting"), bool)
            and (document.get("receipt") is None or isinstance(document.get("receipt"), dict))
            and isinstance(document.get("installed_by_ouroboros", False), bool)
            and isinstance(steps := document.get("recorded_steps", []), list) and len(steps) <= 256
            and all(isinstance(step, str) and _STEP_NAME.fullmatch(step) for step in steps)):
        return {**empty, "readable": False, "error": "not a hosting state document"}
    return {"version": 1, "hosting": document["hosting"], "receipt": document.get("receipt"),
            "installed_by_ouroboros": document.get("installed_by_ouroboros", False), "recorded_steps": list(steps),
            "readable": True}


def save_state(root: Any, *, hosting: bool, receipt: dict | None, installed_by_ouroboros: bool = False,
               recorded_steps: list[str] | None = None) -> None:
    document: dict[str, Any] = {"version": 1, "hosting": bool(hosting), "receipt": receipt}
    if installed_by_ouroboros:  # absent means False, so a file written before this field reads the same
        document["installed_by_ouroboros"] = True
    if recorded_steps:  # absent means none, likewise
        document["recorded_steps"] = list(recorded_steps)
    write_owner_only_bytes(_state_path(root), (json.dumps(document, sort_keys=True) + "\n").encode("utf-8"))


def _note_unreadable(root: Any, error: str) -> None:
    """Log one event per unreadable version of the state file."""
    path = _state_path(root)
    try:
        observed = os.stat(path)
        signature = (observed.st_size, observed.st_mtime_ns)
    except OSError:
        signature = ()
    if _NOTED.get(str(path)) == signature:
        return
    _NOTED[str(path)] = signature
    log.warning("Windows hosting state %s is unreadable (%s): hosting stays off", path, error)
    append_jsonl(pathlib.Path(root) / "logs" / "events.jsonl",
                 {"ts": utc_now_iso(), "type": "windows_hosting_state_unreadable", "error": error})


def hosting_enabled(root: Any) -> bool:
    """The owner's persisted hosting switch; ``False`` off Windows and when the state file is unreadable."""
    if not supported():
        return False
    state = load_state(root)
    if not state["readable"]:
        _note_unreadable(root, state.get("error", ""))
    return bool(state["hosting"]) and state["readable"]


def update_state(root: Any, change: Callable[[dict], dict | None], *, refuse_unreadable: bool = False) -> None:
    """Read, change and write the state file under one lock. A file whose bytes are no state document is kept aside
    first; one that could not be read at all (``read_failed``: its access, owner or a passing Windows lock), or any
    unreadable one with ``refuse_unreadable`` (a record of changes), is left as it is and ``OSError`` raised, so a
    fresh record never stands over changes an unreadable one names. ``change`` returns the fields it changes
    (``hosting``, ``receipt``, ``installed_by_ouroboros``, ``recorded_steps``), or ``None`` to write nothing; the
    others keep their stored values."""
    with _STATE_LOCK:
        state = load_state(root)
        if not state["readable"] and (refuse_unreadable or state.get("read_failed")):
            _note_unreadable(root, state.get("error", ""))
            raise OSError(f"the hosting state file could not be read: {state.get('error', '')}")
        if not state["readable"]:
            _note_unreadable(root, state.get("error", ""))
            path = _state_path(root)
            os.replace(path, path.with_name(f"{STATE_NAME}.unreadable-{time.time_ns()}"))
            state = {"version": 1, "hosting": False, "receipt": None, "installed_by_ouroboros": False,
                     "recorded_steps": [], "readable": True}
        changed = change(state)
        if changed is not None:
            fields = {name: state[name] for name in ("hosting", "receipt", "installed_by_ouroboros", "recorded_steps")}
            save_state(root, **{**fields, **changed})


def set_hosting(root: Any, on: bool) -> None:
    """Persist the owner's switch; the receipt stays as it is. ``OSError``: the file could not be read or written."""
    update_state(root, lambda state: {"hosting": bool(on)})
