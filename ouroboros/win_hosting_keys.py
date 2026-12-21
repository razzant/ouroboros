"""This account's own SSH keys that Ouroboros added, and taking one of them back (#4963).

On a standard Windows account sshd reads the account's own ``.ssh/authorized_keys``, so adding a pasted key there needs
no Windows administrator rights (``win_hosting_setup.authorize_key``). ``managed_keys`` lists the lines of that file
the Setup record says Ouroboros added and that are still there. ``revoke_key`` removes exactly one of them under the
same key file lock, keeps every other line byte for byte and leaves the SSH server, its service and the firewall as
they are. The record stops naming that line first (``win_hosting_setup._forget_then_remove``), so no retry after a
failure takes another line with the same text. Like every hosting change it is previewed
and approved once (``win_hosting_consent``), in the desktop app or with a passkey (the subject carries the account
and key source the server read, its ``scope``); the approval is used right before the removal. A key in the
administrators' shared list is not one of these: removing it needs Windows administrator rights (Undo on this
computer, or by hand), so it is never offered here.

Removing a key takes out only the line Ouroboros added (``win_hosting.normalise_keys``): another line of the file
with the same key, byte for byte the same or with other options or comment, stays, and the preview and the answer
count those it read. They promise nothing about sign-ins: whatever else the SSH server's settings admit stays as it is,
and so does an SSH session the key already opened. Linked computers' Circles links are separate: Ouroboros cannot tell which linked computer signs in with which key, so the
preview names every live link (the caller reads them, ``links``) and each is removed on its own in Circles.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Callable

from ouroboros import win_hosting
from ouroboros.win_hosting import HostingError

log = logging.getLogger(__name__)

_BLANK = b" \t\r\n"


def _recorded(root: Any) -> list[str]:
    state = win_hosting.load_state(root)
    if not state["readable"]:
        raise HostingError("state_unreadable", "the hosting state file could not be read", 503)
    receipt = state["receipt"] or {}
    return list((receipt.get("key_lines_added") or {}).get("user") or [])


def managed_keys(root: Any, *, admin: bool, account: dict | None = None) -> dict:
    """``{"keys": [{"sha", "type", "fingerprint", "comment"}], "admin": bool, "error": str}``: the lines of this
    account's own key file that Ouroboros added and that are still there, in file order; none for an account whose
    keys sshd reads from the administrators' list (``admin``, from detection). Passive."""
    from ouroboros import win_hosting_setup as setup

    if admin:
        return {"keys": [], "admin": True, "error": ""}
    account = account if account is not None else win_hosting.read_account()
    try:
        recorded = set(_recorded(root))
    except HostingError as exc:
        return {"keys": [], "admin": False, "error": exc.message}
    stopping = setup._note_path(root).is_file()
    current = win_hosting.read_user_keys(account) if recorded or stopping else {"data": None}
    if "error" in current:
        return {"keys": [], "admin": False, "error": f"the key file could not be read: {current['error']}"}
    stopped, unknown = setup.pending_removal(root, current.get("data"), account) if stopping else ([], "")
    if unknown:
        return {"keys": [], "admin": False, "error": unknown}
    recorded |= set(stopped)
    keys = []
    try:
        lines = win_hosting.key_file_lines(current.get("data"))
    except ValueError as exc:
        return {"keys": [], "admin": False, "error": str(exc)}
    for raw in lines:
        core = raw.strip(_BLANK)
        sha = hashlib.sha256(core).hexdigest() if core else ""
        if sha in recorded and sha not in {key["sha"] for key in keys}:
            tokens = core.decode("ascii", "replace").split()
            try:
                found = win_hosting.fingerprint(core.decode("ascii"))
            except ValueError:
                continue
            keys.append({"sha": sha, "type": tokens[0], "fingerprint": found, "comment": " ".join(tokens[2:])[:120]})
    return {"keys": keys, "admin": False, "error": ""}


def _same_key_lines(data: bytes | None, sha: str) -> int:
    """How many lines of the key file still hold the key of the line ``sha`` once the removal (the same
    ``normalise_keys`` edit) took out the line Ouroboros added: copies of that line and lines with the same type and
    blob under other options or comment (``win_hosting.parse_key_entry``). ``ValueError`` when the file cannot be kept
    or that line is not in it."""
    lines = win_hosting.key_file_lines(data)
    ident = next((win_hosting._key_id(core.decode("utf-8", "replace").lstrip("\ufeff")) for core in
                  (line.strip(_BLANK) for line in lines) if core and hashlib.sha256(core).hexdigest() == sha), "")
    written = win_hosting.normalise_keys(data, remove_sha=[sha])
    if not ident or written["removed"] != 1:
        raise ValueError("the line Ouroboros added is not a key entry it can find")
    return sum(1 for line in win_hosting.key_file_lines(written["data"]) if (core := line.strip(_BLANK))
               and win_hosting._key_id(core.decode("utf-8", "replace").lstrip("\ufeff")) == ident)


def subject(root: Any, sha: str, *, links: list[dict]) -> dict:
    """What revoking the key ``sha`` acts on now, read without a change; refused (409) unless it is one of
    ``managed_keys``."""
    from ouroboros import win_hosting_setup as setup

    view = setup._supported_view(root)
    if view["account"].get("is_admin_target"):
        raise HostingError("elevation_not_delegated", "this account's keys are in the administrators' shared list; "
                           "removing one needs Windows administrator rights on this computer (Undo, or by hand)", 409)
    setup._refuse_unwritable(view)
    account = win_hosting.read_account()
    found = managed_keys(root, admin=False, account=account)
    if found["error"]:
        raise HostingError("keys_unreadable", found["error"], 409)
    key = next((entry for entry in found["keys"] if entry["sha"] == sha), None)
    if key is None:
        raise HostingError("key_not_managed", "that key is not one Ouroboros added to this account's own key file, "
                           "or it is gone already", 409)
    current = win_hosting.read_user_keys(account)
    try:
        if "error" in current:
            raise ValueError(current["error"])
        same = _same_key_lines(current.get("data"), sha)
    except ValueError as exc:
        raise HostingError("keys_unreadable", f"the key file could not be read: {exc}", 409) from None
    elsewhere = [f"{same} other line{'s' if same > 1 else ''} with the same key"] if same else []
    return {"kind": "revoke_key", "installation": str(root), "account": account, "key": key, "elsewhere": elsewhere,
            "scope": {name: view["account"].get(name) for name in ("sid", "is_admin_target", "key_file")},
            "others": len(found["keys"]) - 1, "links": [{"label": str(link.get("label") or ""),
                                                          "link_id": str(link.get("link_id") or "")}
                                                         for link in links]}


def revoke_key(root: Any, sha: str, *, links: list[dict], consent: Callable[[dict], Any]) -> dict:
    """Remove the one key line ``sha`` from the Setup record, then from this account's own key file: ``{"removed":
    <fingerprint>, "elsewhere": <the lines of the file that still hold the key>, "keys": <managed_keys after>,
    "keys_error": <why they could not be read again; "" when read>}``. ``consent`` sees the subject read under the key file lock, right before
    the removal, and raises to refuse it."""
    from ouroboros import win_hosting_setup as setup

    account = win_hosting.read_account()
    with setup._keys_file_lock(account):
        press = subject(root, sha, links=links)
        consent(press)
        left = setup._forget_then_remove(root, account["sid"], account, [sha])
        if left:
            raise HostingError("keys_write_failed", f"the key stays: {left}", 409)
    log.info("Windows hosting: removed key %s from this account's own key file", press["key"]["fingerprint"])
    after = managed_keys(root, admin=False, account=account)
    return {"removed": press["key"]["fingerprint"], "elsewhere": press["elsewhere"], "keys": after["keys"],
            "keys_error": after["error"]}
