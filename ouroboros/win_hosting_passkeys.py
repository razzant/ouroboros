"""Approving a Windows hosting change with a passkey from another device (#4963).

The owner binds a passkey once from a trusted context on this Windows computer, then approves a change from a browser
on another device. That browser shows the same preview the desktop dialog shows (``win_hosting_consent``), and the
passkey answers a challenge kept with that preview's id and basis, with user verification required. python-fido2's
WebAuthn server (``fido2.server.Fido2Server``) checks the answer: its type, the exact origin, no cross-origin use, the
challenge, the RP ID hash, the user present and user verified flags, the algorithm and the signature. The sign counter
is checked here. Then ``win_hosting_consent.approve`` marks that one preview approved, and the press uses it once, as
it uses a desktop approval. A passkey approves only what the owner chose to manage from a browser
(``win_hosting_consent.remote_scope``): adding or removing this standard account's own SSH keys, and adding or
removing passkeys. A preview that needs administrator rights answers 409 ``elevation_not_delegated``; the switch,
Setup, Undo and a key change the server cannot read as in that scope answer 409 ``approval_local_only``: they are
approved in the desktop app on this computer.

Binding. A browser at the site's https address makes a credential (``register_begin``, ``register_finish``). It is kept
in memory as pending, with a match code shown in that browser and in the preview, until an ``add_passkey`` change adds
it. That change is approved in the desktop app on this computer (the first passkey can come only that way) or by a
passkey already added. The site is the origin the browser used: https and a host name, not an IP address (a WebAuthn
RP ID is a domain). The owner sees it in the preview before approving, so an HTTP request alone never sets it. Plain
HTTP, an IP address, the network password of the panel and a linked peer approve nothing. It needs Python 3.11 or
later with ``fido2`` (``available``); without them the page says why and approval in the desktop app stays.

A passkey proves that whoever approved held it and unlocked it. A synced passkey works on every device it syncs to,
so it names no single device, and it grants no Windows rights. Removing passkeys (one, or all of them: approval from
other devices off) is a change like the others (``remove_passkey``), approved in the desktop app or with a passkey.
Under the one lock that also answers passkeys, the removal withdraws every approval the removed ones gave that no
press used yet and drops the passkey answers in progress; an answer checks its credential and records its approval
under that lock too, so none from a removed passkey lands after the removal. The list is
``state/win_hosting_passkeys.json``, owner-only: public keys, their sites, names and counters, no secret. Pending
credentials and ceremonies live in memory and a restart forgets them.
"""

from __future__ import annotations

import base64
import errno
import hashlib
import ipaddress
import json
import logging
import pathlib
import secrets
import sys
import threading
import time
import urllib.parse
from typing import Any, Callable

from ouroboros import win_hosting, win_hosting_consent
from ouroboros.utils import utc_now_iso, write_owner_only_bytes
from ouroboros.win_hosting import HostingError

log = logging.getLogger(__name__)

STORE_NAME = "win_hosting_passkeys.json"
MAX_PASSKEYS = 8
MAX_PENDING = 4
MAX_CEREMONIES = 8
PENDING_TTL = 600.0
CEREMONY_TTL = 180.0
_NAME_MAX = 60

_LOCK = threading.RLock()
_NONCE = secrets.token_bytes(16)
_PENDING: dict[str, dict] = {}  # pending_id -> a made credential no change has added yet
_CEREMONIES: dict[str, dict] = {}  # token -> one begun registration or approval


def _clock() -> float:
    return time.monotonic()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def available() -> str:
    """``""`` when this installation can check passkeys, else the reason it cannot."""
    if sys.version_info < (3, 11):
        return "approval from another device needs Ouroboros running on Python 3.11 or later"
    try:
        import fido2.server  # noqa: F401
    except ImportError:
        return "approval from another device needs the fido2 package, which this installation does not have"
    return ""


def _require_available() -> None:
    if why := available():
        raise HostingError("passkeys_unavailable", f"{why}; approve in the Ouroboros app on this Windows computer", 501)


def site(origin: Any) -> dict:
    """The site a browser request came from (its ``Origin``), when passkeys can work there: https and a host name.
    409 ``passkey_site_unusable`` otherwise."""
    text = origin if isinstance(origin, str) else ""
    parsed = urllib.parse.urlsplit(text)
    host = parsed.hostname or ""
    try:
        ipaddress.ip_address(host)
        numeric = True
    except ValueError:
        numeric = False
    if parsed.scheme != "https" or not host or numeric or text != f"https://{parsed.netloc}" or parsed.username \
            or text != text.lower():
        raise HostingError("passkey_site_unusable", "passkeys work only when this page is opened at its https address "
                           "with a host name (not plain HTTP or an IP address); approve in the Ouroboros app on this "
                           "Windows computer", 409)
    return {"origin": text, "rp_id": host}


def _server(where: dict) -> Any:
    from fido2.server import Fido2Server, reject_cross_origin

    return Fido2Server({"id": where["rp_id"], "name": "Ouroboros"}, verify_origin=lambda seen: seen == where["origin"],
                       verify_top_origin=reject_cross_origin, timeout=int(CEREMONY_TTL * 1000))


# --- the stored list ----------------------------------------------------------------------------------------------------

def _path(root: Any) -> pathlib.Path:
    return pathlib.Path(root) / "state" / STORE_NAME


_FIELDS = {"id": str, "data": str, "origin": str, "rp_id": str, "name": str, "added": str, "counter": int,
           "fingerprint": str, "last_used": str}


def _load(root: Any) -> list[dict]:
    try:
        document = json.loads(win_hosting._read_private(_path(root)))
    except OSError as exc:
        if isinstance(exc, FileNotFoundError) or exc.errno in (errno.ENOENT, errno.ENOTDIR):
            return []
        raise HostingError("passkeys_unreadable", f"the passkey list could not be read: {exc}", 503) from None
    except ValueError as exc:
        raise HostingError("passkeys_unreadable", f"the passkey list is not JSON: {exc}", 503) from None
    entries = document.get("passkeys") if isinstance(document, dict) and document.get("schema") == 1 else None
    if not isinstance(entries, list) or len(entries) > MAX_PASSKEYS or not all(
            isinstance(entry, dict) and set(entry) == set(_FIELDS)
            and all(isinstance(entry[name], kind) for name, kind in _FIELDS.items()) for entry in entries):
        raise HostingError("passkeys_unreadable", "the passkey list is not one Ouroboros wrote", 503)
    return entries


def _save(root: Any, entries: list[dict]) -> None:
    write_owner_only_bytes(_path(root), (json.dumps({"schema": 1, "passkeys": entries}, sort_keys=True) + "\n")
                           .encode("utf-8"))


def _fingerprint(credential_id: bytes) -> str:
    digest = hashlib.sha256(credential_id).hexdigest()[:12].upper()
    return " ".join(digest[index:index + 4] for index in range(0, 12, 4))


def _public(entry: dict) -> dict:
    return {name: entry[name] for name in ("id", "name", "origin", "added", "last_used", "fingerprint")}


def _prune(now: float) -> None:
    for table in (_PENDING, _CEREMONIES):
        for key in [key for key, entry in table.items() if entry["expires"] <= now]:
            del table[key]


def _keep(table: dict, limit: int, entry: dict) -> str:
    while len(table) >= limit:  # the oldest goes first
        del table[min(table, key=lambda key: table[key]["expires"])]
    key = secrets.token_hex(16)
    table[key] = entry
    return key


def view(root: Any) -> dict:
    """What the Host computer card shows: whether passkeys work in this installation, the added ones (each with the
    website it works at) and the pending ones. Passive; never a credential's public key."""
    why = available()
    with _LOCK:
        _prune(_clock())
        entries = _load(root)
        now = _clock()
        pending = [{"pending_id": key, "origin": entry["origin"], "name": entry["name"],
                    "fingerprint": entry["fingerprint"], "code": entry["code"],
                    "expires_in": max(0, int(entry["expires"] - now))} for key, entry in _PENDING.items()]
    return {"available": not why, "unavailable_reason": why, "max": MAX_PASSKEYS,
            "passkeys": [_public(entry) for entry in entries], "pending": pending}


# --- binding a passkey ------------------------------------------------------------------------------------------------

def _name(value: Any) -> str:
    text = " ".join(str(value or "").split())[:_NAME_MAX]
    return text if text and text.isprintable() else "Passkey"


def register_begin(root: Any, origin: Any, name: Any = "") -> dict:
    """Begin making a credential for this site: ``{"token", "options"}`` (the ``publicKey`` creation options as
    JSON, user verification required). Adds nothing."""
    _require_available()
    where = site(origin)
    with _LOCK:
        entries = _load(root)
        if len(entries) >= MAX_PASSKEYS:
            raise HostingError("passkeys_full", f"at most {MAX_PASSKEYS} passkeys; remove one first", 409)
        from fido2.webauthn import AttestedCredentialData

        user = {"id": hashlib.sha256(b"ouroboros-hosting:" + str(root).encode("utf-8")).digest()[:16],
                "name": "ouroboros-hosting", "displayName": "Ouroboros: approve changes to this Windows computer"}
        options, state = _server(where).register_begin(
            user, credentials=[AttestedCredentialData(_unb64(entry["data"])) for entry in entries
                               if entry["rp_id"] == where["rp_id"]],
            resident_key_requirement="preferred", user_verification="required")
        now = _clock()
        _prune(now)
        token = _keep(_CEREMONIES, MAX_CEREMONIES, {"kind": "register", "site": where, "name": _name(name),
                                                    "state": state, "expires": now + CEREMONY_TTL})
    return {"token": token, "options": dict(options)["publicKey"]}


def _ceremony(token: Any, kind: str, origin: Any) -> dict:
    with _LOCK:
        _prune(_clock())
        entry = _CEREMONIES.pop(token, None) if isinstance(token, str) else None
    if entry is None or entry["kind"] != kind:
        raise HostingError("passkey_ceremony_unknown", "this passkey request expired or was already answered; start "
                           "again", 409)
    if site(origin) != entry["site"]:
        raise HostingError("passkey_site_unusable", "the answer came from another address than the request", 409)
    return entry


def register_finish(root: Any, origin: Any, token: Any, credential: Any) -> dict:
    """Check the browser's new credential and keep it pending: ``{"pending_id", "code", "fingerprint"}``. It does
    nothing until an ``add_passkey`` change adds it."""
    _require_available()
    entry = _ceremony(token, "register", origin)
    try:
        made = _server(entry["site"]).register_complete(entry["state"], credential)
    except (ValueError, KeyError, TypeError) as exc:
        raise HostingError("passkey_refused", f"the passkey's answer did not check out: {exc}", 400) from None
    data = made.credential_data
    fingerprint = _fingerprint(data.credential_id)
    with _LOCK:
        if any(stored["id"] == _b64(data.credential_id) for stored in _load(root)):
            raise HostingError("passkey_known", "this passkey is already added", 409)
        now = _clock()
        _prune(now)
        pending = {"site": entry["site"], "origin": entry["site"]["origin"], "name": entry["name"], "data": bytes(data),
                   "id": data.credential_id, "counter": int(made.counter), "fingerprint": fingerprint,
                   "expires": now + PENDING_TTL}
        pending_id = _keep(_PENDING, MAX_PENDING, pending)
        number = int.from_bytes(hashlib.sha256(_NONCE + pending_id.encode() + data.credential_id).digest()[:6], "big")
        pending["code"] = f"{number % 10 ** 8:08d}"[:4] + " " + f"{number % 10 ** 8:08d}"[4:]
    log.info("Windows hosting: a new passkey %s waits to be added", fingerprint)
    return {"pending_id": pending_id, "code": pending["code"], "fingerprint": fingerprint}


def add_subject(root: Any, pending_id: Any) -> dict:
    """What adding the pending credential acts on now; 409 ``passkey_pending_unknown`` when it is gone."""
    with _LOCK:
        _prune(_clock())
        pending = _PENDING.get(pending_id) if isinstance(pending_id, str) else None
        count = len(_load(root))
    if pending is None:
        raise HostingError("passkey_pending_unknown", "this new passkey expired or was already added; add it again "
                           "from that device", 409)
    return {"kind": "add_passkey", "installation": str(root), "account": win_hosting.read_account(), "count": count,
            "passkey": {"pending": pending_id, "origin": pending["origin"], "name": pending["name"],
                        "fingerprint": pending["fingerprint"], "code": pending["code"]}}


def add_passkey(root: Any, pending_id: Any, *, consent: Callable[[dict], Any]) -> dict:
    """Add the pending credential; ``consent`` sees the subject right before the write and raises to refuse it."""
    with _LOCK:
        press = add_subject(root, pending_id)
        consent(press)
        pending = _PENDING.pop(pending_id)
        entries = _load(root)
        if len(entries) >= MAX_PASSKEYS:
            raise HostingError("passkeys_full", f"at most {MAX_PASSKEYS} passkeys; remove one first", 409)
        entries.append({"id": _b64(pending["id"]), "data": _b64(pending["data"]), "origin": pending["origin"],
                        "rp_id": pending["site"]["rp_id"], "name": pending["name"],
                        "added": utc_now_iso("seconds"), "counter": pending["counter"],
                        "fingerprint": pending["fingerprint"], "last_used": ""})
        _save(root, entries)
    log.info("Windows hosting: passkey %s added for %s", pending["fingerprint"], pending["origin"])
    return view(root)


def remove_subject(root: Any, credential_id: Any = "") -> dict:
    """What removing the passkey ``credential_id`` (every one when empty: approval from other devices off) acts on
    now; 404 ``passkey_unknown`` when there is none such."""
    with _LOCK:
        _prune(_clock())
        entries = _load(root)
        gone = [entry for entry in entries if not credential_id or entry["id"] == credential_id]
        pending = len(_PENDING)
    if not gone:
        raise HostingError("passkey_unknown", "no such passkey" if credential_id else "no passkey is added", 404)
    return {"kind": "remove_passkey", "installation": str(root), "account": win_hosting.read_account(),
            "all": not credential_id, "passkeys": [_public(entry) for entry in gone],
            "others": len(entries) - len(gone), "pending": pending if not credential_id else 0}


def remove(root: Any, credential_id: Any = "", *, consent: Callable[[dict], Any]) -> dict:
    """Remove one passkey, or every one when ``credential_id`` is empty (approval from other devices off). ``consent``
    sees the subject right before the write and raises to refuse it. Under the same lock, approvals the removed ones
    gave that no press used yet are withdrawn and passkey answers in progress are dropped."""
    with _LOCK:
        press = remove_subject(root, credential_id)
        consent(press)
        gone = {entry["id"] for entry in press["passkeys"]}
        _save(root, [entry for entry in _load(root) if entry["id"] not in gone])
        if press["all"]:
            _PENDING.clear()
        for key in [key for key, entry in _CEREMONIES.items() if entry["kind"] == "approve"]:
            del _CEREMONIES[key]
        withdrawn = win_hosting_consent.withdraw({f"passkey:{entry['fingerprint']}" for entry in press["passkeys"]})
    log.info("Windows hosting: %d passkey(s) removed, %d approval(s) withdrawn", len(gone), withdrawn)
    return view(root)


# --- approving one change -----------------------------------------------------------------------------------------------

def approve_begin(root: Any, origin: Any, preview_id: Any) -> dict:
    """Begin approving the open preview ``preview_id`` with a passkey of this site: ``{"token", "options"}``."""
    _require_available()
    where = site(origin)
    preview = win_hosting_consent.read_preview(preview_id)
    if not preview["remote"]:
        raise HostingError("elevation_not_delegated" if preview["elevated"] else "approval_local_only",
                           preview["local_only"], 409)
    if preview["state"] != "pending":
        raise HostingError("approval_stale", "this change is no longer waiting for approval; review it again", 409)
    with _LOCK:
        entries = [entry for entry in _load(root) if entry["origin"] == where["origin"]]
        if not entries:
            raise HostingError("passkey_none", "no passkey is added for this address; add one, or approve in the "
                               "Ouroboros app on this Windows computer", 409)
        from fido2.webauthn import AttestedCredentialData

        options, state = _server(where).authenticate_begin(
            [AttestedCredentialData(_unb64(entry["data"])) for entry in entries], user_verification="required")
        now = _clock()
        _prune(now)
        token = _keep(_CEREMONIES, MAX_CEREMONIES, {"kind": "approve", "site": where, "state": state,
                                                    "preview_id": preview_id, "basis": preview["basis"],
                                                    "expires": now + CEREMONY_TTL})
    return {"token": token, "options": dict(options)["publicKey"]}


def approve_finish(root: Any, origin: Any, token: Any, credential: Any) -> dict:
    """Check the passkey's answer and approve that one preview: ``{"approved": true, "preview_id"}``."""
    _require_available()
    entry = _ceremony(token, "approve", origin)
    from fido2.webauthn import AttestedCredentialData, AuthenticationResponse

    with _LOCK:  # the list read, the counter and the approval under the lock a removal takes
        everything = _load(root)
        entries = [stored for stored in everything if stored["origin"] == entry["site"]["origin"]]
        try:
            matched = _server(entry["site"]).authenticate_complete(
                entry["state"], [AttestedCredentialData(_unb64(stored["data"])) for stored in entries], credential)
            counter = AuthenticationResponse.from_dict(credential).response.authenticator_data.counter
        except (ValueError, KeyError, TypeError) as exc:
            raise HostingError("passkey_refused", f"the passkey's answer did not check out: {exc}", 400) from None
        stored = next(item for item in everything if item["id"] == _b64(matched.credential_id))
        if (counter or stored["counter"]) and counter <= stored["counter"]:  # 0 then 0: an authenticator without one
            raise HostingError("passkey_counter", "this passkey's use counter did not move forward, so it may be a "
                               "copy: remove it and add it again", 409)
        stored.update(counter=int(counter), last_used=utc_now_iso("seconds"))
        _save(root, everything)
        if not win_hosting_consent.approve(entry["preview_id"], entry["basis"], by=f"passkey:{stored['fingerprint']}",
                                           remote=True):
            raise HostingError("approval_stale", "the change expired or changed before the passkey answered; review "
                               "it again", 409)
    log.info("Windows hosting change %s approved with passkey %s", entry["preview_id"][:8], stored["fingerprint"])
    return {"approved": True, "preview_id": entry["preview_id"]}
