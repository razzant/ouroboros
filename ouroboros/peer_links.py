"""Links between two Ouroboros installations of one human: registry, keys and introduction.

A link is directional at both ends: each side keeps its own secret (``state/peer_links/<link_id>/token.json``,
written owner-only) to sign the letters it sends, and the sha256 of the other side's secret to recognise the
letters it receives. An introduction carries hashes only: the inviting side's in the invitation my human
pastes, the accepting side's in the ``introduce`` call that one-time invitation authorises. The registry
(``state/peer_links.json``) holds no secret. A key written before its link exists belongs to a dated row (an
invitation here, or an acceptance under way), and leaves with that row at its deadline unless a link took it;
one attempt holds an invitation or an acceptance at a time and takes back only what it made. The answers a link
delivered here are receipts beside its key (``replies/``), read by address only and removed with the link.
``peer_link_store`` reads and writes all these files.

The other installation is a place (``connector = provider = "ouroboros"``, ``account_id`` its install id,
``conversation_id`` the link id). Its two typed facts, ``mine`` and ``may_start``, are my human's choices at
their own door (``places`` ``set_peer``); a place on pause pauses the link. A new link starts paused with its
six-digit code unchecked: only my human's ``confirm`` on that side, after comparing the codes both installations
show, starts its place, so an invitation seen in the channel that carried it starts no work; declining the check
is an ordinary ``revoke``. The install id moves only with the data directory's path (``install_identity``): a
copy kept at the same path is indistinguishable from its original, which revocation and a new introduction close.
"""
from __future__ import annotations

import base64
import contextlib
import datetime as _dt
import hashlib
import hmac
import ipaddress
import json
import pathlib
import secrets
import urllib.parse
import uuid
from dataclasses import dataclass
from typing import Any, Mapping

from ouroboros.peer_link_store import (PeerLinkError, _drop_attempt_files, _drop_link_files, _live, _read_secret,
                                       _sha256, _valid_link_id, _write_secret, read_registry, update_registry)
from ouroboros.peer_tls import CERT_SHA256 as _KEY_SHA256  # one SHA-256 hex shape
from ouroboros.utils import utc_now_iso

PROTOCOL = 1
CONNECTOR = "ouroboros"
INVITE_PREFIX = "ouroboros-invite:1:"
INVITE_V2_PREFIX = "ouroboros-invite:2:"
INVITE_V3_PREFIX = "ouroboros-invite:3:"  # the TLS door: door_port on the host's 127.0.0.1 and its door_cert_sha256
INVITE_MAX_BYTES = 4096  # a longer text is refused before it is decoded
_INVITE_COMMON = {"link_id", "install_id", "label", "key_sha256", "token", "may_start", "expires_at"}
_INVITE_KEYS = {INVITE_PREFIX: _INVITE_COMMON | {"url"}, INVITE_V2_PREFIX: _INVITE_COMMON | {"door_dir"},
                INVITE_V3_PREFIX: _INVITE_COMMON | {"door_port", "door_cert_sha256"}}
_INVITE_TEXT = ("link_id", "install_id", "key_sha256", "token", "expires_at")  # non-empty strings; label a string
INVITE_TTL_SEC = 15 * 60
LINK_HEADER, INSTALL_HEADER, PROTOCOL_HEADER = "X-Ouroboros-Link", "X-Ouroboros-Install", "X-Ouroboros-Protocol"
INVITE_HEADER = "X-Ouroboros-Invite"
INTRODUCE_TIMEOUT_SEC = 20.0
_EMPTY_SHA = hashlib.sha256(b"").hexdigest()


def _deadline(seconds: float) -> str:
    return (_dt.datetime.now(_dt.timezone.utc) + _dt.timedelta(seconds=seconds)).isoformat()


def _new_secret() -> str:
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).rstrip(b"=").decode("ascii")


def link_code(link_id: str, install_a: str, install_b: str, key_a: str, key_b: str, *, cert_a: str = "",
              cert_b: str = "") -> str:
    """The six-digit check both sides show after an introduction (A invited, B accepted); no secret enters it.
    A v3 link binds both doors' ``door_cert_sha256`` too, A's first."""
    parts = ("ouroboros-link-code", link_id, install_a, install_b, key_a, key_b)
    if cert_a or cert_b:
        parts = ("ouroboros-link-code-v3", *parts[1:], cert_a, cert_b)
    return str(int(hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest(), 16))[:6]


def remote_invite_version() -> int:
    """The cross-machine invitation this installation writes: v3 (its TLS door) on Windows, v2 elsewhere."""
    from ouroboros import platform_layer

    return 3 if platform_layer.IS_WINDOWS else 2


def _own_install_id(root: Any) -> str:
    """This data root's install id, minted at its first use (the server's own root mints it at boot)."""
    from ouroboros.install_identity import acting_as, initialize_install

    with acting_as(root):
        return str(initialize_install()["id"])


def _current_install_id(root: Any) -> str:
    from ouroboros.install_identity import recorded_id

    return recorded_id(root)


def _text(value: Any, field: str, *, limit: int = 300, required: bool = True) -> str:
    if value is None and not required:
        return ""
    if not isinstance(value, str) or (required and not value.strip()) or len(value) > limit:
        raise PeerLinkError("invalid_request", f"{field} must be a string of at most {limit} characters")
    return value.strip()


def _label(value: Any, field: str) -> str:
    """A name for a linked Ouroboros: it becomes the author label of its letters (``recorded_author``)."""
    from ouroboros.dialogue_provenance import AUTHOR_LABEL_MAX

    text = _text(value, field, limit=AUTHOR_LABEL_MAX, required=False)
    return " ".join(text.split())


def _bool(value: Any, field: str) -> bool:
    if type(value) is not bool:
        raise PeerLinkError("invalid_request", f"{field} must be true or false")
    return value


def loopback_url(url: Any) -> bool:
    """An ``http`` loopback address on this computer (for same-computer URL links; channel links use derived Unix sockets)."""
    parts = urllib.parse.urlsplit(str(url or ""))
    if parts.scheme != "http" or not parts.hostname:
        return False
    try:
        return ipaddress.ip_address(parts.hostname).is_loopback
    except ValueError:
        return parts.hostname == "localhost"


def _url(value: Any, field: str) -> str:
    text = _text(value, field, limit=500)
    if not loopback_url(text):
        raise PeerLinkError("peer_url_refused", f"{field} must be an http loopback address on this computer; "
                            "another computer uses a channel invitation")
    return text.rstrip("/")


def _connect_peer_place(root: Any, *, peer_install_id: str, link_id: str, label: str, note: str,
                        mine: bool, may_start: bool) -> str:
    """The other installation as a place with my human's two facts (their acts at their door: the accept request,
    or the invitation they created for this link), Paused until they confirm the link's code (``confirm``). Never
    disconnects or overwrites an already-selected place; only an unlinked Paused provisional place with the exact
    same facts from an earlier attempt of this link is reused as-is."""
    from ouroboros.places import (AUTHOR_OWNER, FACT_DIRECT_MESSAGE, FACT_FROM_BOT, STATE_PAUSED,
                                  connect_place, edit_place, place_records)

    target_id = uuid.uuid5(uuid.NAMESPACE_URL, json.dumps((CONNECTOR, CONNECTOR, peer_install_id, link_id, ""))).hex
    chosen_label, wakes, expected_notes = label or "Ouroboros", (FACT_DIRECT_MESSAGE, FACT_FROM_BOT), ((note,) if note else ())
    records = place_records(root)
    if (existing := records.places.get(target_id)) is not None:
        if (link_of_place(root, target_id) is not None or existing.state != STATE_PAUSED
                or existing.label != chosen_label or records.peer(target_id) != {"mine": mine, "may_start": may_start}
                or tuple(n.text for n in existing.notes) != expected_notes):
            raise PeerLinkError("place_exists", "this link's place is connected already", 409)
        return existing.place_id
    place = connect_place(root, connector=CONNECTOR, provider=CONNECTOR, label=chosen_label,
                          account_id=peer_install_id, conversation_id=link_id, scope="conversation",
                          wakes=wakes, state=STATE_PAUSED, first={"note": note} if note else None, author=AUTHOR_OWNER)
    if (place.revision != place.connected_revision or place.label != chosen_label or place.state != STATE_PAUSED
            or tuple(w.fact for w in place.wakes) != wakes or tuple(n.text for n in place.notes) != expected_notes):
        raise PeerLinkError("place_exists", "this link's place is connected already", 409)
    edit_place(root, place.place_id, "set_peer", author=AUTHOR_OWNER, expected_revision=place.revision,
               mine=mine, may_start=may_start)
    return place.place_id


# Why nothing a linked Ouroboros sends is accepted now (``effective_permissions``), in the letter door's own order.
_REFUSED = {"unlinked": "no link names this place", "revoked": "this link was revoked",
            "code_check_pending": "the link's six-digit code is not confirmed on this side yet",
            "paused": "this place is Paused"}
# Why a letter that assigns work is refused while its messages are accepted, in the door's order after them.
_NO_WORK = {"may_not_start": "may_start is no",
            "silent": "this place is Silent here, so work it starts could not answer",
            "panic": "a Panic stopped this installation, and new work waits for my human's manual return",
            "panic_input_unreadable": "the Panic input or its receipt could not be read, so new work is held"}
# The letter door's typed answer (refusal code, detail) for each of those facts (``gateway.peer_letters_api``).
DOOR_REFUSALS = {
    "code_check_pending": ("link_paused", "code_check_pending"),  # my human has not yet compared the six digits here
    "paused": ("link_paused", "this link is paused here"),
    "not_mine": ("peer_may_not_start", "this installation does not count the sender as its human's Ouroboros"),
    "may_not_start": ("peer_may_not_start", "this link only answers here; it may not start work"),
    "silent": ("link_silent", "this link's place is Silent here: work it would start could not answer"),
    "panic": ("panic_hold", "a Panic stopped this installation; new work waits for its human's manual return"),
    "panic_input_unreadable": ("panic_hold", "the Panic input or its receipt could not be read; new work is held"),
}
# What the two choices do not grant, said with them: "mine" names an agent, and a place's own words decide the rest.
_SCOPE = ("These facts name the writer and what it may start here. By themselves they are neither my human's consent "
          "to share with it what my human keeps private, nor their order for what only my human may ask: my human's "
          "notes for this place, its circle's words and their rules say what they allow.")


def effective_permissions(peer: Any, *, state: str, link: Any, switch: str = "") -> dict[str, Any]:
    """What this side accepts from a linked Ouroboros now, apart from my human's stored choices (``peer``): the one
    reading the letter door enforces at each request (``gateway.peer_letters_api._admission``) and the place's card
    states. ``messages``: a message it writes on its own is saved in its place's conversation; ``assignments``: a
    letter that assigns work starts ordinary work; ``reason``: the first fact that refuses what is refused,
    ``unlinked`` | ``revoked`` | ``code_check_pending`` | ``paused`` | ``not_mine`` (all refuse both), then
    ``may_not_start`` | ``silent`` (its answer could not leave) | ``panic`` | ``panic_input_unreadable``
    (the new-assignment hold; ordinary Off is no hold) for assignments only, else ``""``. ``link`` is the link's
    ``revoked_at`` and ``code_check``, None when no link names the place. A choice a refusing fact overrides stays
    stored as my human set it."""
    link, peer = (link if isinstance(link, Mapping) else None), (peer if isinstance(peer, Mapping) else {})
    reason = ("unlinked" if link is None else "revoked" if link.get("revoked_at")
              else "code_check_pending" if link.get("code_check") != "confirmed"
              else "paused" if state == "paused" else "" if peer.get("mine") is True else "not_mine")
    work = (reason or ("may_not_start" if peer.get("may_start") is not True else "silent" if state != "active"
                       else switch if switch in {"panic", "panic_input_unreadable"} else ""))
    return {"messages": not reason, "assignments": not work, "reason": work}


def place_permissions(root: Any, place: Any, peer: Any, *, work_hold: str | None = None) -> dict[str, Any]:
    """Project link/place permission with the letter door's new-work veto, shared across a list read if supplied.
    An unreadable link registry leaves both permissions unknown; a work hold never stops messages."""
    try:
        found = link_of_place(root, place.place_id)
    except PeerLinkError:
        return {"messages": None, "assignments": None, "reason": "unknown"}
    link = None if found is None else {"revoked_at": found[1].get("revoked_at"), "code_check": _code_check(found[1])}
    if work_hold is None:
        from ouroboros.presence_admission import assignment_hold

        work_hold = assignment_hold(root)
    return effective_permissions(peer, state=place.state, link=link, switch=work_hold)


def peer_facts_line(peer: Any, effect: Mapping[str, Any]) -> str:
    """A linked Ouroboros's facts as the host states them to the mind, to Safety and on its place's card
    (configure_presence, a letter's context, every check of work it occasioned): my human's stored choices
    (``mine``, ``may_start``) as they set them, then what is in effect now (``place_permissions``), messages and
    assignments apart, so an unmarked or revoked link never reads as one that may still start work. A refusal is
    attributed to the fact that causes it; ``_SCOPE`` says what the two choices do not grant."""
    known = isinstance(peer, Mapping)
    stored = ("none recorded" if not known else "mine: " + ("yes" if peer.get("mine") is True else "no")
              + "; may_start: " + ("yes" if peer.get("may_start") is True else "no"))
    reason = str(effect.get("reason") or "")
    if reason == "unknown":
        now = "unknown: the link registry could not be read, and until it can its letters are answered 'not known now'"
    elif not effect.get("messages"):
        why = _REFUSED.get(reason) or ("my human has not marked it as their own Ouroboros" if known
                                       else "my human recorded no choices for it")
        now = f"nothing it sends is accepted here, because {why}; the stored choices stay as they are"
    else:
        now = ("a message it writes on its own is saved in this place's conversation and answered under the ordinary "
               "place rules, waking nothing while consciousness is off or its allowance is spent; a letter that "
               "assigns work " + ("starts ordinary work here, also while consciousness is off"
                                  if effect.get("assignments") else f"is refused, because {_NO_WORK.get(reason) or reason}"))
    return ("Host facts of this linked Ouroboros (another installation: an agent, never my human). My human's stored "
            f"choices for it, set at their door: {stored}. In effect now: {now}. {_SCOPE}")


def letter_facts_line(root: Any, letter: Any) -> str:
    """``peer_facts_line`` of the link a letter (``metadata.peer_letter``) or a linked Ouroboros's message came
    through, read now from its place; ``""`` for work that is neither, and for a place that is no linked
    Ouroboros's (its connector is another: nobody's typed choices are stated about it). A place no longer connected
    reads as no link; an unreadable place store is said as such, never guessed."""
    place_id = str(letter.get("place_id") or "") if isinstance(letter, Mapping) else ""
    if not place_id or root is None:
        return ""
    from ouroboros.places import place_records

    try:
        records = place_records(root)
    except Exception:  # noqa: BLE001 - an unreadable store is a fact to state, never a guessed choice
        return "Host facts of this linked Ouroboros could not be read now; its choices stay unknown."
    place = records.places.get(place_id)
    if place is None:  # disconnected since: no link names a place that is gone
        return peer_facts_line(None, effective_permissions(None, state="", link=None))
    if place.connector != CONNECTOR:
        return ""
    peer = records.peer(place_id)
    return peer_facts_line(peer, place_permissions(root, place, peer))


def _encode_invite(payload: Mapping[str, Any], *, prefix: str = INVITE_PREFIX) -> str:
    raw = json.dumps(dict(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return prefix + base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def parse_invite(text: Any) -> dict:
    """A live invitation's payload, each field of its kind (before any SSH, reservation or write), else a refusal."""
    from ouroboros.peer_opener_tls import named_door

    if not isinstance(text, str) or len(text) > INVITE_MAX_BYTES:
        raise PeerLinkError("invite_invalid", "this is not an Ouroboros invitation")
    stripped = text.strip()
    prefix = next((known for known in _INVITE_KEYS if stripped.startswith(known)), "")
    if not prefix:
        raise PeerLinkError("invite_invalid", "this is not an Ouroboros invitation")
    body = stripped[len(prefix):]
    try:
        payload = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)).decode("utf-8"))
    except (ValueError, UnicodeError) as exc:
        raise PeerLinkError("invite_invalid", "the invitation is damaged") from exc
    if not isinstance(payload, dict) or set(payload) != _INVITE_KEYS[prefix]:
        raise PeerLinkError("invite_invalid", "the invitation has an unknown shape")
    _valid_link_id(payload["link_id"])
    if (not all(isinstance(payload[key], str) and payload[key].strip() for key in _INVITE_TEXT)
            or not isinstance(payload["label"], str) or type(payload["may_start"]) is not bool):
        raise PeerLinkError("invite_invalid", "the invitation has an empty field or one of another type")
    if not _KEY_SHA256.fullmatch(payload["key_sha256"]):
        raise PeerLinkError("invite_invalid", "the invitation's key_sha256 is not 64 lowercase hex digits")
    if prefix == INVITE_V2_PREFIX and (not isinstance(payload.get("door_dir"), str) or not payload["door_dir"].strip()):
        raise PeerLinkError("invite_invalid", "the invitation has an invalid door_dir")
    if prefix == INVITE_V3_PREFIX and named_door(payload["door_port"], payload["door_cert_sha256"]) is None:
        raise PeerLinkError("invite_invalid", "the invitation has an invalid door_port or door_cert_sha256")
    try:  # a time without its zone is not ordered against now: TypeError
        expired = _dt.datetime.fromisoformat(payload["expires_at"]) <= _dt.datetime.now(_dt.timezone.utc)
    except (TypeError, ValueError) as exc:
        raise PeerLinkError("invite_invalid", "the invitation's expires_at is not a time with its zone") from exc
    if expired:
        raise PeerLinkError("invite_expired", "the invitation has expired; ask for a new one", 410)
    return payload


def create_invite(root: Any, *, own_url: str = "", label: str = "", own_label: str = "", note: str = "",
                  may_start: bool, remote: bool = False) -> dict:
    """My human's invitation at A: A's secret is written, the one-time token kept as a hash for 15 minutes.
    ``label`` names the coming Ouroboros here; ``may_start`` and ``note`` are my human's facts for its place.
    With ``remote=True``, v2 requires a running POSIX letters door and encodes its ``door_dir`` instead of ``url``;
    v3 (``remote_invite_version``) starts the TLS door and encodes its ``door_port`` and ``door_cert_sha256``."""
    from ouroboros import peer_channel

    remote = _bool(remote, "remote")
    may_start = _bool(may_start, "may_start")
    door_dir, door_socket, where = "", "", {}
    version = remote_invite_version() if remote else 1
    if version == 3:
        from ouroboros import peer_door, peer_opener_tls

        door = peer_door.ensure_tls_door_running(root)
        where = {"door_port": int(door.get("door_port") or 0), "door_cert_sha256": str(door.get("door_cert_sha256"))}
        if peer_opener_tls.named_door(where["door_port"], where["door_cert_sha256"]) is None:
            raise PeerLinkError("peer_door_not_running", "the TLS letters door has no port on 127.0.0.1", 503)
    elif remote:
        door_dir, door_socket = peer_channel.require_door_running(root)
        where = {"door_dir": door_dir}
    else:
        own_url = _url(own_url, "own_url")
    label, own_label = _label(label, "label"), _label(own_label, "own_label")
    note = _text(note, "note", limit=2000, required=False)
    link_id, secret, token = uuid.uuid4().hex, _new_secret(), secrets.token_urlsafe(32)
    install_id, expires_at, key = _own_install_id(root), _deadline(INVITE_TTL_SEC), uuid.uuid4().hex
    row = {"token_sha256": _sha256(token), "link_id": link_id, "expires_at": expires_at, "attempt": key,
           "own_key_sha256": _sha256(secret), "own_install_id": install_id, "label": label, "note": note,
           "may_start": may_start, "created_at": utc_now_iso(), **({"remote": True} if remote else {}),
           **({"invite_version": 3, "door_cert_sha256": where["door_cert_sha256"]} if version == 3 else {})}
    # The row first: a key never lands without a dated row that takes it away (``_retire_expired``), and a row
    # whose key did not land authorises nothing (``introduce`` needs the key).
    update_registry(root, lambda document: document["invites"].__setitem__(key, row))
    try:
        _write_secret(root, link_id, secret, key)
    except Exception:
        if _drop_attempt_files(root, link_id, key, row["own_key_sha256"]):  # else the row keeps custody
            with contextlib.suppress(PeerLinkError):
                update_registry(root, lambda document: document["invites"].pop(key, None))
        raise
    if remote:
        invite = _encode_invite({"link_id": link_id, "install_id": install_id, **where,
                                 "label": own_label or "Ouroboros", "key_sha256": row["own_key_sha256"],
                                 "token": token, "may_start": may_start, "expires_at": expires_at},
                                prefix=INVITE_V3_PREFIX if version == 3 else INVITE_V2_PREFIX)
        return {"invite": invite, "link_id": link_id, "expires_at": expires_at, "remote": True, **where,
                **({} if version == 3 else {"door_socket": door_socket})}
    invite = _encode_invite({"link_id": link_id, "install_id": install_id, "url": own_url,
                             "label": own_label or "Ouroboros", "key_sha256": row["own_key_sha256"],
                             "token": token, "may_start": may_start, "expires_at": expires_at})
    return {"invite": invite, "link_id": link_id, "expires_at": expires_at}


def preview_invite(text: Any) -> dict:
    from ouroboros import peer_channel

    payload = parse_invite(text)
    view = {"link_id": payload["link_id"], "peer_label": payload["label"], "peer_install_id": payload["install_id"],
            "peer_url": payload.get("url", peer_channel.CHANNEL_ADDRESS_LABEL),
            "remote_may_start": payload["may_start"], "expires_at": payload["expires_at"]}
    if "url" not in payload:
        view.update(remote=True, transport="channel",
                    **{key: payload[key] for key in ("door_dir", "door_port", "door_cert_sha256") if key in payload})
    return view


def _post_introduce(url: str, token: str, body: Mapping[str, Any], *, channel_path: Any = "") -> dict:
    """The one request carrying an invitation token: straight to the local address or verified channel end,
    never through an environment proxy or a redirect, which would hand the token to someone else."""
    import httpx
    from ouroboros import peer_channel

    try:
        if channel_path:
            with peer_channel.peer_http_client(channel_path=channel_path, timeout_sec=INTRODUCE_TIMEOUT_SEC) as client:
                response = client.post("/api/peer-links/introduce", json=dict(body),
                                       headers={INVITE_HEADER: token, PROTOCOL_HEADER: str(PROTOCOL)})
        else:
            with httpx.Client(trust_env=False, follow_redirects=False,
                              timeout=httpx.Timeout(INTRODUCE_TIMEOUT_SEC)) as client:
                response = client.post(url + "/api/peer-links/introduce", json=dict(body),
                                       headers={INVITE_HEADER: token, PROTOCOL_HEADER: str(PROTOCOL)})
    except (httpx.HTTPError, OSError) as exc:
        raise PeerLinkError("introduce_unreachable",
                            f"the other Ouroboros did not answer: {type(exc).__name__}", 502) from exc
    if response.status_code != 200:  # a redirect included: it is an answer, never followed
        try:
            refusal = response.json()
        except ValueError:
            refusal = None
        code = str(refusal.get("refusal_code") or refusal.get("error") or "") if isinstance(refusal, dict) else ""
        definite = {"unexpected_fields", "protocol_unsupported", "invite_transport_mismatch", "install_mismatch", "invite_unknown"}
        if channel_path and not (400 <= response.status_code < 500 and code in definite):
            raise PeerLinkError("introduce_unreachable", "the other Ouroboros did not confirm the introduction", 502)
        raise PeerLinkError("introduce_refused", f"the other Ouroboros refused: {code or response.status_code}", 502)
    try:
        return response.json()
    except ValueError as exc:
        raise PeerLinkError("introduce_unreachable", "the other Ouroboros's answer is not JSON", 502) from exc


def _settle_acceptance(root: Any, link_id: str, attempt: str, row: dict) -> None:
    def settle(document: dict) -> bool:
        held = document["accepting"].get(link_id)
        if not _live(held) or held.get("attempt") != attempt:
            return False
        del document["accepting"][link_id]
        document["links"][link_id] = row
        return True
    if not update_registry(root, settle):
        raise PeerLinkError("invite_expired", "this acceptance outlived its deadline; ask for a new invitation", 410)


def _finish_ssh_introduction(root: Any, link_id: str, attempt: str, *, accepted: bool) -> None:
    def finish(document: dict) -> None:
        current = document["links"].get(link_id)
        if current is None or current.get("ssh_intro_unconfirmed") != attempt or current.get("revoked_at"):
            raise PeerLinkError("link_not_pending", "The introduction changed while in progress.", 409)
        if accepted:
            current.pop("ssh_intro_unconfirmed")
        else:
            # A definite refusal leaves no usable link; keep its key under the same cleanup owner.
            current["revoked_at"] = utc_now_iso()

    update_registry(root, finish)


def accept_invite(root: Any, text: Any, *, own_url: str = "", session: str = "", ssh_alias: str = "",
                  label: str = "", own_label: str = "", note: str = "", may_start: bool,
                  _start_channel=None, _ssh_auto: bool = False, _connect_attempt: str = "") -> dict:
    """My human's paste at B: B's secret and its place for A, then A records B through ``introduce``. The link id is
    reserved first (``accepting``), so a second paste of the same invitation is ``invite_used`` before it writes
    anything. A managed SSH introduction retains its Paused link before sending so an unanswered request keeps its
    exact link and key; a definite refusal removes that attempt. Other refusals release their own reservation.
    A v2 invitation needs a 12-hex ``session`` and this link's live, lstat-verified ``l-<link16>.sock``, or the caller's
    ``_start_channel``, run under the reservation; a v3 one always the latter. Only connect_ssh marks it _ssh_auto."""
    from ouroboros import peer_channel, peer_opener_tls, peer_ssh_manager

    payload = parse_invite(text)
    remote, v3 = "url" not in payload, "door_port" in payload
    if v3 and _start_channel is None:
        raise PeerLinkError("invalid_request", "this invitation is accepted over SSH: give that computer's SSH name")
    may_start = _bool(may_start, "may_start")
    label, own_label = _label(label, "label"), _label(own_label, "own_label")
    note = _text(note, "note", limit=2000, required=False)
    link_id, install_id = payload["link_id"], _own_install_id(root)
    if payload["install_id"] == install_id:
        raise PeerLinkError("same_install", "this invitation comes from this same installation")
    own_end, peer_url, validated_session, validated_alias, tls = None, "", "", "", peer_opener_tls.Introduction()
    if remote:
        validated_alias = peer_ssh_manager.normalize_ssh_alias(ssh_alias)
        if _start_channel is None:
            validated_session = peer_channel.validate_session(session)
    else:
        if session or str(ssh_alias or "").strip():
            raise PeerLinkError("unexpected_fields", "session and ssh_alias apply only to cross-machine invitations")
        own_url, peer_url = _url(own_url, "own_url"), _url(payload["url"], "url")
    label = label or _label(payload["label"], "the invitation's label") or "Ouroboros"
    attempt, secret = uuid.uuid4().hex, _new_secret()
    place_id = ""  # bound before the attempt: a failure before the place is connected must not NameError
    key_sha256, pending_saved = _sha256(secret), False

    def reserve(document: dict) -> bool:
        if link_id in document["links"] or link_id in document["accepting"]:
            return False
        document["accepting"][link_id] = {"link_id": link_id, "attempt": attempt, "key_sha256": key_sha256,
                                          "expires_at": _deadline(INVITE_TTL_SEC)}
        return True
    if not update_registry(root, reserve):
        raise PeerLinkError("invite_used", "this invitation was already accepted here, or is being accepted", 409)
    try:
        if v3:
            tls = peer_opener_tls.introduction(root, link_id, payload, _start_channel())
            own_end, validated_session = tls.end, tls.session
        elif remote:
            if _start_channel is not None:
                validated_session = peer_channel.validate_session(_start_channel())
            own_end = peer_channel.verify_opener_endpoint(root, link_id)
        _write_secret(root, link_id, secret, attempt)
        place_id = _connect_peer_place(root, peer_install_id=payload["install_id"], link_id=link_id,
                                       label=label, note=note, mine=True, may_start=may_start)
        code = link_code(link_id, payload["install_id"], install_id, payload["key_sha256"], key_sha256, **tls.certs)
        row = {"place_id": place_id, "peer_label": label, "peer_url": peer_url,
               "peer_install_id": payload["install_id"], "own_install_id": install_id,
               "inbound_key_sha256": payload["key_sha256"], "key_set_at": utc_now_iso(), "protocol": PROTOCOL,
               "created_at": utc_now_iso(), "code": code, "remote_may_start": payload["may_start"],
               **({"transport": peer_channel.TRANSPORT_CHANNEL, "channel_role": peer_channel.ROLE_OPENER,
                   "channel_session": validated_session, **(tls.row or {"remote_door_dir": payload["door_dir"]}),
                   **({"ssh_alias": validated_alias} if validated_alias else {}),
                   **({"ssh_auto": True} if _ssh_auto and validated_alias and _start_channel is not None else {})}
                  if remote else {})}
        if row.get("ssh_auto"):
            row.update(ssh_intro_unconfirmed=attempt, ssh_connect_attempt=_connect_attempt)
            pending_saved = True  # a store error after replace cannot justify deleting the key
            _settle_acceptance(root, link_id, attempt, row)
        body = {"link_id": link_id, "install_id": install_id, "label": own_label or "Ouroboros",
                "key_sha256": key_sha256, "may_start": may_start, "protocol": PROTOCOL,
                **({"session": validated_session, **tls.body} if remote else {"url": own_url})}
        try:
            answer = _post_introduce(peer_url, payload["token"], body, **({"channel_path": own_end} if remote else {}))
        except PeerLinkError as exc:
            if row.get("ssh_auto") and exc.code == "introduce_refused":
                _finish_ssh_introduction(root, link_id, attempt, accepted=False)
                _drop_attempt_files(root, link_id, attempt, key_sha256)
            raise
        if (not isinstance(answer, dict) or answer.get("install_id") != payload["install_id"]
                or answer.get("key_sha256") != payload["key_sha256"] or answer.get("link_id") != link_id
                or (row.get("ssh_auto") and answer.get("may_start") is not payload["may_start"])):
            raise PeerLinkError("introduce_mismatch", "the answer does not match the invitation", 502)
        if row.get("ssh_auto"):
            _finish_ssh_introduction(root, link_id, attempt, accepted=True)
        else:
            row["remote_may_start"] = answer.get("may_start")
            _settle_acceptance(root, link_id, attempt, row)
    except Exception:
        if not pending_saved:
            _release_acceptance(root, link_id, attempt, key_sha256)
        if _ssh_auto and place_id:
            # connect-ssh's own failed attempt leaves nothing behind: the place it connected for this
            # introduction has no link, no keys and no owner choices of its own to keep, so its row goes
            # with the attempt. A manual paste keeps its provisional place as before.
            with contextlib.suppress(Exception):
                current = read_registry(root)["links"].get(link_id)
                if not current or (current.get("ssh_intro_unconfirmed") == attempt and current.get("revoked_at")):
                    from ouroboros.places import AUTHOR_OWNER, STATE_PAUSED, edit_place, place_records

                    place = place_records(root, persist_import=False).places.get(place_id)
                    if (place and place.connector == CONNECTOR and place.conversation_id == link_id
                            and place.account_id == payload["install_id"] and place.state == STATE_PAUSED
                            and place.revision == place.connected_revision + 1):
                        edit_place(root, place_id, "disconnect", author=AUTHOR_OWNER, expected_revision=place.revision)
        raise
    return link_view(root, link_id)


def _release_acceptance(root: Any, link_id: str, attempt: str, key_sha256: str) -> None:
    """A failed acceptance drops only this attempt's exact key files and reservation while no link or newer attempt
    holds the id; any provisional place stays Paused and unlinked rather than risking an unproven disconnect."""
    def release(document: dict) -> None:
        held = document["accepting"].get(link_id)
        if link_id in document["links"] or (isinstance(held, dict) and held.get("attempt") != attempt):
            return
        if _drop_attempt_files(root, link_id, attempt, key_sha256) and isinstance(held, dict):
            del document["accepting"][link_id]
    try:
        update_registry(root, release)
    except PeerLinkError:
        _drop_attempt_files(root, link_id, attempt, key_sha256)


def _invite_by_token(document: Mapping[str, Any], digest: str, *, live: bool = True) -> tuple[str, dict] | None:
    """The invitation of this token, only a live one unless ``live`` is False: an expired row kept for its files'
    sake authorises nothing, though presenting its token is a write that retires it (``introduce``)."""
    for key, invite in document["invites"].items():
        if (_live(invite) or (not live and isinstance(invite, dict))) and hmac.compare_digest(
                str(invite.get("token_sha256") or ""), digest):
            return key, invite
    return None


def _wrong_door(invite: Mapping[str, Any], version: int, door: str, expected_remote: bool | None) -> bool:
    """Whether an introduction of body ``version`` through ``door`` misses this invitation: another invitation
    version, or a door the receiver link it would create does not use (``server_auth.peer_admission``)."""
    from ouroboros.server_auth import peer_admission, peer_door_admits

    if invite.get("invite_version", 2 if invite.get("remote") else 1) != version:
        return True
    if door:
        shape = {"transport": "channel", "channel_role": "receiver"} if version > 1 else {"transport": "url"}
        return not peer_door_admits(peer_admission({**shape, "invite_version": version}), door)
    return expected_remote is not None and bool(expected_remote) != (version > 1)


def introduce(root: Any, token: Any, body: Any, *, expected_remote: bool | None = None, door: str = "") -> dict:
    """B's call at A under the one-time invitation token: A records B's key hash and creates B's place with the
    facts my human chose when inviting. A token no invitation here names writes nothing; a mismatched install
    (B naming this installation, or this one moved since inviting) is refused before the invitation is touched, and
    so is a request through a door (``door``) or of a version the invitation does not admit.
    One introduction holds the invitation at a time (``claimed_by``), and the link lands in the same write that
    marks the invitation used, so no used invitation is left without its link nor a link without its key. A v3
    receiver link records both doors' certificates; its session and return port land only after their check."""
    from ouroboros import peer_channel, peer_opener_tls

    if not isinstance(token, str) or not token:
        raise PeerLinkError("invite_unknown", "an invitation token is required", 401)
    url_keys = {"link_id", "install_id", "url", "label", "key_sha256", "may_start", "protocol"}
    channel_keys = {"link_id", "install_id", "session", "label", "key_sha256", "may_start", "protocol"}
    if not isinstance(body, dict):
        raise PeerLinkError("unexpected_fields", "introduce body must be a JSON object")
    is_channel, v3 = "session" in body, "door_cert_sha256" in body or "return_port" in body
    if is_channel and "url" in body:
        raise PeerLinkError("unexpected_fields", "introduce accepts either url or session, never both")
    allowed = channel_keys | {"door_cert_sha256", "return_port"} if v3 else channel_keys if is_channel else url_keys
    required = {"link_id", "install_id", "session" if is_channel or v3 else "url", "key_sha256",
                *(("door_cert_sha256", "return_port") if v3 else ())}
    if set(body) - allowed or required - set(body):
        raise PeerLinkError("unexpected_fields", "introduce accepts exactly: " + ", ".join(sorted(allowed)))
    if type(protocol := body.get("protocol", PROTOCOL)) is not int or protocol != PROTOCOL:  # true is no protocol
        raise PeerLinkError("protocol_unsupported", "protocol 1 is the only one this Ouroboros speaks")
    if v3 and peer_opener_tls.named_door(body["return_port"], body["door_cert_sha256"]) is None:
        raise PeerLinkError("invalid_request", "door_cert_sha256 must be 64 lowercase hex digits, return_port a port")
    link_id, peer_install = _valid_link_id(body["link_id"]), _text(body["install_id"], "install_id", limit=64)
    version = 3 if v3 else 2 if is_channel else 1
    channel_session = peer_channel.validate_session(body["session"]) if is_channel else ""
    peer_url = "" if is_channel else _url(body["url"], "url")
    label = _label(body.get("label"), "label")
    key = _text(body["key_sha256"], "key_sha256", limit=64)
    if not _KEY_SHA256.fullmatch(key):
        raise PeerLinkError("invalid_request", "key_sha256 must be 64 lowercase hex digits")
    remote_may_start = body.get("may_start") if type(body.get("may_start")) is bool else None
    digest, own, attempt = _sha256(token), _current_install_id(root), uuid.uuid4().hex
    found = _invite_by_token(read_registry(root), digest, live=False)
    if found is None:
        raise PeerLinkError("invite_unknown", "the invitation is unknown, used or expired", 401)
    if _wrong_door(found[1], version, door, expected_remote):
        raise PeerLinkError("invite_transport_mismatch", "this invitation is introduced through another door", 400)
    if is_channel and not v3:
        peer_channel.verify_channel_socket(root, peer_channel.receiver_socket_path(root, link_id, channel_session),
                                           require_exists=True)

    def claim(document: dict) -> Any:
        found = _invite_by_token(document, digest)
        if found is None:
            return "invite_unknown"
        invite = found[1]
        if (invite.get("used_at") or invite.get("claimed_by") or invite.get("link_id") != link_id
                or link_id in document["links"]):
            return "invite_unknown"
        if _wrong_door(invite, version, door, expected_remote):
            return "invite_transport_mismatch"
        if not own or invite.get("own_install_id") != own or peer_install == own:
            return "install_mismatch"
        invite["claimed_by"] = attempt
        return found[0], dict(invite)
    claimed = update_registry(root, claim)
    if claimed == "invite_transport_mismatch":
        raise PeerLinkError("invite_transport_mismatch", "invitation transport does not match introduce request", 400)
    if claimed == "install_mismatch":
        raise PeerLinkError("install_mismatch", "this invitation belongs to another installation", 403)
    if not isinstance(claimed, tuple):
        raise PeerLinkError("invite_unknown", "the invitation is unknown, used or expired", 401)
    invite_key, invite = claimed
    settled = False
    try:
        if not _read_secret(root, link_id):
            raise PeerLinkError("invite_unknown", "this invitation's key is missing here; ask for a new one", 401)
        place_id = _connect_peer_place(root, peer_install_id=peer_install, link_id=link_id,
                                       label=invite.get("label") or label, note=invite.get("note") or "",
                                       mine=True, may_start=bool(invite.get("may_start")))
        certs = {"cert_a": str(invite.get("door_cert_sha256") or ""), "cert_b": body["door_cert_sha256"]} if v3 else {}
        code = link_code(link_id, own, peer_install, invite["own_key_sha256"], key, **certs)
        row = {"place_id": place_id, "peer_label": invite.get("label") or label or "Ouroboros",
               "peer_url": peer_url, "peer_install_id": peer_install, "own_install_id": own,
               "inbound_key_sha256": key, "key_set_at": utc_now_iso(), "protocol": PROTOCOL,
               "created_at": utc_now_iso(), "code": code, "remote_may_start": remote_may_start,
               **({"transport": peer_channel.TRANSPORT_CHANNEL, "channel_role": peer_channel.ROLE_RECEIVER,
                   "channel_session": "" if v3 else channel_session} if is_channel else {}),
               **({"invite_version": 3, "own_door_cert_sha256": certs["cert_a"],
                   "peer_door_cert_sha256": certs["cert_b"]} if v3 else {})}

        def settle(document: dict) -> bool:
            current = document["invites"].get(invite_key)
            if not _live(current) or current.get("claimed_by") != attempt or current.get("used_at"):
                return False
            current.pop("claimed_by", None)
            current["used_at"] = utc_now_iso()
            document["links"][link_id] = row
            return True
        settled = bool(update_registry(root, settle))
        if not settled:
            raise PeerLinkError("invite_unknown", "the invitation expired during the introduction", 401)
    finally:
        if not settled:
            def release(document: dict) -> None:
                current = document["invites"].get(invite_key)
                if isinstance(current, dict) and current.get("claimed_by") == attempt:
                    current.pop("claimed_by", None)
            with contextlib.suppress(PeerLinkError):  # an unwritable store keeps the claim until the deadline
                update_registry(root, release)
    return {"link_id": link_id, "install_id": own, "key_sha256": invite["own_key_sha256"],
            "may_start": bool(invite.get("may_start")), "code": code, "protocol": PROTOCOL}


def revoke(root: Any, link_id: str, *, expect_pending: bool = False, expect_no_ssh_step: bool = False) -> dict:
    """Remove the key, answer and message receipts, queued messages and owed replies, and pause the place.
    A code-check sheet's pending-link and SSH-step preconditions refuse in the update that marks the revoke; its
    retry of a removal already committed here finishes link cleanup without changing the place, then refuses."""
    from ouroboros import peer_channel, peer_channel_queue
    from ouroboros.places import AUTHOR_OWNER, STATE_PAUSED, PlaceError, edit_place

    link_id = _valid_link_id(link_id)

    def mark(document: dict) -> tuple[dict | None, bool]:
        row = document["links"].get(link_id)
        removed = bool(expect_pending and row and row.get("revoked_at"))  # a stop may cut its cleanup short
        if expect_pending and row is not None and row.get("code_confirmed_at") and not removed:
            raise PeerLinkError("link_not_pending", "This link is no longer awaiting code confirmation.", 409)
        if expect_no_ssh_step and row is not None and not removed and _ssh_pending_step(row):
            raise PeerLinkError("revoke_scope_changed", "Only removal on this computer is available during this pairing step.", 409)
        if row is not None and not row.get("revoked_at"):
            row["revoked_at"] = utc_now_iso()
        return (dict(row) if row is not None else None), removed
    row, removed = update_registry(root, mark)
    if row is None:
        raise PeerLinkError("link_unknown", "no such link", 401)
    _drop_link_files(root, link_id)
    peer_channel_queue.retire_link_waits(root, link_id)
    peer_channel.remove_link_channel_sockets(root, link_id, row)
    if not removed:
        try:
            edit_place(root, row["place_id"], "set_state", author=AUTHOR_OWNER, state=STATE_PAUSED)
        except PlaceError as exc:
            if exc.code != "place_not_found":
                raise
    from ouroboros import peer_ssh_manager
    peer_ssh_manager.notify_link_changed(root, link_id)
    if removed:  # the refusal keeps the other machine untouched
        raise PeerLinkError("link_not_pending", "This link is no longer awaiting code confirmation.", 409)
    return link_view(root, link_id)


def reserve_remote_confirmation(root: Any, link_id: str, expected: Mapping[str, Any]) -> None:
    """Claim the one remote confirmation send for this link and place before dispatch."""
    def mark(document: dict) -> None:
        row = document["links"].get(link_id)
        if (not row or row.get("revoked_at") or row.get("code_confirmed_at")
                or any(row.get(field) != expected.get(field) for field in
                       ("place_id", "peer_install_id", "own_install_id", "code", "ssh_alias", "inbound_key_sha256"))):
            raise PeerLinkError("link_not_pending", "This introduction changed before confirmation.", 409)
        if row.get("ssh_confirm_sent"):
            raise PeerLinkError("remote_confirm_unconfirmed", "Read the confirmation there before acting again.", 503)
        row["ssh_confirm_sent"] = True

    update_registry(root, mark)


def clear_remote_confirmation(root: Any, link_id: str) -> None:
    """Release the submission claim after a definite refusal at the remote door."""
    def clear(document: dict) -> None:
        if row := document["links"].get(link_id):
            row.pop("ssh_confirm_sent", None)

    update_registry(root, clear)


def is_ssh_connect_attempt(attempt: str) -> bool:
    return (attempt.startswith("connect-") and len(attempt) == 40
            and all(char in "0123456789abcdef" for char in attempt[8:]))


def reserve_ssh_connect_attempt(root: Any, attempt: str, alias: str) -> None:
    """Reserve an owner-side Connect receipt before the invitation request can leave."""
    def reserve(document: dict) -> None:
        if attempt in document["accepting"] or any(
                row.get("ssh_connect_attempt") == attempt for row in document["links"].values()):
            raise PeerLinkError("connect_attempt_recorded", "Read this Connect attempt instead of sending it again.", 409)
        document["accepting"][attempt] = {"ssh_alias": alias, "expires_at": _deadline(INVITE_TTL_SEC)}
    update_registry(root, reserve)


def read_ssh_connect_attempt(root: Any, attempt: str) -> dict:
    """The owner door's exact read, not a new SSH action or a promise of acceptance."""
    document = read_registry(root)
    link_id = next((lid for lid, row in document["links"].items() if row.get("ssh_connect_attempt") == attempt), "")
    return {"link": introduction_view(root, link_id) if link_id else None}


def confirm(root: Any, link_id: str, *, ssh_expected: tuple[Mapping[str, Any], int] | None = None) -> dict:
    """My human's check that this side shows the same six digits as the other: the link's place starts (Active) and
    its letters flow from here on. Confirming again changes nothing (a later pause stays my human's)."""
    from ouroboros.places import AUTHOR_OWNER, STATE_ACTIVE, STATE_PAUSED, PlaceError, edit_place

    link_id = _valid_link_id(link_id)
    row = read_registry(root)["links"].get(link_id)
    if row is None or row.get("revoked_at"):
        raise PeerLinkError("link_unknown", "no such link, or it was revoked", 401)
    if (not row.get("code_confirmed_at") and ssh_expected is None
            and (row.get("ssh_confirm_sent") or row.get("ssh_intro_unconfirmed"))):
        raise PeerLinkError("remote_confirm_unconfirmed", "First check this introduction on the other computer.", 503)
    if not row.get("code_confirmed_at"):
        check_fields = ("place_id", "peer_install_id", "own_install_id", "code", "ssh_alias",
                        "inbound_key_sha256", "remote_may_start", "transport", "channel_role")
        if ssh_expected is not None and any(row.get(k) != ssh_expected[0].get(k) for k in check_fields):
            raise PeerLinkError("pairing_terms_unconfirmed", "The introduction changed during confirmation.", 503)
        # The place starts before the mark lands: a crash between them leaves letters refused until a new confirm.
        place = edit_place(root, row["place_id"], "set_state", author=AUTHOR_OWNER, state=STATE_ACTIVE,
                           **({"expected_revision": ssh_expected[1]} if ssh_expected is not None else {}))

        def mark(document: dict) -> bool:
            current = document["links"].get(link_id)
            if (current is None or current.get("revoked_at") or
                    any(row.get(k) != current.get(k) for k in check_fields)):
                return False
            current.setdefault("code_confirmed_at", utc_now_iso())
            current.pop("ssh_confirm_sent", None)
            current.pop("ssh_intro_unconfirmed", None)
            return True
        if not update_registry(root, mark):
            # A revoke landed while this confirm ran, and its pause may have come before the start above: the place
            # of a revoked link ends Paused whichever of the two wrote last.
            with contextlib.suppress(PlaceError):
                edit_place(root, row["place_id"], "set_state", author=AUTHOR_OWNER, state=STATE_PAUSED,
                           expected_revision=place.revision)
            raise PeerLinkError("link_unknown", "the link was revoked meanwhile", 401)
    from ouroboros import peer_ssh_manager
    peer_ssh_manager.notify_link_changed(root, link_id)
    return link_view(root, link_id)


def _code_check(row: Mapping[str, Any]) -> str:
    return "confirmed" if row.get("code_confirmed_at") else "pending"


def introduction_view(root: Any, link_id: str) -> dict | None:
    """Read only the local code-check state; do not materialize the place store."""
    row = read_registry(root)["links"].get(link_id)
    if row is None:
        return None
    if not isinstance(row, dict) or not isinstance(row.get("place_id"), str) or not row["place_id"]:
        raise PeerLinkError("peer_links_unreadable", "The local link record cannot be read now.", 503)
    return {"link_id": link_id, "place_id": row["place_id"], "code_check": _code_check(row),
            "own_install_id": row.get("own_install_id") or "",
            "ssh_pending_step": _ssh_pending_step(row),
            "ssh_auto": row.get("ssh_auto") is True, "remote_may_start": row.get("remote_may_start"),
            **{key: row.get(key) or "" for key in
            ("peer_label", "peer_install_id", "code", "revoked_at", "ssh_alias", "transport")}}


def link_view(root: Any, link_id: str, *, records=None, switch: str | None = None) -> dict:
    """A link as my human's screens show it: never a secret or a hash of one."""
    row = read_registry(root)["links"].get(link_id)
    if row is None:
        raise PeerLinkError("link_unknown", "no such link", 401)
    from ouroboros import peer_channel, peer_ssh_manager
    from ouroboros.places import place_records

    records = place_records(root, persist_import=False) if records is None else records
    place = records.places.get(row["place_id"])
    is_chan = row.get("transport") == "channel"
    return {"link_id": link_id, "place_id": row["place_id"], "peer_label": row.get("peer_label") or "",
            "peer_url": peer_channel.CHANNEL_ADDRESS_LABEL if is_chan else (row.get("peer_url") or ""),
            "peer_install_id": row.get("peer_install_id") or "",
            "own_install_id": row.get("own_install_id") or "", "code": row.get("code") or "",
            "code_check": _code_check(row), "created_at": row.get("created_at") or "",
            "ssh_pending_step": _ssh_pending_step(row),
            "revoked_at": row.get("revoked_at") or "", "remote_may_start": row.get("remote_may_start"),
            "remote_unknown_at": row.get("remote_unknown_at") or "", "peer": records.peer(row["place_id"]),
            "state": "removed" if row.get("revoked_at") else (place.state if place is not None else "disconnected"),
            **peer_ssh_manager.channel_meta_for_link(root, link_id, row, records=records, switch=switch)}


def _ssh_pending_step(row: Mapping[str, Any]) -> str:
    return "confirm" if row.get("ssh_confirm_sent") else "introduce" if row.get("ssh_intro_unconfirmed") else ""


def link_card(root: Any, place_id: str, *, records=None, switch: str | None = None) -> dict | None:
    """What a linked place's card shows of its link: id, check code, when made or revoked, what the other side
    allows; None when no link names the place or the registry cannot be read (never a key or a hash)."""
    try:
        found = link_of_place(root, place_id)
    except PeerLinkError:
        return None
    if found is None:
        return None
    link_id, row = found
    from ouroboros import peer_ssh_manager
    return {"link_id": link_id, "code": row.get("code") or "", "code_check": _code_check(row),
            "ssh_pending_step": _ssh_pending_step(row),
            "peer_install_id": row.get("peer_install_id") or "", "created_at": row.get("created_at") or "",
            "revoked_at": row.get("revoked_at") or "", "remote_may_start": row.get("remote_may_start"),
            "remote_unknown_at": row.get("remote_unknown_at") or "",
            **peer_ssh_manager.channel_meta_for_link(root, link_id, row, records=records, switch=switch)}


def mark_remote_unknown(root: Any, link_id: str) -> None:
    """The other side answered ``link_unknown`` to this side's key: it no longer knows the link (revoked there,
    or its data moved). The fact and its first time stay on the link until a new introduction replaces it."""
    def mark(document: dict) -> None:
        row = document["links"].get(link_id)
        if row is not None and not row.get("remote_unknown_at"):
            row["remote_unknown_at"] = utc_now_iso()
    update_registry(root, mark)
    from ouroboros import peer_ssh_manager
    peer_ssh_manager.notify_link_changed(root, link_id)


def has_outgoing_link(root: Any) -> bool:
    """Whether this installation holds a confirmed, unrevoked link: the letter tool is shown only then. An unreadable
    registry is not proof of none (the tool stays shown and a send refuses typed)."""
    try:
        rows = read_registry(root)["links"].values()
    except PeerLinkError:
        return True
    return any(row.get("code_confirmed_at") and not row.get("revoked_at") for row in rows)


def link_of_place(root: Any, place_id: str) -> tuple[str, dict] | None:
    for link_id, row in read_registry(root)["links"].items():
        if row.get("place_id") == place_id:
            return link_id, row
    return None


def authenticate(root: Any, presented: Any) -> dict:
    """The caller behind ``X-Ouroboros-Link: <link_id>.<secret>``: a known, unrevoked link whose inbound hash matches
    in constant time, with its shape for the door check (``admission``). A missing, revoked or mismatched key is
    ``link_unknown`` (a bad key never falls through); an unreadable registry stays ``peer_links_unreadable`` (503),
    never an absent link, so the sender asks again rather than taking it for a revocation."""
    from ouroboros.server_auth import peer_admission

    link_id, _sep, secret = str(presented or "").strip().partition(".")
    row = read_registry(root)["links"].get(_valid_link_id(link_id)) if secret else None
    expected = str((row or {}).get("inbound_key_sha256") or _EMPTY_SHA)
    matched = hmac.compare_digest(expected, _sha256(secret))
    if row is None or row.get("revoked_at") or not matched:
        raise PeerLinkError("link_unknown", "the link key is unknown or revoked", 401)
    return {"kind": "peer", "link_id": link_id, "place_id": row["place_id"], "admission": peer_admission(row),
            "peer_label": row.get("peer_label") or "Ouroboros", "peer_install_id": row.get("peer_install_id") or "",
            "own_install_id": row.get("own_install_id") or "", "code_confirmed": bool(row.get("code_confirmed_at"))}


@dataclass(frozen=True)
class OutgoingLink:
    """What the sending side needs to write to its linked Ouroboros. The secret stays in its file: only
    ``auth_headers()`` reads it, at the moment of a send, and nothing here prints it."""

    link_id: str
    place_id: str
    peer_url: str
    peer_label: str
    peer_install_id: str
    own_install_id: str
    drive_root: str
    remote_unknown_at: str = ""  # the other side answered link_unknown: nothing is sent until a new introduction
    transport: str = "url"
    channel_role: str = ""
    channel_session: str = ""

    def auth_headers(self) -> dict[str, str]:
        """The three headers of a letter: this install's current id (a moved data directory is refused there)."""
        secret = _read_secret(self.drive_root, self.link_id)
        if not secret:
            raise PeerLinkError("link_unknown", "this link has no key here", 401)
        return {LINK_HEADER: f"{self.link_id}.{secret}",
                INSTALL_HEADER: _current_install_id(self.drive_root) or self.own_install_id,
                PROTOCOL_HEADER: str(PROTOCOL)}


def outgoing_link(place_id: str, *, drive_root: Any = None) -> OutgoingLink | None:
    """The link behind one of my places, or None: no link, revoked, its code not confirmed here, the place paused or
    gone, or not marked mine. ``drive_root`` defaults to this installation's canonical data root
    (``install_identity.canonical_root``)."""
    return _link_of(place_id, drive_root, paused=False)


def stopping_link(place_id: str, *, drive_root: Any = None) -> OutgoingLink | None:
    """``outgoing_link`` that a Paused place still yields, for one act only: the Stop of a letter this side already
    started there and its read-back (``gateways.peer.PeerGateway.cancel_run``). A Pause stops what my side says, never
    my side's own Stop; nothing else reaches the other side through it."""
    return _link_of(place_id, drive_root, paused=True)


def _link_of(place_id: str, drive_root: Any, *, paused: bool) -> OutgoingLink | None:
    from ouroboros.install_identity import canonical_root
    from ouroboros.places import STATE_PAUSED, place_records

    root = pathlib.Path(drive_root) if drive_root is not None else canonical_root()
    try:
        found = link_of_place(root, str(place_id or ""))
        records = place_records(root)
    except (PeerLinkError, ValueError, OSError):
        return None
    if found is None:
        return None
    link_id, row = found
    place, peer = records.places.get(row["place_id"]), records.peer(row["place_id"])
    if (row.get("revoked_at") or not row.get("code_confirmed_at") or place is None
            or (place.state == STATE_PAUSED and not paused) or not peer or not peer["mine"]
            or not _read_secret(root, link_id)):
        return None
    return OutgoingLink(link_id=link_id, place_id=row["place_id"], peer_url=row.get("peer_url") or "",
                        peer_label=row.get("peer_label") or "Ouroboros",
                        peer_install_id=row.get("peer_install_id") or "",
                        own_install_id=row.get("own_install_id") or "", drive_root=str(root),
                        remote_unknown_at=row.get("remote_unknown_at") or "",
                        transport=str(row.get("transport") or "url"),
                        channel_role=str(row.get("channel_role") or ""),
                        channel_session=str(row.get("channel_session") or ""))
