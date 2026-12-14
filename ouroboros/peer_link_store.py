"""What a link between two Ouroboros installations keeps on disk.

``state/peer_links.json`` is one locked document that holds no secret (``read_registry``, ``update_registry``),
written owner-only like ``state/server_port.bindings.json`` (``update_owner_only_json``). A link's own folder
``state/peer_links/<link_id>/`` holds its sending key (``token.json``, written owner-only) and its addressed records:
the answers and messages it delivered here (``replies/``, ``messages/``), the replies it is owed (``owed/``) and my
messages to it still unsettled (``sent/``). ``is_secret_file`` names the peer state Files never lists, reads, serves
or writes. Introduction, permissions and authentication are ``peer_links``, which imports this module; nothing here
imports it back.
"""
from __future__ import annotations

import contextlib
import datetime as _dt
import hashlib
import json
import os
import pathlib
import re
from typing import Any, Mapping

from ouroboros.utils import (atomic_write_json, machine_json, read_json_dict, read_text_across_replace, utc_now_iso,
                             write_owner_only_bytes)

_SECTIONS = ("links", "invites", "accepting")  # accepting: this side's acceptances under way, by link id
_RECEIPT_NAME = re.compile(r"[0-9a-f]{64}\.json")


class PeerLinkError(ValueError):
    """A typed refusal: ``code`` is the wire refusal code, ``status`` its HTTP status."""

    def __init__(self, code: str, message: str = "", status: int = 400, *, raw_detail: str = "", link_id: str = "") -> None:
        super().__init__(message or code)
        self.code, self.status, self.raw_detail = code, status, str(raw_detail or "")
        self.link_id = link_id


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def registry_path(root: Any) -> pathlib.Path:
    return pathlib.Path(root) / "state" / "peer_links.json"


def token_path(root: Any, link_id: str) -> pathlib.Path:
    return pathlib.Path(root) / "state" / "peer_links" / _valid_link_id(link_id) / "token.json"


def _valid_link_id(link_id: Any) -> str:
    text = str(link_id or "")
    if not (8 <= len(text) <= 64) or not all(ch.isalnum() or ch in "-_" for ch in text):
        raise PeerLinkError("link_unknown", "link id is malformed", 401)
    return text


def _document(value: Any) -> dict:
    if value is None or value == {}:  # an absent store (update_owner_only_json reads it as {})
        return {"schema": 1, "revision": 0, **{key: {} for key in _SECTIONS}}
    if (not isinstance(value, dict) or value.get("schema") != 1
            or not all(isinstance(value.get(key, {}), dict) for key in _SECTIONS)):
        raise PeerLinkError("peer_links_unreadable", "state/peer_links.json needs repair", 503)
    return {"revision": 0, **{key: {} for key in _SECTIONS}, **value}


def read_registry(root: Any) -> dict:
    path = registry_path(root)
    if not path.exists():
        return _document(None)
    try:  # unlocked: a Windows open that meets a writer's replace is denied for a moment, both versions intact
        return _document(json.loads(read_text_across_replace(path)))
    except (OSError, ValueError) as exc:
        raise PeerLinkError("peer_links_unreadable", f"state/peer_links.json needs repair: {exc}", 503) from exc


def links_by_place(root: Any) -> dict[str, tuple[str, dict]] | None:
    """One read for a place projection; preserve the first link per place. None means unreadable, not empty."""
    try:
        rows = read_registry(root)["links"]
    except PeerLinkError:
        return None
    indexed = {}
    for link_id, row in rows.items():
        if not isinstance(row, dict):
            return None
        if isinstance(place_id := row.get("place_id"), str):
            indexed.setdefault(place_id, (link_id, row))
    return indexed


def link_of_place(root: Any, place_id: str) -> tuple[str, dict] | None:
    for link_id, row in read_registry(root)["links"].items():
        if row.get("place_id") == place_id:
            return link_id, row
    return None


def projected_link(root: Any, place_id: str, link_index: Any) -> tuple[str, dict] | None:
    if link_index is None:
        raise PeerLinkError("peer_links_unreadable", status=503)
    return link_of_place(root, place_id) if link_index is ... else link_index.get(place_id)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def _live(row: Any) -> bool:
    """A dated row (an invitation, an acceptance under way) authorises only before its deadline."""
    return isinstance(row, dict) and str(row.get("expires_at") or "") > _now()


def _retire_expired(root: Any, document: dict) -> None:
    """Invitations and acceptances under way end at their deadline and authorise nothing after it. Their attempt's
    files leave with them (``_drop_attempt_files``) unless a link took the key; a row whose files could not be
    confirmed gone stays, expired and authorising nothing, until a later write of this registry confirms it."""
    for section in ("invites", "accepting"):
        kept = {}
        for key, row in document[section].items():
            if not isinstance(row, dict):
                continue
            link_id, attempt = str(row.get("link_id") or ""), str(row.get("attempt") or "")
            key_sha256 = str(row.get("key_sha256") or row.get("own_key_sha256") or "")
            if _live(row) or (link_id and link_id not in document["links"]
                              and not _drop_attempt_files(root, link_id, attempt, key_sha256)):
                kept[key] = row
        document[section] = kept


def update_owner_only_json(path: Any, change: Any) -> None:
    """One locked read-modify-write of a JSON object that only this account may read or replace (the registry, the
    service bindings record): ``utils.update_json_locked``'s sidecar lock and its refusal (``ValueError``) of an
    existing file that holds no JSON object, the new object landing through ``utils.write_owner_only_bytes`` whatever
    mode the file had. ``change(current)`` returns the new object, or None to leave the file as it is."""
    from ouroboros.utils import json_update_lock

    path = pathlib.Path(path)
    with json_update_lock(path):
        current = read_json_dict(path)
        if current is None and path.exists():
            raise ValueError(f"{path.name} is malformed or is not a JSON object")
        if (updated := change(current or {})) is not None:
            write_owner_only_bytes(path, machine_json(updated).encode("utf-8"))


def update_registry(root: Any, mutate: Any) -> Any:
    """One locked read-modify-write; ``mutate(document)`` edits in place and returns its result. Expired rows
    leave first (``_retire_expired``). A store that cannot be read or written is ``peer_links_unreadable`` (503)."""
    outcome: list = []

    def apply(current: Any) -> dict:
        document = _document(current)
        _retire_expired(root, document)
        outcome.append(mutate(document))
        document["revision"] = int(document.get("revision") or 0) + 1
        return document

    try:
        update_owner_only_json(registry_path(root), apply)
    except PeerLinkError:
        raise
    except (OSError, ValueError) as exc:  # a malformed store, a held lock (TimeoutError) or a failed write
        raise PeerLinkError("peer_links_unreadable", f"state/peer_links.json could not be updated: {exc}",
                            503) from exc
    return outcome[0] if outcome else None


def _write_secret(root: Any, link_id: str, secret: str, attempt: str = "") -> None:
    """The attempt's key, landing through ``.token.json.tmp.<attempt>``: its dated row finds exactly that file after
    a stop between the two (``_drop_attempt_files``). Without an attempt the temporary's name is unique per call."""
    write_owner_only_bytes(token_path(root, link_id), json.dumps({"token": secret}).encode("utf-8"), landing=attempt)


def _drop_attempt_files(root: Any, link_id: str, attempt: str, key_sha256: str) -> bool:
    """Remove what one attempt wrote for ``link_id``'s key and nothing else: its landing temporary by its exact
    name, and the key file only while it holds this attempt's key (``key_sha256``); another attempt's files and a
    link's key stay. True when nothing of this attempt is left here; False while a file of it could not be
    removed (or a key it may have written cannot be read), so its row keeps custody."""
    try:
        key = token_path(root, link_id)
    except PeerLinkError:  # a malformed id names no file of ours
        return True
    try:
        if attempt:
            key.with_name(f".token.json.tmp.{attempt}").unlink(missing_ok=True)
        try:
            held = json.loads(key.read_text(encoding="utf-8"))
        except FileNotFoundError:
            held = None
        except ValueError:
            held = None  # not a whole key of anyone's: never this attempt's completed write
        if isinstance(held, dict) and key_sha256 and _sha256(str(held.get("token") or "")) == key_sha256:
            key.unlink()
    except OSError:
        return False
    with contextlib.suppress(OSError):
        key.parent.rmdir()  # only when nothing else is there
    return True


def _read_secret(root: Any, link_id: str) -> str:
    try:
        return str(json.loads(token_path(root, link_id).read_text(encoding="utf-8")).get("token") or "")
    except (OSError, ValueError, AttributeError):
        return ""


# Peer state below ``<data_root>/state``: these folders with everything in them, files of these names or ``c-*.json``
# directly in it, and the siblings their writers stage beside such a file: ``.<name>.tmp.*`` (the atomic writers
# in ``utils``), ``<name>.lock`` (``utils.json_update_lock``), ``.<name>.editing`` and ``.<name>.uploading`` (Files),
# ``<name>.unreadable-<digits>`` (a copy ``win_hosting.update_state`` set aside). Windows hosting keeps its state
# file, its list of trusted passkeys and the elevated step's stage folder here too. A file of such a name deeper in
# ``state`` is no peer state.
_PEER_FOLDERS = ("peer_links", "peer_tls", "peer", "win_hosting_stage")
_PEER_FILES = ("peer_links.json", "server_port.bindings.json", "win_hosting.json", "win_hosting_passkeys.json",
               "token.json", "door.pem")
_IDENTIFIED = 4  # the first files of _PEER_FILES, also known by (device, inode) when reached under another name
_STAGED = re.compile(r"\.?(.*?)(?:\.tmp\..+|\.lock|\.editing|\.uploading|\.unreadable-\d+)?")


def _peer_state_named(name: str) -> bool:
    """Whether a file name, in any case, names a peer state file or a staging sibling of one."""
    name = name.lower()
    return any(text in _PEER_FILES or (text.startswith("c-") and text.endswith(".json"))
               for text in (name, _STAGED.fullmatch(name).group(1)))


def may_be_secret_file(entry: Any, folder: Any = None) -> bool:
    """Whether a folder's own entry can be peer state at all, read from names alone: it is named like a peer state
    file or a staging sibling of one, its path or the listed ``folder`` (a caller passes it resolved) has a folder
    named like a peer state folder, or it is a link, which may point at any of them. A listing resolves only such a
    candidate (``is_secret_file``; one the resolver fails on, as a looping link before Python 3.13, stays
    unclassified and unlisted); every other entry is no peer state under the name its folder gives it."""
    entry = pathlib.Path(entry)
    names = {part.lower() for part in (*entry.parts, *pathlib.Path(folder or "").parts)}
    return _peer_state_named(entry.name) or not names.isdisjoint(_PEER_FOLDERS) or entry.is_symlink()


def is_secret_file(path: Any, data_root: Any) -> bool:
    """Whether ``path`` is peer state of the installation at ``data_root``, existing or not: what Files never lists,
    reads, serves or writes (``_PEER_FOLDERS`` and what they hold, ``_PEER_FILES``, ``c-*.json`` and their staging
    siblings directly in ``state``). ``path`` is judged as given and resolved; on each, ``state`` is found by name
    without case or by identity and a peer state folder by identity, so a link, another case on a case-insensitive
    disk and a hard link of the registry, the bindings record, the hosting state or its passkey list name peer state
    too. A disk that reports no file id (``st_ino`` 0) proves no identity: there names alone decide."""
    state, marks = pathlib.Path(data_root).resolve(strict=False) / "state", {}
    for name in ("", *_PEER_FOLDERS, *_PEER_FILES[:_IDENTIFIED]):  # what each existing one is, by (device, inode)
        with contextlib.suppress(OSError):
            found = os.stat(state / name)
            if found.st_dev and found.st_ino:
                marks[found.st_dev, found.st_ino] = name or "state"
    path = pathlib.Path(path)
    return any(_below_peer_state(spelling, state, marks) for spelling in {path.absolute(), path.resolve(strict=False)})


def _below_peer_state(path: pathlib.Path, state: pathlib.Path, marks: dict) -> bool:
    """``is_secret_file`` for one spelling of a path: its folders from the deepest up, until one is ``state`` (by
    name or identity), a peer state folder (by identity), or the path itself is one of the identified files (by
    identity). Below ``state`` the file names count for its own entries only."""
    parts, home = path.parts, [part.lower() for part in state.parts]
    for depth in range(len(parts), 0, -1):
        if [part.lower() for part in parts[:depth]] == home:
            mark = "state"
        else:
            try:
                found = os.stat(pathlib.Path(*parts[:depth]))
            except OSError:  # not there (yet) or not reachable: judged by the folders above it
                continue
            mark = marks.get((found.st_dev, found.st_ino)) if found.st_dev and found.st_ino else None
        if mark == "state":
            return depth < len(parts) and (parts[depth].lower() in _PEER_FOLDERS
                                           or (depth + 1 == len(parts) and _peer_state_named(parts[-1])))
        if mark in _PEER_FOLDERS or (mark and depth == len(parts)):
            return True
    return False


def _receipt_path(root: Any, link_id: str, letter_id: str) -> pathlib.Path:
    """Where this link's answer letter ``letter_id`` is recorded: named by its id's digest, so two ids differing
    only in case stay two receipts on a case-insensitive disk."""
    return token_path(root, link_id).parent / "replies" / f"{_sha256(letter_id)}.json"


def reply_receipt(root: Any, link_id: str, letter_id: str) -> dict | None:
    """The answer this link sent under ``letter_id`` (``target_task_id``, ``question_id``, ``content_sha256``,
    ``msg_id``, ``delivered``, ``at``; ``record_reply``), None when it sent none; one that cannot be read is
    ``peer_links_unreadable`` (503), never none."""
    path = _receipt_path(root, link_id, letter_id)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise PeerLinkError("peer_links_unreadable", f"the answer receipt {path.name} needs repair: {exc}",
                            503) from exc
    if not isinstance(value, dict) or value.get("letter_id") != letter_id:
        raise PeerLinkError("peer_links_unreadable", f"the answer receipt {path.name} needs repair", 503)
    return value


def record_reply(root: Any, link_id: str, letter_id: str, *, target_task_id: str, question_id: str,
                 content_sha256: str, msg_id: str, delivered: bool = False) -> None:
    """Record ``letter_id`` on this link as one answer (``gateway.peer_letters_api``): reserved (``delivered``
    false) before anything of it lands, so from here that id is this answer's alone, for a new letter as for another
    answer; then ``delivered`` once its words are proven in the asking root's mailbox as the place event ``msg_id``.
    A reservation proves no delivery. ``at`` is when this record was written. A receipt that cannot be written is
    ``peer_links_unreadable`` (503): the sender sends the same bytes again."""
    path = _receipt_path(root, link_id, letter_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, {"letter_id": letter_id, "target_task_id": target_task_id,
                                 "question_id": question_id, "content_sha256": content_sha256, "msg_id": msg_id,
                                 "delivered": bool(delivered), "at": utc_now_iso()}, fsync=True)
    except OSError as exc:
        raise PeerLinkError("peer_links_unreadable", f"the answer receipt could not be recorded now: "
                            f"{type(exc).__name__}", 503) from exc


def _message_receipt_path(root: Any, link_id: str, letter_id: str) -> pathlib.Path:
    """Where this link's standalone peer message ``letter_id`` is recorded, beside ``replies``."""
    return token_path(root, link_id).parent / "messages" / f"{_sha256(letter_id)}.json"


def message_receipt(root: Any, link_id: str, letter_id: str) -> dict | None:
    """The standalone message this link received under ``letter_id``, None when none; unreadable is 503."""
    path = _message_receipt_path(root, link_id, letter_id)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise PeerLinkError("peer_links_unreadable", f"the message receipt {path.name} needs repair: {exc}",
                            503) from exc
    if not isinstance(value, dict) or value.get("letter_id") != letter_id:
        raise PeerLinkError("peer_links_unreadable", f"the message receipt {path.name} needs repair", 503)
    return value


def record_message(root: Any, link_id: str, letter_id: str, *, task_id: str, chat_id: int,
                   content_sha256: str) -> None:
    """Record ``letter_id`` on this link as a received standalone message (one id, one outcome across letters)."""
    path = _message_receipt_path(root, link_id, letter_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, {"letter_id": letter_id, "task_id": task_id, "chat_id": int(chat_id),
                                 "content_sha256": content_sha256, "at": utc_now_iso()}, fsync=True)
    except OSError as exc:
        raise PeerLinkError("peer_links_unreadable", f"the message receipt could not be recorded now: "
                            f"{type(exc).__name__}", 503) from exc


def _owed_path(root: Any, link_id: str, work_ref: str) -> pathlib.Path:
    return token_path(root, link_id).parent / "owed" / f"{_sha256(work_ref)}.json"


def record_owed(root: Any, link_id: str, work_ref: str, *, place_id: str,
                approved: Mapping[str, str] | None = None) -> None:
    """This link is owed what ``work_ref`` answers: a turn a message of the link started, or work such a turn handed
    off. Written before that work can end and settled once its outputs are (``settle_owed``), so a restart resumes
    only these addressed records (``peer_replies.resume_owed``), as an outside connector keeps its work
    refs. ``approved``: the sha256 of words the work's selection let go there, each with the rules they were read
    under (``peer_letters.note_reply_approved``), kept beside what the record already holds; a newer reading of the
    same words replaces its older one. The read and the replacement are one step under the registry's writer lock, so
    a concurrent writer (an address without ``approved``) never drops an approval it did not read. A record that cannot
    be written is ``peer_links_unreadable``."""
    from ouroboros.utils import json_update_lock

    path = _owed_path(root, link_id, work_ref)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with json_update_lock(registry_path(root)):
            old = owed_record(root, link_id, work_ref) or {}
            kept = old.get("approved") if isinstance(old.get("approved"), dict) else {}
            atomic_write_json(path, {"work_ref": work_ref, "place_id": place_id, "at": old.get("at") or utc_now_iso(),
                                     "approved": {**kept, **dict(approved or {})}}, fsync=True)
    except OSError as exc:  # a held lock (TimeoutError) included
        raise PeerLinkError("peer_links_unreadable", f"the owed reply could not be recorded now: "
                            f"{type(exc).__name__}", 503) from exc


def owed_record(root: Any, link_id: str, work_ref: str) -> dict | None:
    """``work_ref``'s owed record on ``link_id`` as written, else None; one that cannot be read is
    ``peer_links_unreadable`` (503): unknown, never an absent approval."""
    path = _owed_path(root, link_id, work_ref)
    try:
        row = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise PeerLinkError("peer_links_unreadable", f"the owed record {path.name} cannot be read now: "
                            f"{type(exc).__name__}", 503) from exc
    if not isinstance(row, dict) or row.get("work_ref") != work_ref:
        raise PeerLinkError("peer_links_unreadable", f"the owed record {path.name} needs repair", 503)
    return row


def owed_version(root: Any, link_id: str, work_ref: str) -> tuple | None:
    """The exact written state of ``work_ref``'s owed record (its file's identity and bytes' sha256), None when there
    is none; one that cannot be read is ``peer_links_unreadable`` (503): unknown, never absent. Every write replaces
    the file (``record_owed``), so any rewrite since a reading is a change of this value."""
    path = _owed_path(root, link_id, work_ref)
    try:
        before, data = path.stat(), path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise PeerLinkError("peer_links_unreadable", f"the owed record {path.name} cannot be read now: "
                            f"{type(exc).__name__}", 503) from exc
    return before.st_ino, before.st_mtime_ns, before.st_size, hashlib.sha256(data).hexdigest()


def settle_owed(root: Any, link_id: str, work_ref: str, *, seen: tuple | None, unowed: Any = None) -> bool:
    """``work_ref``'s owed record leaves only in the exact state its remover read before deciding (``seen``, an
    ``owed_version``) and while ``unowed()`` still reads true, both under the registry's writer lock ``record_owed``
    writes under: a record a newer attempt or approval rewrote since, even one that ended meanwhile, stays. Whether
    it left."""
    from ouroboros.utils import json_update_lock

    with json_update_lock(registry_path(root)):
        if owed_version(root, link_id, work_ref) != seen or (unowed is not None and not unowed()):
            return False
        _owed_path(root, link_id, work_ref).unlink(missing_ok=True)
        return True


def owed_refs(root: Any, link_id: str = "") -> list[tuple[str, str]]:
    """``(link_id, work_ref)`` of every reply still owed on a link this registry names (only ``link_id``'s folder when
    named), oldest first (an unreadable registry raises: unknown, never none); a record that cannot be read is left
    for a later start."""
    owed = []
    links = read_registry(root)["links"]
    for link_id in ([link_id] if link_id in links else []) if link_id else links:
        folder = token_path(root, link_id).parent / "owed"
        for entry in (folder.iterdir() if folder.is_dir() else ()):
            try:
                row = json.loads(entry.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if _RECEIPT_NAME.fullmatch(entry.name) and isinstance(row, dict) and row.get("work_ref"):
                owed.append((str(row.get("at") or ""), link_id, str(row["work_ref"])))
    return [(link_id, work_ref) for _at, link_id, work_ref in sorted(owed)]


def _sending_path(root: Any, link_id: str, letter_id: str) -> pathlib.Path:
    return token_path(root, link_id).parent / "sent" / f"{_sha256(letter_id)}.json"


def sending_record(root: Any, link_id: str, letter_id: str) -> dict | None:
    """My message ``letter_id`` on ``link_id`` while it is unsettled (``record_sending``), else None; a record that
    cannot be read is ``peer_links_unreadable`` (503): unknown, never "nothing of it left"."""
    path = _sending_path(root, link_id, letter_id)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise PeerLinkError("peer_links_unreadable", f"the sending record {path.name} needs repair: {exc}",
                            503) from exc
    if not isinstance(value, dict) or value.get("letter_id") != letter_id:
        raise PeerLinkError("peer_links_unreadable", f"the sending record {path.name} needs repair", 503)
    return value


def retain_unsent_envelope(root: Any, link_id: str, letter_id: str, **envelope: Any) -> bool:
    """Retain the address for explicit retry if the queue write failed before any send."""
    from ouroboros.utils import json_update_lock

    path = _sending_path(root, link_id, letter_id)
    try:
        with json_update_lock(registry_path(root)):
            row = read_registry(root)["links"].get(link_id)
            if not isinstance(row, dict) or row.get("revoked_at"):
                return False
            if sending_record(root, link_id, letter_id) is None:
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_write_json(path, {"letter_id": letter_id, **envelope, "pre_transmission": True,
                                         "passes": 0, "first_at": utc_now_iso()}, fsync=True)
    except (OSError, PeerLinkError):
        return False
    return True


def _write_sending_deadline_locked(root: Any, lid: str, letter_id: str, at: float, step: int) -> bool:
    """Keep the latest deadline on one unsettled wire record while holding the registry lock."""
    row = sending_record(root, lid, letter_id)
    if row is None:
        return False
    atomic_write_json(_sending_path(root, lid, letter_id), {**row,
        "not_before": max(float(row.get("not_before") or 0.0), at),
        "retry_step": max(int(row.get("retry_step") or 0), step)}, fsync=True)
    return True


def set_sending_deadline(root: Any, lid: str, letter_id: str, at: float, step: int) -> bool:
    """Persist a retry deadline on one unsettled wire record."""
    from ouroboros.utils import json_update_lock

    try:
        with json_update_lock(registry_path(root)):
            link = read_registry(root)["links"].get(lid) or {}
            return bool(link and not link.get("revoked_at")
                        and _write_sending_deadline_locked(root, lid, letter_id, at, step))
    except (OSError, PeerLinkError):
        return False


def record_sending(root: Any, link_id: str, letter_id: str, *, account_id: str, text: str, reply_to: str,
                   origin: Mapping[str, str], place_id: str = "") -> int:
    """Before a call's first physical send of my message ``letter_id`` (``peer_replies.send_peer_message``):
    from here an attempt of it may arrive, so no later refusal reads as its end. Kept until its delivered or failed
    receipt lands (``settle_sending``), with the words and address a start needs to say an interrupted attempt in its
    room (``resume_owed``) and ``passes``, the calls that sent it; returns that count. A record that cannot be
    written is ``peer_links_unreadable``."""
    from ouroboros.utils import json_update_lock

    path = _sending_path(root, link_id, letter_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with json_update_lock(registry_path(root)):
            old = sending_record(root, link_id, letter_id) or {}
            if old:
                if old.get("account_id") and str(old["account_id"]) != str(account_id):
                    raise PeerLinkError("sending_identity_mismatch",
                                        "existing sending record belongs to another recipient", 409)
                if "text" in old and str(old.get("text") or "") != str(text):
                    raise PeerLinkError("sending_identity_mismatch",
                                        "existing sending record carries different text", 409)
            passes = int(old.get("passes") or 0) + 1
            kept_account = str(old["account_id"]) if old.get("account_id") else str(account_id)
            kept_text = str(old["text"]) if ("text" in old and old["text"] is not None) else str(text)
            kept_reply_to = str(old["reply_to"]) if ("reply_to" in old and old["reply_to"] is not None) else str(reply_to)
            kept_origin = (dict(old["origin"]) if isinstance(old.get("origin"), Mapping) and old.get("origin")
                           else dict(origin))
            preserved = {k: old[k] for k in ("confirmed_state", "confirmed_at", "confirmed_code",
                                             "confirmed_message", "not_before", "retry_step") if old.get(k)}
            atomic_write_json(path, {"letter_id": letter_id, "account_id": kept_account,
                                     "place_id": str(old.get("place_id") or place_id or ""),
                                     "text": kept_text, "reply_to": kept_reply_to, "origin": kept_origin,
                                     "first_at": old.get("first_at") or utc_now_iso(), "at": utc_now_iso(),
                                     "passes": passes, **preserved}, fsync=True)
    except OSError as exc:  # a held lock (TimeoutError) included
        raise PeerLinkError("peer_links_unreadable", f"the sending record could not be written now: "
                            f"{type(exc).__name__}", 503) from exc
    return passes


def confirm_sending(root: Any, link_id: str, letter_id: str, *, state: str, account_id: str = "", place_id: str = "",
                    text: str = "", reply_to: str = "", origin: Mapping[str, str] | None = None,
                    code: str = "", message: str = "") -> dict:
    """Record a confirmed delivery or definite first-send refusal on ``sent/`` when its canonical receipt could not
    be written yet, so later retries, pauses, revocations or restarts finish recording that confirmed fact instead of
    downgrading it to ``uncertain`` or re-sending. Never downgrades ``delivered`` to ``failed``."""
    from ouroboros.utils import json_update_lock

    if state not in {"delivered", "failed"}:
        raise ValueError("confirm_sending state must be delivered or failed")
    path = _sending_path(root, link_id, letter_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with json_update_lock(registry_path(root)):
            try:
                old = sending_record(root, link_id, letter_id) or {}
            except PeerLinkError:
                old = {}
            kept_state = "delivered" if old.get("confirmed_state") == "delivered" else state
            now = utc_now_iso()
            confirmed_at = (old.get("confirmed_at")
                            if kept_state == old.get("confirmed_state") and old.get("confirmed_at") else now)
            kept_origin = (dict(old["origin"]) if isinstance(old.get("origin"), Mapping) and old.get("origin")
                           else dict(origin) if isinstance(origin, Mapping) and origin else {})
            kept_reply_to = (str(old["reply_to"]) if ("reply_to" in old and old["reply_to"] is not None)
                             else str(reply_to or ""))
            kept_text = str(old["text"]) if ("text" in old and old["text"] is not None) else str(text)
            updated: dict[str, Any] = {
                "letter_id": letter_id,
                "account_id": str(old.get("account_id") or account_id or ""),
                "place_id": str(old.get("place_id") or place_id or ""),
                "text": kept_text,
                "reply_to": kept_reply_to,
                "origin": kept_origin,
                "first_at": old.get("first_at") or now,
                "at": now,
                "passes": max(int(old.get("passes") or 0), 1),
                "confirmed_state": kept_state,
                "confirmed_at": confirmed_at,
            }
            if kept_state == "failed":
                if kept_code := str(code or old.get("confirmed_code") or ""):
                    updated["confirmed_code"] = kept_code
                if kept_msg := str(message or old.get("confirmed_message") or ""):
                    updated["confirmed_message"] = kept_msg
            atomic_write_json(path, updated, fsync=True)
    except OSError as exc:
        raise PeerLinkError("peer_links_unreadable", f"the confirmed sending record could not be written now: "
                            f"{type(exc).__name__}", 503) from exc
    return updated


def rollback_sending(root: Any, link_id: str, letter_id: str, *, expected_passes: int,
                     keep_record: bool = False, pre_transmission: bool = False) -> bool:
    """Undo a pass recorded by ``record_sending`` (or retain with ``pre_transmission`` when unsent)."""
    from ouroboros.utils import json_update_lock

    path = _sending_path(root, link_id, letter_id)
    try:
        with json_update_lock(registry_path(root)):
            old = sending_record(root, link_id, letter_id)
            if old is None or old.get("confirmed_state") or int(old.get("passes") or 0) != int(expected_passes):
                return False
            if int(expected_passes) <= 1 and not keep_record:
                path.unlink(missing_ok=True)
                return True
            new_passes = max(0, int(expected_passes) - 1)
            updated = {**old, "passes": new_passes, "at": utc_now_iso(),
                       **({"pre_transmission": True} if pre_transmission and new_passes == 0 else {})}
            atomic_write_json(path, updated, fsync=True)
            return True
    except OSError as exc:
        raise PeerLinkError("peer_links_unreadable", f"the sending record could not be rolled back now: "
                            f"{type(exc).__name__}", 503) from exc


def settle_sending(root: Any, link_id: str, letter_id: str) -> None:
    _sending_path(root, link_id, letter_id).unlink(missing_ok=True)


def sending_records(root: Any) -> list[tuple[str, dict, bool]]:
    """``(link_id, record, revoked)`` of every message of mine still unsettled on a link this registry names, revoked
    ones included (an unreadable registry raises: unknown, never none); a record that cannot be read is left for a later
    start."""
    found = []
    for link_id, row in read_registry(root)["links"].items():
        folder = token_path(root, link_id).parent / "sent"
        for entry in (folder.iterdir() if folder.is_dir() else ()):
            try:
                record = json.loads(entry.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if _RECEIPT_NAME.fullmatch(entry.name) and isinstance(record, dict) and record.get("letter_id"):
                found.append((link_id, record, bool(isinstance(row, dict) and row.get("revoked_at"))))
    return found


def _drop_link_files(root: Any, link_id: str) -> None:
    """A revoked link's files here: its key, the receipts of its answers and messages and the replies it was owed. My
    messages to it still unsettled (``sent/``) stay: such a record may be the only sign that an attempt arrived, and it
    leaves only once its room's receipt says so (``peer_replies._reconcile_sending``)."""
    from ouroboros.peer_channel_queue import is_parked_queue_name

    key = token_path(root, link_id)
    for folder in ("replies", "messages", "owed", "queued"):
        directory = key.parent / folder
        with contextlib.suppress(FileNotFoundError, NotADirectoryError):
            for entry in list(directory.iterdir()):
                if _RECEIPT_NAME.fullmatch(entry.name) or (folder == "queued" and is_parked_queue_name(entry.name)):
                    entry.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            directory.rmdir()
    key.unlink(missing_ok=True)
    with contextlib.suppress(OSError):
        key.parent.rmdir()  # only when nothing else is there
