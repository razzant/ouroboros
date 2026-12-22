"""Owner library projection over the running constitution and canonical memory.

The gateway supplies the installation data root and admits access. The only
addresses here are a fixed document name, a global knowledge topic, or a
Chronicle record ID. The list searches navigation metadata; find within a
selected document is a reader operation. No reader seeds or updates a store.
"""
from __future__ import annotations

from datetime import datetime
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import unicodedata

from ouroboros import chronicle_store, config, knowledge
from ouroboros.chronicle_store import ChronicleStore, STORY_KINDS
from ouroboros.contracts.plugin_api import MemoryReadError
from ouroboros.memory_inventory import record_byline
from ouroboros.memory_reader import _file_path
from ouroboros.redaction import redact_call_projection


_CORE = {
    "constitution": ("Constitution", "The running body's BIBLE.md"),
    "identity": ("Identity", "Ouroboros's self-understanding"),
    "world": ("World", "Ouroboros's world profile"),
    "scratchpad": ("Scratchpad", "Ouroboros's working memory"),
}
_CHRONICLE_KINDS = (*STORY_KINDS, "telling")
_CHRONICLE_EMPTY = "No Chronicle records have been saved yet."
_CHRONICLE_UNAVAILABLE = "The Chronicle index is missing or out of date. Try again after a normal Chronicle read or publication."
_NOTES_UNAVAILABLE = "The global knowledge shelf could not be read completely."
_PAGE = 32  # examined records per collection; sparse search pages may contain a continuation but no matches
_NOTE_MARK = re.compile(r"[a-f0-9]{64}")


def _item(item_id: str, title: str, subtitle: str, group: str, **facts: str) -> dict:
    return {"id": item_id, "title": title, "subtitle": subtitle, "group": group, **facts}


def _clean_label(text: str, limit: int = 180) -> str:
    words = " ".join(text.split())
    return words if len(words) <= limit else words[:limit - 1].rstrip() + "…"


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def _note_mark(topic: str) -> str:
    # Resume over shelf names without carrying a private filename in the cursor.
    return sha256(topic.encode("utf-8", errors="surrogatepass")).hexdigest()


def _cursor_read(cursor: str, query: str) -> tuple[int | None, str | None]:
    if cursor == "":
        return 0, ""
    if not isinstance(cursor, str) or len(cursor) > 240:
        raise ValueError("Invalid memory cursor.")
    try:
        version, bound, chronicle, notes = json.loads(cursor)
    except (TypeError, ValueError):
        raise ValueError("Invalid memory cursor.") from None
    if (version != "m1" or bound != _note_mark(query)
            or (chronicle is not None and (type(chronicle) is not int or not 0 <= chronicle < (1 << 63)))
            or (notes is not None and not (isinstance(notes, str) and _NOTE_MARK.fullmatch(notes)))
            or (chronicle is None and notes is None)):
        raise ValueError("Invalid memory cursor for this search.")
    return chronicle, notes


def _confined_file(path: Path, parent: Path) -> Path:
    """Fixed local files must not redirect to unrelated files, even within the installation."""
    resolved = path.resolve()
    if resolved.parent != parent or resolved != path or not stat.S_ISREG(resolved.stat().st_mode):
        raise OSError("Memory source is not an ordinary file at its canonical address.")
    return resolved


class _PassiveChronicle(ChronicleStore):
    """Use the store's no-write index open without capturing all records and seals."""

    def _index(self, *, read_only: bool = True):
        # On the name-only tier even a current index needs the store's
        # publication lock. Only the store may maintain its derived index.
        passive = chronicle_store.kernel_file_locks_enforced(self.lock_path)
        return super()._index(read_only=passive)

    def document(self, ident: str) -> dict:
        # Interpret the addressed record and its corrections on one read cut.
        with self._reading(record_id=ident, consistent=True) as look:
            record = look.get(ident)
            if record is None or record.get("kind") not in _CHRONICLE_KINDS:
                raise FileNotFoundError("No such Chronicle document.")
            return self._interpret(look, record, sources=False)


def _chronicle(root: Path) -> _PassiveChronicle | None:
    store = _PassiveChronicle(root)
    if store.directory.resolve() != store.directory:
        raise OSError("Chronicle is not at its canonical address.")
    try:
        _confined_file(store.log_path, store.directory)
    except FileNotFoundError:
        # An orphaned index without its source is a gap, not an empty Chronicle.
        if store.index_path.exists():
            raise OSError("The Chronicle journal is absent but its derived index remains.") from None
        return None
    try:
        _confined_file(store.index_path, store.directory)
    except FileNotFoundError:
        raise RuntimeError(_CHRONICLE_UNAVAILABLE) from None
    return store


def _chronicle_title(record: dict) -> str:
    metadata = record.get("metadata") or {}
    for value in (metadata.get("title"), metadata.get("label")):
        if isinstance(value, str) and value.strip():
            return value
    text = str(record.get("text") or "").lstrip()
    return text.split("\n", 1)[0].lstrip("# ").strip() or str(record["kind"]).capitalize()


def _chronicle_item(record: dict) -> dict:
    kind = str(record["kind"]).capitalize()
    row = _item("record:" + record["id"], _chronicle_title(record),
                f"{kind} · {record_byline(record)}", "Chronicle")
    ts = record.get("ts")
    if isinstance(ts, str):
        try:
            datetime.fromisoformat(ts)
        except ValueError:
            pass
        else:
            row["ts"] = ts
    return row


def _chronicle_page(root: Path, after: int) -> tuple[list[dict], int | None, str]:
    try:
        store = _chronicle(root)
        rows = store.records(kinds=_CHRONICLE_KINDS, after_seq=after, limit=_PAGE + 1) if store else []
    except (OSError, sqlite3.Error, ValueError, RuntimeError):
        return ([_item("chronicle", "Chronicle", "Records unavailable", "Chronicle")] if not after else [],
                None, _CHRONICLE_UNAVAILABLE)
    page = [_chronicle_item(row) for row in rows[:_PAGE]]
    if not page and not after:
        page.append(_item("chronicle", "Chronicle", "No saved records yet", "Chronicle"))
    return page, (rows[_PAGE - 1]["sequence"] if len(rows) > _PAGE else None), ""


def _shelf(root: Path) -> knowledge.KnowledgeAddress:
    # This is the shelf, not a read of the overview (whose own source may be unavailable).
    address = knowledge.KnowledgeAddress(root, root / "memory" / "knowledge", "overview")
    if address.shelf.resolve() != address.shelf:
        raise OSError("Knowledge shelf is not at its canonical address.")
    return address


def _topic(value: str) -> str:
    if (not value or any(ord(char) < 32 for char in value)
            or (os.name == "nt" and ":" in value)  # drive paths and alternate streams are not topics
            or knowledge.sanitize_topic(value) != value):
        raise ValueError("Invalid global knowledge topic.")
    return value


def _note_title(title: str, topic: str) -> str:
    if title.strip() and title != topic:
        return title
    label = topic.rsplit("/", 1)[-1].replace("-", " ").replace("_", " ")
    return label[:1].upper() + label[1:]


def _note_item(row: dict, topic: str) -> dict:
    people = topic.startswith("people/") or knowledge.outline_keeps_summary(row.get("type"))
    status = ("Source unavailable" if row.get("read_error") else
              "Metadata unavailable" if row.get("parse_error") or row.get("archive_error") else
              "Archived" if row.get("state") == "archived" else "")
    return _item("note:" + topic, _note_title(row.get("title") or topic, topic), topic,
                 "People" if people else "Knowledge",
                 detail=status or (row.get("summary") if isinstance(row.get("summary"), str) else "") or "")


def _note_page(root: Path, mark: str) -> tuple[list[dict], str | None, str]:
    try:
        shelf = _shelf(root)
        addrs = iter(knowledge._shelf_addresses(shelf, strict=True) or ())
        if mark and not any(_note_mark(topic) == mark for _, topic, _ in addrs):
            raise ValueError("The knowledge shelf changed. Restart the search from the first page.")
        # The canonical address owner sorts and excludes generated indexes. Open descriptors for only this page.
        page = list(islice(addrs, _PAGE + 1))
    except (OSError, RuntimeError):
        return [], None, _NOTES_UNAVAILABLE
    items, gap = [], False
    for address, topic, resolved in page[:_PAGE]:
        try:
            _topic(topic)
        except ValueError:
            gap = True
            continue
        try:
            _confined_file(address.path, resolved.parent)
            row = knowledge._navigation_row(address)
        except (OSError, UnicodeError, RuntimeError):
            row = {"read_error": True}
            gap = True
        items.append(_note_item(row, topic))
    return items, (_note_mark(page[_PAGE - 1][1]) if len(page) > _PAGE else None), _NOTES_UNAVAILABLE if gap else ""


def list_items(drive: Path, *, query: str = "", cursor: str = "") -> dict:
    """One read-only page of available titles, matched against their navigation metadata."""
    if not isinstance(query, str) or len(query) > 512 or "\x00" in query:
        raise ValueError("Invalid memory search.")
    query = _fold(query.strip())
    chronicle, notes = _cursor_read(cursor, query)
    root = Path(drive).resolve()
    items = [_item(key, title, about, "Core") for key, (title, about) in _CORE.items()] if not cursor else []
    notices = []
    if chronicle is not None:
        shown, chronicle, notice = _chronicle_page(root, chronicle)
        items.extend(shown)
        if notice:
            notices.append(notice)
    if notes is not None:
        shown, notes, notice = _note_page(root, notes)
        items.extend(shown)
        if notice:
            notices.append(notice)
    result = []
    for source, row in zip(items, redact_call_projection(items).value):
        if row["id"] != source["id"] or not row["id"]:
            # Never return a sensitive address or a redacted ID that could open the wrong document.
            if _NOTES_UNAVAILABLE not in notices:
                notices.append(_NOTES_UNAVAILABLE)
            continue
        for key in ("title", "subtitle", "detail"):
            if key in row:
                row[key] = _clean_label(row[key])
        if not query or any(query in _fold(row.get(key, "")) for key in ("title", "subtitle", "detail", "group", "ts")):
            result.append(row)
    next_cursor = (json.dumps(["m1", _note_mark(query), chronicle, notes], separators=(",", ":"))
                   if chronicle is not None or notes is not None else "")
    return {"items": result, "next_cursor": next_cursor, **({"notice": " ".join(notices)} if notices else {})}


def _document(title: str, text: str, notice: str = "") -> dict:
    masked = redact_call_projection({"title": title, "text": text})
    if masked.records:
        notice = (notice + " Sensitive values were masked.").strip()
    masked.value["title"] = _clean_label(masked.value["title"])
    return {**masked.value, **({"notice": notice} if notice else {})}


def _core_document(root: Path, item_id: str) -> dict:
    title, _about = _CORE[item_id]
    try:
        if item_id == "constitution":
            parent = Path(config.REPO_DIR).resolve()
            path = parent / "BIBLE.md"
        else:
            parent = root / "memory"
            path, *_ = _file_path(root, item_id)
        text = _confined_file(path, parent).read_bytes().decode("utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(f"{title} is unavailable.") from None
    except (OSError, UnicodeError, MemoryReadError, RuntimeError):
        raise RuntimeError(f"{title} cannot be read.") from None
    return _document(title, text)


def _knowledge_document(root: Path, topic: str) -> dict:
    topic = _topic(topic)
    try:
        _shelf(root)
        address = knowledge.resolve_knowledge_address(root, topic, "global")
        _confined_file(address.path, address.path.parent)
        note = knowledge.read_knowledge_note(address)
    except FileNotFoundError:
        raise
    except (OSError, ValueError, RuntimeError):
        raise RuntimeError("The global knowledge document cannot be read.") from None
    notices = []
    if note.state == "archived":
        notices.append("This knowledge note is archived.")
    if note.parse_error or note.archive_error:
        notices.append("Some note metadata is unavailable; the retained text is shown.")
    return _document(_note_title(note.title, topic), note.text, " ".join(notices))


def _chronicle_document(root: Path, ident: str) -> dict:
    try:
        store = _chronicle(root)
        if not ident:
            has_records = store and store.records(kinds=_CHRONICLE_KINDS, limit=1)
            text = "Choose a record from the Chronicle list." if has_records else _CHRONICLE_EMPTY
            return _document("Chronicle", text)
        if store is None:
            raise FileNotFoundError
        row = store.document(ident)
    except FileNotFoundError:
        raise
    except (OSError, sqlite3.Error, ValueError, RuntimeError):
        if not ident:
            return _document("Chronicle", _CHRONICLE_UNAVAILABLE)
        raise RuntimeError(_CHRONICLE_UNAVAILABLE) from None
    status = row.get("status")
    notice = f"Record status: {status}." if status in {"draft", "candidate", "rejected"} else ""
    if row.get("kind") == "gap":
        notice = "The Chronicle retained a source gap here."
    return _document(_chronicle_title(row), row["current_text"], notice)


def read_item(drive: Path, item_id: str) -> dict:
    """Read one complete addressed document, without a preview-byte ceiling."""
    if not isinstance(item_id, str) or not item_id or len(item_id) > 4096:
        raise ValueError("Invalid memory document ID.")
    root = Path(drive).resolve()
    if item_id in _CORE:
        return _core_document(root, item_id)
    if item_id == "chronicle":
        return _chronicle_document(root, "")
    kind, _, ident = item_id.partition(":")
    if kind == "note":
        return _knowledge_document(root, ident)
    if kind == "record" and ident and not any(ord(char) < 32 for char in ident):
        return _chronicle_document(root, ident)
    raise ValueError("Invalid memory document ID.")
