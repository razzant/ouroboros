"""The bridge speaks the install's interface language.

Every line this skill composes itself (menu titles, buttons, card hints, notifications,
health words) is authored in English here and translated by the install's translation
memory (``ouroboros/i18n_memory.py``) under the one install-wide language,
``OUROBOROS_UI_LANGUAGE`` — the same choice the web UI and the desktop window follow.
The skill ships no dictionary: a table registers its English rows with the translation
generator (``ouroboros/ui_translation.py``) under ``code:tg.<table>.<key>``, and the
light model fills the memory when a language is chosen.

Two seams:

* ``Index`` / ``Texts`` — a table of English rows read by key in a language:
  ``TEXTS[lang]["btn_back"]``. English is read through the memory too: it holds the owner's
  own wordings alone (``code_words``), and nothing is asked of the generator for it. A queued
  event says those it was accepted with (``own_english``, ``saying``).
* ``language()`` — the install's tag (``""`` reads as English) and ``label(tag)``.

A host row reaches Telegram as one line from ``ouroboros.host_notice.notice_line``: a
notice's phrase and its step, and the technical pause (a host-authored reason with no
quoted user content), each part translated before they are joined. A work's reason on a
panel (``telegram_health``) is said from its parts (``say``; ``draft`` for a cut line that keeps only what the
memory has): the words are translated,
the names, times and counts are put back here. What a panel lacks and shows it asks for once
drawn (``panel_draw``; ``held`` keeps back what the page may leave out, ``unseen`` names the parts of an English
sentence its cut hides), and only that. Other
relays can include ids and the author's own words.

The bridge's former private ``TELEGRAM_LANGUAGE`` setting is migrated once
(``migration_target``): an install that chose Russian in the bridge before the install-wide
language existed chooses ``ru`` for the whole installation.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
import pathlib
import re
import string
from typing import Any, AsyncIterator, Callable, Dict, Iterator, Mapping, Optional, Tuple

from ouroboros import i18n_memory as memory
from ouroboros.ui_language import is_english, normalize_language_tag, words_tag

log = logging.getLogger(__name__)

CATALOG_PREFIX = "tg"
_DRIVE_ROOT: Optional[pathlib.Path] = None
_ROWS: Dict[str, str] = {}  # the English of every row this bridge says, by its catalogue code (``says``)
# Keys already reported as missing in this process, per language: a row the memory lacks is
# reported once, not on every render (the pending file dedupes too; this spares the disk).
_REPORTED: Dict[str, set] = {}
# The misses of the panel being drawn, by key (``panel_draw``); ``None`` outside a draw.
_DRAWN: contextvars.ContextVar = contextvars.ContextVar("telegram_panel_misses", default=None)
# The misses of words the page may still leave out (``held``); ``None`` when none are kept back.
_HELD: contextvars.ContextVar = contextvars.ContextVar("telegram_held_misses", default=None)
# The owner's English a queued event was accepted with (``saying``); ``None`` outside its runs: the memory as it is now.
_ACCEPTED: contextvars.ContextVar = contextvars.ContextVar("telegram_accepted_english", default=None)
_SLOT = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
_FORMATTER = string.Formatter()
_STANDING = ("generated", "imported", "owner")  # who wrote an entry, least trusted first (the memory's precedence)


def _fields(template: str) -> Optional[frozenset]:
    """The fields ``str.format`` fills in ``template``, each with its conversion and spec; ``None`` when it cannot
    read them. An escaped ``{{name}}`` is text, not a field."""
    try:
        return frozenset((name, conversion, spec) for _text, name, spec, conversion in _FORMATTER.parse(template)
                         if name is not None)
    except ValueError:
        return None


def configure(drive_root: Optional[pathlib.Path]) -> None:
    """The runtime data root the memory lives under (``register`` sets it from the api;
    tests point it at their own root). ``None`` falls back to the configured data dir."""
    global _DRIVE_ROOT
    _DRIVE_ROOT = pathlib.Path(drive_root) if drive_root is not None else None


def drive_root() -> pathlib.Path:
    if _DRIVE_ROOT is not None:
        return _DRIVE_ROOT
    from ouroboros.config import DATA_DIR

    return pathlib.Path(DATA_DIR)


def language() -> str:
    """The install's interface language; ``""`` when none is chosen (English renders)."""
    return memory.current_language()


def english(tag: Optional[str]) -> bool:
    return not tag or is_english(tag)


def label(tag: Optional[str]) -> str:
    """A language's display name: its memory profile label, else the tag, else English."""
    normalized = normalize_language_tag(tag)
    if not normalized or is_english(normalized):
        return "English"
    doc = memory.cached_memory(drive_root(), normalized)
    return str(((doc or {}).get("profile") or {}).get("label") or normalized)


def known_languages() -> list:
    """Languages with a memory on disk, for the ``/language`` keyboard."""
    return memory.list_languages(drive_root())


def _doc(tag: Optional[str]) -> Dict[str, Any]:
    """The memory ``tag`` reads (``words_tag``): one for English chosen in any region or not at all, inside ``saying``
    the one kept with the event. ``None`` reads none: the English as written, whatever the owner pinned over it."""
    own = words_tag(tag)
    if own == "en" and (kept := _ACCEPTED.get()) is not None:
        return kept
    return (memory.cached_memory(drive_root(), own) if own else None) or {}


def _row_entry(doc: Mapping[str, Any], code: str, source: str, tag: Optional[str]) -> Optional[Dict[str, Any]]:
    """The entry of the catalogue row ``code``, found as the window finds it (``codeEntry`` in ``i18n.js``): by the
    code, else, under English alone, by its exact words ``source``."""
    entries = doc.get("entries") or {}
    return entries.get(memory.CODE_PREFIX + code) or (entries.get(memory.key_text(source)) if english(tag) else None)


def code_words(code: str, source: str, tag: Optional[str], n: Any = None) -> Optional[str]:
    """The memory's words for the catalogue row ``code`` (``_row_entry``); ``None`` when it has none."""
    doc = _doc(tag)
    return memory.entry_text(_row_entry(doc, code, source, tag), doc, n)


def says(table: str, rows: Mapping[str, str]) -> None:
    """Rows this bridge says by their catalogue codes ``<table>.<key>``: what ``own_english`` looks for."""
    _ROWS.update({f"{table}.{key}": text for key, text in rows.items()})


def own_english() -> Dict[str, Any]:
    """The owner's wordings of this bridge's own rows as they are now, each once, under its row's code: a small memory
    for ``saying``, ``{}`` when no row has one. An import for the whole window adds no more than these to an event."""
    doc = _doc("")
    found = ((code, source, _row_entry(doc, code, source, "")) for code, source in _ROWS.items())
    entries = {memory.CODE_PREFIX + code: {form: entry[form] for form in ("text", "forms") if form in entry}
               for code, source, entry in found if entry and entry.get("text") != source}
    return {"entries": entries, "plural_select": doc.get("plural_select")} if entries else {}


@contextlib.contextmanager
def saying(words: Mapping[str, Any]) -> Iterator[None]:
    """English inside says ``words`` (``own_english``, as an event keeps it) and nothing pinned since, so each attempt
    at a message asks for the same one, after a restart too. Another language reads its memory as it is."""
    token = _ACCEPTED.set(words)
    try:
        yield
    finally:
        _ACCEPTED.reset(token)


class Texts(Mapping[str, str]):
    """One table's rows in one language: ``texts["key"]`` is the memory's translation of
    ``code:tg.<table>.<key>`` or the English row. Templates keep their ``{placeholders}``
    (the generator validates that), so ``texts["x"].format(...)`` works in every language."""

    def __init__(self, table: str, rows: Dict[str, str], tag: Optional[str]) -> None:
        self._table = table
        self._rows = rows
        self._tag = normalize_language_tag(tag)

    def _found(self, key: str, n: Any = None) -> Optional[str]:
        return code_words(f"{CATALOG_PREFIX}.{self._table}.{key}", self._rows[key], self._tag, n)

    def __getitem__(self, key: str) -> str:
        source, found = self._rows[key], self._found(key)
        if found:
            return found
        if found is not None:  # emptied by a person or an import: a panel says nothing there; a button needs its words
            return source if _DRAWN.get() is None or key.startswith("btn_") else found
        # English for now; the miss goes to the generator exactly as a browser miss would, so a
        # table registered after the language was chosen (a skill enabled later, a new line) is
        # translated without another language event.
        table = f"{CATALOG_PREFIX}.{self._table}"
        _report_miss(f"{memory.CODE_PREFIX}{table}.{key}", self._tag,
                     {"source": source, "table": table, "role": "telegram"})
        return source

    def format(self, key: str, **params: Any) -> str:
        """Render the selected plural form when ``n`` is given. A translated template whose fields,
        as ``str.format`` reads them, differ from the English row's renders that row instead.
        Each value is put in as it is."""
        source, n = self._rows[key], params.get("n")
        template = None if n is None else self._found(key, n)
        if not isinstance(template, str) or not template:
            template = self[key]
        fields = _fields(template)
        if fields is not None and fields == _fields(source):
            try:
                return template.format(**params)
            except Exception:  # noqa: BLE001 — any formatting failure of a translated template falls back to English
                pass
        log.warning("telegram i18n: template %s.%s does not take its parameters; English used", self._table, key)
        return source.format(**params)

    def get(self, key: str, default: Any = None) -> Any:  # type: ignore[override]
        return self[key] if key in self._rows else default

    def __iter__(self) -> Iterator[str]:
        return iter(self._rows)

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def tag(self) -> Optional[str]:
        return self._tag


class Index:
    """``INDEX[lang]`` → ``Texts`` for that language, ``INDEX[None]`` → the English as written.
    Registers the English table with the translation generator once, so a chosen language gets
    these rows in its first batch. ``asked`` rows read the same way and stay out of that table:
    adding one starts no batch by itself, the panel that first says it asks for it."""

    def __init__(self, table: str, rows: Dict[str, str], note: str, asked: Optional[Dict[str, str]] = None) -> None:
        self.table = table
        self.rows = {**rows, **(asked or {})}
        self.note = note
        says(f"{CATALOG_PREFIX}.{table}", self.rows)
        rows = dict(rows)
        try:
            from ouroboros.ui_translation import register_catalog

            register_catalog(f"{CATALOG_PREFIX}.{table}", lambda: rows, note)
        except Exception:  # the generator is optional at import time; the English stays
            log.debug("telegram i18n: catalog registration skipped for %s", table, exc_info=True)

    def __getitem__(self, lang: Optional[str]) -> Texts:
        return Texts(self.table, self.rows, lang)

    @property
    def en(self) -> Dict[str, str]:
        return self.rows


def say(part: Any, tag: str) -> Optional[str]:
    """A host sentence in ``tag`` from its parts (``work_status._reason_parts``), each value put back in one pass and
    never read as a template itself. ``None`` when the memory lacks any of its words: the caller shows the whole
    English sentence, never a mix. Every word it lacks is reported."""
    text, holes = draft(part, tag)
    return None if holes else text


def draft(part: Any, tag: str) -> Tuple[str, list]:
    """``say``'s sentence as far as the memory has it: a part it lacks is said by its English, its values still said
    here, and ``holes`` holds where each such part's own wording starts in the result, in the order the translation
    put it (``None`` for one whose own text is whitespace and filled slots alone). No holes: the whole sentence is in
    ``tag``. A mix is for a cut line that keeps none of the English (``telegram_health``). Every word it lacks is
    reported."""
    if not isinstance(part, Mapping):
        return str(part), []
    values = part.get("params") or {}
    filled = {name: draft(value, tag) for name, value in values.items()}
    words = _words(part, tag, values)
    template = str(part["text"]) if words is None else words
    out, holes, at, end, own = [], [], 0, 0, None
    for slot in [*_SLOT.finditer(template), None]:
        literal = template[end:slot.start() if slot else len(template)]
        if own is None and literal.strip():
            own = at + len(literal) - len(literal.lstrip())
        out.append(literal)
        at += len(literal)
        if slot is None:
            break
        said, inner = filled.get(slot.group(1), (slot.group(0), None))
        if inner is None and own is None:
            own = at  # a slot without its value is said as written
        holes += [None if hole is None else at + hole for hole in inner or ()]
        out.append(said)
        at += len(said)
        end = slot.end()
    return "".join(out), holes + [own] * (words is None)


def _ask_key(part: Mapping[str, Any]) -> str:
    """The key ``_words`` asks a part's words by: its own code, else its text."""
    return memory.CODE_PREFIX + part["code"] if part.get("code") and not part.get("shared") else str(part["text"])


def unseen(part: Any, shown: str) -> set:
    """The keys ``say`` asks ``part``'s words by whose own words all fall past ``shown``, the start of its English
    sentence a cut line keeps. Whitespace alone is not visible wording. A part without words of its own stands
    where it starts; a key also said within ``shown`` is not hidden, and none is hidden when ``shown`` does not begin
    that English sentence."""
    english, met, seen = [], set(), set()

    def walk(piece: Any, at: int) -> int:
        if not isinstance(piece, Mapping):
            english.append(str(piece))
            return at + len(english[-1])
        text, values, begin, own, end = str(piece["text"]), piece.get("params") or {}, at, None, 0
        for slot in [*_SLOT.finditer(text), None]:
            stop = slot.start() if slot else len(text)
            literal = text[end:stop]
            if own is None:
                trimmed = literal.lstrip()
                if trimmed:
                    own = at + len(literal) - len(trimmed)
                elif slot and slot.group(1) not in values:
                    own = at + len(literal)  # a slot without its value is said as written
            english.append(literal)
            at += stop - end
            if slot is None:
                break
            at = walk(values[slot.group(1)], at) if slot.group(1) in values else walk(slot.group(0), at)
            end = slot.end()
        key = _ask_key(piece)
        met.add(key)
        if (begin if own is None else own) < len(shown):
            seen.add(key)
        return at

    if not isinstance(part, Mapping) or not part:
        return set()
    walk(part, 0)
    return met - seen if "".join(english).startswith(shown) else set()


def _entry(part: Mapping[str, Any], doc: Mapping[str, Any]) -> Tuple[Optional[Dict[str, Any]], str, bool]:
    """The entry a part's words are read from, as the window reads them: its code's (a generated one only while it
    translates this English; an owner's or an import's always, an empty one too), else its text's (a generated one
    only while it translates this English, by its source or an older entry's hash: a window's template keyed by this
    text may have bought another). With its code key and whether a generated code entry was passed over as stale."""
    source, entries = str(part["text"]), doc.get("entries") or {}
    code = memory.CODE_PREFIX + part["code"] if part.get("code") else ""
    entry = entries.get(code)
    stale = bool(entry) and entry["provenance"] == "generated" and memory.key_text(
        entry.get("source", "" if part.get("shared") else source)) != memory.key_text(source)
    if entry and not stale:
        return entry, code, stale
    entry = entries.get(memory.key_text(source))
    if not entry or entry["provenance"] != "generated":
        return entry, code, stale
    if isinstance(entry.get("source"), str):
        other = memory.key_text(entry["source"]) != memory.key_text(source)
    else:  # an entry written before text keys kept their source: its hash names the English it translated
        known = entry.get("source_hash")
        other = bool(known) and known not in (memory.source_hash(source), memory.source_hash(memory.key_text(source)))
    return (None if other else entry), code, stale


def _rank(entry: Optional[Mapping[str, Any]]) -> int:
    return _STANDING.index(entry["provenance"]) + 1 if entry and entry.get("provenance") in _STANDING else 0


def _words(part: Mapping[str, Any], tag: str, values: Mapping[str, Any]) -> Optional[str]:
    """One part's words (``_entry``). A code that other sentences share is never asked for: this sentence is, by its
    text."""
    source, doc = str(part["text"]), _doc(tag)
    entry, code, stale = _entry(part, doc)
    found = memory.entry_text(entry, doc, values.get("count"))
    if found is None and english(tag):
        return source  # its own words: nothing is missing
    if found is None:
        context = {"source": source, "role": "telegram", "params": sorted(values)}  # the slots' names, never a value
        key = _ask_key(part)
        _report_miss(key, tag, {**context, **({"stale": True} if stale and key == code else {})})
    return found


def standing(part: Any, tag: str) -> int:
    """Who wrote the entry a part's own words come from (``_entry``): 3 a person, 2 an import, 1 the generator, 0 none."""
    if not isinstance(part, Mapping) or not part:
        return 0
    return _rank(_entry(part, _doc(tag))[0])


def pinned(source: str, tag: str) -> Tuple[int, Optional[str]]:
    """A person's or an import's own wording of this exact sentence, an empty one too, and who wrote it (``standing``'s
    scale); ``(0, None)`` for a generated one or none."""
    doc = _doc(tag)
    entry = (doc.get("entries") or {}).get(memory.key_text(source))
    return (_rank(entry), memory.entry_text(entry, doc)) if _rank(entry) > 1 else (0, None)


@contextlib.contextmanager
def held() -> Iterator[Dict[str, Dict[str, Any]]]:
    """The misses of words said inside, kept back: what the page then leaves out asks for nothing, and the caller
    ``report``s the misses of what it shows."""
    misses: Dict[str, Dict[str, Any]] = {}
    token = _HELD.set(misses)
    try:
        yield misses
    finally:
        _HELD.reset(token)


def report(misses: Mapping[str, Dict[str, Any]], tag: str) -> None:
    """Misses ``held`` kept back, reported as if just met: into the panel being drawn, else to the generator."""
    for key, context in misses.items():
        _report_miss(key, tag, context)


@contextlib.asynccontextmanager
async def panel_draw(tag: str) -> AsyncIterator[None]:
    """One drawing of a panel: the rows and reasons the memory lacks are collected, each once, and asked for together
    after the panel is sent. A panel that lacks nothing asks for nothing."""
    misses: Dict[str, Dict[str, Any]] = {}
    token = _DRAWN.set(misses)
    try:
        yield
    finally:
        _DRAWN.reset(token)
    if misses:
        await asyncio.to_thread(request_words, tag, misses)


def request_words(tag: str, misses: Mapping[str, Dict[str, Any]]) -> None:
    """Ask the one translation worker for exactly this panel's words (``ui_translation.request_words``). What a full or
    failing queue did not take is asked for again by the next drawing."""
    try:
        from ouroboros.ui_translation import request_words as ask

        ask(drive_root(), tag, dict(misses))
    except Exception:
        log.debug("telegram i18n: panel words not asked for", exc_info=True)


def _report_miss(key: str, tag: Optional[str], context: Dict[str, Any]) -> None:
    if english(tag):
        return  # nothing to translate: the generator has no work and the memory no queue
    collected = _HELD.get()
    if collected is None:
        collected = _DRAWN.get()
    if collected is not None:
        collected.setdefault(key, context)
        return
    seen = _REPORTED.setdefault(tag, set())
    if key in seen:
        return
    seen.add(key)
    try:
        root = drive_root()
        if memory.record_missing(root, tag, [{"key": key, "context": context}])["accepted"]:
            _wake_generator(root, tag)
    except Exception:
        log.debug("telegram i18n: miss not recorded", exc_info=True)


def _wake_generator(root: pathlib.Path, tag: str) -> None:
    try:
        from ouroboros.ui_translation import on_language_event

        on_language_event("missing", root, tag)
    except Exception:
        log.debug("telegram i18n: generator wake skipped", exc_info=True)


def migration_target(settings: Mapping[str, Any]) -> Optional[str]:
    """The install language the bridge's retired ``TELEGRAM_LANGUAGE`` implies, once.

    ``ru`` chosen in the bridge before the install-wide language existed means the owner
    wants Russian; an install that has since chosen any language keeps its choice. ``None``
    when nothing is to be done (already migrated, English, or a language already chosen)."""
    if settings.get("TELEGRAM_LANGUAGE_MIGRATED"):
        return None
    legacy = normalize_language_tag(str(settings.get("TELEGRAM_LANGUAGE") or "").strip().lower())
    if not legacy or is_english(legacy) or language():
        return None
    return legacy


LanguagePost = Callable[[Dict[str, Any]], Any]

__all__ = [
    "CATALOG_PREFIX", "Index", "Texts", "configure", "drive_root", "language", "english", "label",
    "known_languages", "code_words", "says", "own_english", "saying", "migration_target", "say", "draft", "unseen",
    "standing", "pinned", "held", "report", "panel_draw",
]
