"""One cleaning of the interface dictionaries made while names, addresses and amounts still counted as labels.

The page overlay used to ask for every unmarked text, so an older dictionary may hold a person's things as generated
entries, as refused keys and in its queue, and hand them out with Export. An entry does not say which screen it came
from, and no rule can tell a person's word by the word. What can be told is whose English it is: a generated entry
stays when a host catalog owns its key or when every piece of it stands in the program's own files, read as their
languages spell text. The rest leaves, and a label among it is asked for again when its screen opens. Owner and
imported entries are never touched. Needed as long as an install may come from 7.14.8 or an earlier version, by an
update or back from a rollback."""

from __future__ import annotations

import html
import itertools
import logging
import math
import pathlib
import re
from typing import Any, Callable, Dict, Iterable, List, Tuple

from ouroboros import i18n_memory as memory
from ouroboros.ui_language import is_english, normalize_language_tag
from ouroboros.utils import read_json_dict, utc_now_iso

log = logging.getLogger(__name__)

MARK = "cleaned"  # the dictionary's header field: when, how many entries and refused keys left, and the file's revision
_REPO = pathlib.Path(__file__).resolve().parents[1]
_STRING = r"'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\""
_SCRIPT = re.compile(r"//[^\n]*|/\*.*?\*/|" + _STRING + r"|/(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\n\[])+/|[`(){}]", re.S)
_CHUNK = re.compile(r"(?:\\.|\$(?!\{)|[^`\\$])*", re.S)  # a template up to its next value or its end
_PYTHON = re.compile(r"#[^\n]*|\"\"\".*?\"\"\"|'''.*?'''|" + _STRING, re.S)
_ADJOINING = re.compile(r"[\s\\+]*[rRbBfFuU]{0,2}")
_ESCAPE = re.compile(r"\\(?:u\{?([0-9a-fA-F]{4,6})\}?|(.))", re.S)
_MANIFEST = re.compile(r"^[ -]*\w+: +[\"']?([^\s'\"\[{|>].*?)[\"']?$", re.M)  # a skill's name and purpose, as its card shows them
_CODE = re.compile(r"[\w-]+(?:\.[\w-]+)+")  # the name of a row of a closed table: `chat.copy_code`
_SURE = frozenset({"Settings", "Cancel", "Save"})  # labels every version of the page spells: without them the files are not the page's
# What parts a sentence, in a source and in a key alike: a slot, the marks of markup and of a value, and the dot between facts.
_BREAK = re.compile(r"\{[A-Za-z_]\w*\}|</?\d+>|[<>\"{}]| · ")
_NUMBER = re.compile(r"-?\d+(?:[.,:/-]\d+)*")  # a key has a slot where its source may spell a number
_EDGES = " \xa0.,:;…·()[]“”\"'‘’–—-+/%$→›"
_MANY = 64  # wordings of one text; more of them are a list, not a sentence


def _pieces(texts: Iterable[str], between: re.Pattern = _BREAK) -> set:
    parts = {part.strip(_EDGES) for text in texts for part in between.split(memory.key_text(text))}
    return {part for part in parts if any(map(str.isalnum, part))}


def _plain(literal: str) -> str:
    return _ESCAPE.sub(lambda m: chr(int(m[1], 16)) if m[1] else " " if m[2] in "nt" else m[2].strip("\n"), literal)


def _script_words(text: str) -> set:
    """What a script spells: its literals, and every wording of the sums and templates made of them. In those a part is the
    list of what may stand in its place: a literal, or ``{}`` for a value with the literals its expression holds."""
    out: set = set()

    def wordings(parts: List[List[str]]) -> List[str]:
        tails = {""}  # of the wordings so far, what stands after the last break: the rest of each is a piece already
        for part in parts:
            cut = [_BREAK.split(tail + choice) for tail in tails for choice in part]
            out.update(piece for pieces in cut for piece in pieces[:-1])
            tails = set(sorted({pieces[-1] for pieces in cut})[:_MANY])
        out.update(tails)
        return ["".join(one) for one in itertools.product(*parts)] if math.prod(map(len, parts)) <= _MANY else ["{}"]

    def template(at: int) -> Tuple[int, List[str]]:
        parts: List[List[str]] = []
        while True:
            chunk = _CHUNK.match(text, at)
            parts.append([_plain(chunk[0])])
            if not text.startswith("${", chunk.end()):
                return chunk.end() + 1, wordings(parts)
            at, inner = level(chunk.end() + 2)
            parts.append(["{}", *inner])

    def level(at: int) -> Tuple[int, List[str]]:
        """Read up to the bracket that closes this level: where it ends, and the texts said directly on it."""
        said, parts, end = [], [], at
        while found := _SCRIPT.search(text, at):
            token, start, at = found[0], found.start(), found.end()
            if token in ")}":
                break
            if token[0] == "/":
                if token[1] not in "/*" and text[:start].rstrip()[-1:] not in "(,=:[!&|?{};>+":
                    at = start + 1  # a division, not a pattern
                continue
            if token in "({":
                at, inner = level(at)
                part = ["{}", *inner]
            else:
                at, part = template(at) if token == "`" else (at, [_plain(token[1:-1])])
            if parts and text[end:start].strip() != "+":
                said += wordings(parts)
                parts = []
            parts.append(part)
            end = at
        said += wordings(parts)
        return at, said if len(said) <= _MANY else []

    at = 0
    while at < len(text) and _SCRIPT.search(text, at):
        at, _said = level(at)
    return out


def _python_words(text: str) -> set:
    """Its literals, those that adjoin as one text; comments and texts in triple quotes speak to a reader of the code."""
    texts, end = [""], 0
    for found in _PYTHON.finditer(text):
        if found[0][0] != "#" and found[0][:3] not in ('"""', "'''"):
            if not _ADJOINING.fullmatch(text, end, found.start()):
                texts.append("")
            texts[-1] += _plain(found[0][1:-1])
            end = found.end()
    return set(texts)


# The files that hold the interface's English: the page, the bundled skills, and the host, whose sentences the page shows.
_READERS: Dict[str, Callable[[str], Iterable[str]]] = {
    **dict.fromkeys(("web/*.html", "skills/**/*.html"), lambda text: {text} | _script_words(text)),
    **dict.fromkeys(("web/*.js", "web/modules/**/*.js", "skills/**/*.js"), _script_words), "skills/*/SKILL.md": _MANIFEST.findall,
    **dict.fromkeys(("skills/**/*.py", "ouroboros/**/*.py", "supervisor/**/*.py", "server.py"), _python_words)}


def _interface_words() -> set:
    """Every piece of text the program's own files spell, without tests. ``OSError`` when they cannot be read whole: what
    the program says is then unknown, and nothing is judged by it."""
    words: set = set()
    for path, read in ((path, read) for pattern, read in _READERS.items() for path in _REPO.glob(pattern)):
        if not {"tests", "vendor", "node_modules"} & set(path.relative_to(_REPO).parts) and not path.name.endswith(".min.js"):
            words |= _pieces(map(html.unescape, read(path.read_text(encoding="utf-8", errors="replace"))))
    if not _SURE <= words:
        raise FileNotFoundError(f"the interface's files under {_REPO} are not all there")
    return words | _pieces(filter(_NUMBER.search, words), _NUMBER)


def own_words() -> Callable[[str, Dict[str, Any]], bool]:
    """``(key, entry or queued row) -> whether its English is the program's own``. Reads the files once."""
    from ouroboros.ui_translation import catalog_entries

    catalog, words = catalog_entries(), _interface_words()

    def ours(key: str, entry: Dict[str, Any]) -> bool:
        if key in catalog or entry.get("context") == memory.HOST_TEMPLATE_CONTEXT or entry.get("host_template"):
            return True
        if memory.is_code_key(key):  # what an older version said under a code of its own words is read as those words
            key = key[len(memory.CODE_PREFIX):]
            if _CODE.fullmatch(key):
                return True
        return _pieces([memory.split_scope(key)[0]]) <= words
    return ours


def settled(doc: Dict[str, Any]) -> bool:
    """Whether the file was cleaned and only versions that keep values out have written it since: ``update_memory`` moves
    the mark's revision with the file's, while a version from before the mark, back after a rollback, moves the file's alone."""
    mark = doc.get(MARK)
    return isinstance(mark, dict) and mark.get("revision") == doc.get("revision")


def clean(doc: Dict[str, Any], ours: Callable[[str, Dict[str, Any]], bool]) -> Dict[str, Any]:
    """Take out what the program never says, in place, and mark the document; a settled one is returned as it is."""
    if not settled(doc):
        gone = [key for key, entry in doc["entries"].items() if entry.get("provenance") == "generated" and not ours(key, entry)]
        for key in gone:
            del doc["entries"][key]
        removed, before = len(gone) + len(doc.get("refused") or {}), doc.get(MARK) or {}
        # A second cleaning that finds nothing leaves the first one's date and count to the line beside Export.
        doc[MARK] = {**(before if before.get("removed") and not removed else {"at": utc_now_iso(), "removed": removed}), "revision": doc["revision"]}
        doc["refused"] = {}
    return doc


def for_export(doc: Dict[str, Any]) -> Dict[str, Any]:
    """What a dictionary hands out, also in the seconds before its one cleaning: the program's own words, the owner's
    and an import's. The refused keys, which Import does not read, stay home."""
    doc = doc if settled(doc) else clean(doc, own_words())
    return {field: value for field, value in doc.items() if field != "refused"}


def _queued_before(drive_root: pathlib.Path, tag: str) -> Dict[str, Dict[str, Any]]:
    """The rows an older version queued: ``record_missing`` marks its own since values are kept out."""
    rows = (read_json_dict(memory.pending_path(drive_root, tag)) or {}).get("items")
    return {key: row for key, row in (rows if isinstance(rows, dict) else {}).items() if isinstance(row, dict) and not row.get("label")}


def waiting(drive_root: pathlib.Path) -> List[str]:
    """The languages with something an older version wrote: in a dictionary that can be read (another is left as it is), or
    in a queue, which the generator buys whatever became of its dictionary."""
    tags = {normalize_language_tag(path.name.split(".")[0]) for path in memory.memory_dir(drive_root).glob("*.json")}
    docs = {tag: memory.cached_memory(drive_root, tag) for tag in tags if not is_english(tag)}
    return sorted(tag for tag, doc in docs.items() if (doc is not None and not settled(doc)) or _queued_before(drive_root, tag))


def run(drive_root: pathlib.Path, announce: Callable[[str, int], Any]) -> None:
    """Clean every dictionary that waits for it, its queue first: of what was queued before only the program's own words
    are still bought. While those cannot be told the queue made before is let go: a label is asked for again."""
    tags = waiting(drive_root)
    if not tags:
        return
    try:
        ours = own_words()
    except OSError:
        log.warning("interface dictionaries were not cleaned: the interface's own files cannot be read", exc_info=True)
        ours = None
    for tag in tags:
        try:
            before = {key: row.get("context") or {} for key, row in _queued_before(drive_root, tag).items()}
            taken = memory.take_pending(drive_root, tag, len(before), before) if before else []
            if ours is None:
                continue
            if labels := [(key, {**row, "label": True}) for key, row in taken if ours(key, row)]:
                memory.requeue_pending(drive_root, tag, labels)
            doc = memory.cached_memory(drive_root, tag)
            if doc is None or settled(doc):
                continue
            doc = memory.update_memory(drive_root, tag, lambda current: clean(current, ours))
            log.info("interface dictionary %s: %s entries that are not the program's own words left it", tag, doc[MARK]["removed"])
            announce(tag, doc["revision"])
        except (OSError, TimeoutError, memory.MemoryFormatError):
            log.warning("interface dictionary %s was not cleaned; the next run of the generator tries again", tag, exc_info=True)
