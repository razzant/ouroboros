"""The excerpts a packet seat reads of a task's produced files, and what a retained copy no excerpt shows says of itself.

``result_material`` lists what a task produced, each regular file with its exact retained copy; this module classifies
those copies (``classify_copies``), marking the rows it cannot excerpt, which ``result_material.answer_text`` names on
each file's own line (``no_excerpt``), and then renders the result subject's "Excerpts of the produced files" from the
text copies (``contents_section``). Text or not is the excerpt reader's own limit, never a signature: each copy's head is
read once, as far as an excerpt can reach, and a NUL in it or a failed UTF-8 decode marks its row ``not_text`` with what
its first bytes name (``archive_reader.byte_kind``; ``""``: unknown, said as "not UTF-8 text"), while a failed read
marks it ``unread``. A decodable file stays text whatever its first bytes resemble (a UTF-8 CSV may begin with BMP's
``BM``), as a textual PDF, HTML or SVG stays its source. Only text copies share the budget, shown in whole lines, else
whole characters, every cut named; when the budget runs out one sentence says so, never a second list of names: the
inventory above already names every file.
"""

from __future__ import annotations

import codecs
import re
from typing import Any, Dict, List, Optional

from ouroboros.utils import path_for_prose

EXCERPT_FLOOR, EXCERPT_TOTAL = 1200, 16_000
_HEAD_BYTES = EXCERPT_TOTAL * 4 + 4  # the most an excerpt reads: its whole budget, up to four UTF-8 bytes a character


def no_excerpt(item: Dict[str, Any]) -> str:
    """What a file's line says of a retained copy ``classify_copies`` marked; ``""`` for text."""
    if "unread" in item:
        return f"its copy could not be read ({item['unread']}), no excerpt; "
    if "not_text" in item:
        return f"not text: {item['not_text']}, no excerpt; " if item["not_text"] else "not UTF-8 text, no excerpt; "
    return ""


def _read_head(item: Dict[str, Any], size: int) -> Optional[bytes]:
    """The first ``size`` bytes of a row's retained copy, else ``None`` with ``unread`` on the row."""
    try:
        with open(item["retained"], "rb") as handle:
            return handle.read(size)
    except OSError as exc:
        item["unread"] = type(exc).__name__
        return None


def _is_text(head: bytes, size: int) -> bool:
    """The excerpt reader's own limits: no NUL and valid UTF-8, a character split at the end waiting unless the head is
    the whole ``size``-byte file."""
    try:
        codecs.getincrementaldecoder("utf-8")().decode(head, final=len(head) >= size)
    except UnicodeDecodeError:
        return False
    return b"\0" not in head


def classify_copies(files: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The rows among ``files`` whose retained copy is text, after marking every other retained row ``not_text`` or
    ``unread`` (the module docstring)."""
    from ouroboros.archive_reader import byte_kind

    texts = []
    for item in files:
        if not item.get("retained") or (head := _read_head(item, _HEAD_BYTES)) is None:
            continue
        if _is_text(head, int(item.get("size") or 0)):
            texts.append(item)
        else:
            item["not_text"] = byte_kind(head)[0]
    return texts


def contents_section(candidates: List[Dict[str, Any]], budget: int) -> str:
    """Exact excerpts of the text copies ``classify_copies`` returned within ``budget`` characters (at most
    ``EXCERPT_TOTAL``), for a packet seat; a copy gone since it was classified is marked ``unread``."""
    blocks = ["## Excerpts of the produced files", "",
              "Exact bytes from each file's retained copy, its first lines within this packet's budget."]
    remaining, spent = min(EXCERPT_TOTAL, max(0, int(budget))), False
    for position, item in enumerate(candidates):
        share = min(remaining, max(EXCERPT_FLOOR, remaining // (len(candidates) - position)))
        if share <= 0:  # the budget never grows back: no later row gets a share either
            spent = True
            break
        head = _read_head(item, share * 4 + 4)
        if head is None:  # gone since its head was read: its own line says so
            continue
        whole = len(head) >= int(item.get("size") or 0)
        text = codecs.getincrementaldecoder("utf-8")().decode(head, final=whole)
        lines = text.splitlines(keepends=True)
        if not whole and lines and lines[-1].splitlines()[0] == lines[-1]:
            lines.pop()
        shown, used = [], 0
        for line in lines:
            if used + len(line) > share:
                break
            shown.append(line)
            used += len(line)
        excerpt = "".join(shown) or text[:share]
        remaining -= len(excerpt)
        fence = "`" * max(3, 1 + max((len(run) for run in re.findall(r"`+", excerpt)), default=0))
        omitted = ("the whole file shown" if whole and excerpt == text else
                   f"its first {len(shown)} lines shown; the rest is in its retained copy" if shown else
                   f"its first {len(excerpt)} characters shown; the rest is in its retained copy")
        blocks += ["", f"### {path_for_prose(item['path'])} ({omitted})"] + (
            [fence, excerpt.rstrip("\n"), fence] if excerpt else [])
    if spent:
        blocks += ["", "A text file above without an excerpt here was not excerpted: the excerpt budget is spent; its "
                   "retained copy holds it."]
    return "\n".join(blocks) if len(blocks) > 3 else ""
