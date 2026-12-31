"""Sentence openings shared by authored memory and display projections."""
from __future__ import annotations

import re

_STOP = re.compile(r'(?<=[.!?。！？])\s+')  # a sentence stop followed by whitespace
_PARAGRAPH_BREAK = re.compile(r"\n[^\S\n]*\n")  # a blank line, LF or CRLF, spaces on it included


def first_sentence(text: str) -> str:
    """Keep the opening through its punctuation, without a length cut or a retelling."""
    return _STOP.split(str(text).strip(), maxsplit=1)[0]


def sentences(text: str) -> list[str]:
    """``text`` split at every stop the openings read (the connections map factors a server's shared sentences by it)."""
    return _STOP.split(str(text).strip())


def first_whole_sentence(text: str) -> str:
    """The opening through the first stop that ends a sentence, for text whose line would mislead if cut inside one
    (an MCP tool's description in the connections map).

    It reads the same stops as ``first_sentence`` but passes one followed by a lowercase letter or a digit, or a
    period closing a run of single letters (``e.g.``, ``А.С.``) or a bare number (``1.``), so it only ever keeps more.
    ``first_sentence`` stays the exact opening that stored names and memory pages compare.
    """
    text = str(text).strip()
    for match in _STOP.finditer(text):
        stop, following = match.start(), text[match.end():match.end() + 1]
        if following.islower() or following.isdigit():
            continue
        if text[stop - 1] == "." and (_closes_initials(text, stop) or _closes_number(text, stop)):
            continue
        return text[:stop]
    return text


def opening_paragraphs(text: str) -> str:
    """The opening as its author laid it out: through the first blank line after a finished sentence, so a heading or a
    label never stands alone and no paragraph is cut inside. A text without such a line is its own opening."""
    text = str(text).strip()
    end = _PARAGRAPH_BREAK.search(text, len(first_whole_sentence(text)))
    return text[:end.start()].rstrip() if end else text


def completion_opening(text: str) -> str:
    """A finished work's own line (its card, room row and portal): the opening through its first sentence, read past
    stops that end none and never into the next paragraph.

    It starts where ``first_sentence`` does, keeping a heading paragraph that has no stop, and passes a stop followed
    by a lowercase letter, a one-letter abbreviation's period beside another one (``в т. ч.``, ``e.g.``) or, for a
    lowercase letter, before a digit (``п. 3``, never ``Plan B. 42``), and a list number that opens its line (``1.``).
    A sentence ending on a number or followed by one ends there (``Windows 11.``, ``Done. 42 rows``). Its own
    ``first_sentence`` is the text's, so it projects once.
    """
    text = str(text).strip()
    first = _STOP.search(text)
    if first is None:
        return text
    for paragraph_end in _PARAGRAPH_BREAK.finditer(text):
        if paragraph_end.start() >= first.start():
            text = text[:paragraph_end.start()].rstrip()
            break
    for match in _STOP.finditer(text):
        if not _reads_past(text, match.start(), match.end()):
            return text[:match.start()]
    return text


def _reads_past(text: str, stop: int, after: int) -> bool:
    """The display line continues through this stop (``completion_opening``)."""
    following = text[after:after + 1]
    if following.islower():
        return True
    if text[stop - 1] != ".":
        return False
    if _closes_letter(text, stop):  # ``п. 3`` reads on, ``Plan B. 42`` ends: a numbered item's letter is lowercase
        return (following.isdigit() and text[stop - 2].islower()) or _beside_letter(text, stop, after)
    return _opens_list(text, stop)


def _closes_letter(text: str, stop: int) -> bool:
    """The period before ``stop`` follows one letter standing alone (``т.``, the ``g`` of ``e.g.``)."""
    return (2 <= stop <= len(text) and text[stop - 1] == "." and text[stop - 2].isalpha()
            and (stop == 2 or not (text[stop - 3].isalnum() or text[stop - 3] == "_")))


def _beside_letter(text: str, stop: int, after: int) -> bool:
    """That letter's abbreviation has another just before or after it: ``т. ч.``, ``e.g.``, ``А. С.``."""
    before = stop - 3
    while before >= 0 and text[before].isspace():
        before -= 1
    following = after + 2
    return _closes_letter(text, before + 1) or (
        _closes_letter(text, following) and (following == len(text) or not text[following].isalnum()))


def _opens_list(text: str, stop: int) -> bool:
    """The period before ``stop`` closes a number that opens its line, a list item's ``1.``."""
    start = stop - 1
    while start > 0 and text[start - 1].isdigit():
        start -= 1
    line = start
    while line > 0 and text[line - 1] in " \t":
        line -= 1
    return start < stop - 1 and (line == 0 or text[line - 1] == "\n")


def _closes_initials(text: str, stop: int) -> bool:
    """The period before ``stop`` ends two single letters each followed by a period, at a word's start."""
    if stop < 4 or not (text[stop - 4].isalpha() and text[stop - 3] == "." and text[stop - 2].isalpha()):
        return False
    return stop == 4 or not (text[stop - 5].isalnum() or text[stop - 5] == "_")


def _closes_number(text: str, stop: int) -> bool:
    """The period before ``stop`` ends digits that stand alone (a list number such as ``1.``)."""
    start = stop - 1
    while start > 0 and text[start - 1].isdigit():
        start -= 1
    return start < stop - 1 and (start == 0 or text[start - 1].isspace())
