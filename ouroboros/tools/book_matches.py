"""Which parts of the reference books speak about a set of files: exact names, no judgment and no model call.

A reader that cannot open the books (a packet reviewer of a change, a council seat without tools) is sent the parts that
name its files (``governance_context``, ``plan_body_pack``). The books are long, so a part is small: the smallest headed
section that names a file, and not its chapter. Three things keep a small part from misleading its reader:

* the words that open the sections it stands in come before it, because a part of a rule is read with what introduces it;
* a handbook section that names a file in its own words brings its subsections, which those words announce;
* a section that a selected one names by its title, in quotes, comes too (``cited_units``): "see "Paying down a size cap"".

A rule with none of these ties is not found. Where there is room the rest of a matched handbook chapter carries it
(``rest_units``), after everything that was matched.
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

LISTING = " (excerpt: its lines naming a touched file)"


def normalize(path: Any) -> str:
    return str(path or "").replace("\\", "/").lstrip("./")


def touched_names(touched_paths: Optional[Iterable[Any]]) -> tuple[tuple[tuple[str, re.Pattern], ...], ...]:
    """One group per touched file: its repo-relative path, its file name, alone or after folders it stands in, and a
    Python module's member as the books write it, each as ``(its letters, a token matcher)``: a broad change asks
    hundreds of names of every candidate text, and the letters alone answer most of that at once.

    Directory prefixes are deliberately absent — ``web/`` or ``ouroboros/``
    would match nearly every chapter and so select nothing."""
    groups: list[tuple[str, ...]] = []
    seen: set[str] = set()
    for raw in touched_paths or ():
        rel = normalize(raw)
        if not rel or rel.endswith("/") or rel in seen:
            continue
        seen.add(rel)
        *folders, base = rel.split("/")
        inside = ""  # ``tools/git.py`` is ``ouroboros/tools/git.py``, and ``devtools/git.py`` is another file
        for folder in folders:
            inside = rf"(?:{inside}{re.escape(folder)}/)?"
        spelled = {base: rf"(?<![A-Za-z0-9_/-])(?:(?:\.{{1,3}}|…)/)*{inside}{re.escape(base)}"}
        if folders:
            spelled[rel] = rf"(?<![A-Za-z0-9_-]){re.escape(rel)}"
        stem, _dot, suffix = base.rpartition(".")  # a stem of one word is a common word: ``owner_hurry.gate``, never ``loop.x``
        if suffix == "py" and "_" in stem.strip("_"):
            spelled[f"{stem}."] = rf"(?<![A-Za-z0-9_-]){re.escape(stem)}\.(?!(?:py|js|jsonl?|md|sqlite)\b)[A-Za-z_]\w*"
        groups.append(tuple((name, re.compile(rf"{token}(?![A-Za-z0-9_-])")) for name, token in spelled.items()))
    return tuple(groups)


def mentions(text: str, groups: Iterable[tuple[tuple[str, re.Pattern], ...]]) -> tuple[int, int]:
    """``(touched files mentioned, mentions)`` of those files in ``text``.

    A name matches only as its own token: neither ``review_git.py`` nor another folder's ``git.py`` mentions
    ``ouroboros/tools/git.py``. The spellings of a file overlap, so the largest count of one is its count."""
    files = count = 0
    for group in groups:
        found = max((len(pattern.findall(text)) for name, pattern in group if name in text), default=0)
        if found:
            files += 1
            count += found
    return files, count


def sections(source) -> list:
    """``(start_byte, title, text, above)`` of each headed section: its own text up to the next heading, its title after
    the titles above it, and the starts of the sections above it that say something before their first subheading."""
    out, above, heads = [], [], [heading for heading in source.headings if heading.level > 1]
    for heading, following in zip(heads, [*heads[1:], None]):
        above = [item for item in above if item[0].level < heading.level]
        start, end = heading.span.start_byte, following.span.start_byte if following else len(source.raw)
        text = source.raw[start:end].decode("utf-8").strip()
        out.append((start, " › ".join(item.title for item in (*(up for up, _says in above), heading)), text,
                    tuple(up.span.start_byte for up, says in above if says)))
        above.append((heading, "\n" in text))
    return out


def opening_units(source) -> list:
    """Everything between a chapter's H1 and its first subheading (all of a chapter without one) as selectable
    ``(start_byte, text, is_code)`` units: each outermost paragraph, list and code block, and any other text
    between them (a table), so nothing a chapter says before its first subheading is beyond selection."""
    heads = source.headings
    start = heads[0].span.end_byte if heads and heads[0].level == 1 else 0
    end = next((heading.span.start_byte for heading in heads if heading.level > 1), len(source.raw))
    code = {(span.start_byte, span.end_byte) for span in source.code_blocks}
    units, at = [], start
    for span in sorted((*source.paragraphs, *source.lists, *source.code_blocks),
                       key=lambda span: (span.start_byte, -span.end_byte)):
        if span.start_byte < at or span.end_byte > end:  # nested in a unit already taken, or past the opening
            continue
        units.append((at, source.raw[at:span.start_byte].decode("utf-8"), False))
        units.append((span.start_byte, source.text_at(span), (span.start_byte, span.end_byte) in code))
        at = span.end_byte
    units.append((at, source.raw[at:end].decode("utf-8"), False))
    # A code block's span is its content: its fence lines fall in the text between units and are no unit.
    units = [(offset, text if is_code else "\n".join(line for line in text.splitlines()
                                                     if not re.match(r"\s*(```|~~~)", line)), is_code)
             for offset, text, is_code in units]
    return [(offset, text.strip(), is_code) for offset, text, is_code in units if text.strip()]


def chapter_parts(chapter) -> list:
    """``(start_byte, title, text, is_code, above)`` of everything a chapter says: its opening blocks, then its
    headed sections (``sections``)."""
    return [*((start, f"opening block {number}", text, is_code, ())
              for number, (start, text, is_code) in enumerate(opening_units(chapter), 1)),
            *((start, title, text, False, above) for start, title, text, above in sections(chapter))]


def _introduction(chapter) -> str:
    """The paragraph under a chapter's title: no unit of its own, because the packet's index carries it where it names a
    touched file (``governance_context``)."""
    from ouroboros.reference_books import _preamble

    return chapter.text_at(_preamble(chapter)).strip()


def book_units(chapters, names, *, resident_selectable: bool, parts: bool = False) -> tuple[list, set]:
    """The matched units in the order a share considers them, ``(order, "<chapter>#<title>", text, reason)``: headed
    sections and opening blocks whose text names a touched file, each after the opening words of the sections above it
    and, with ``parts``, before its own subsections. A listing (the module directory) gives only its lines that name one,
    and comes after the authored prose: by count alone its lines would displace the sections that explain those files.
    A chapter's introduction is skipped unless ``resident_selectable``; the set returned holds the paths of the chapters
    whose skipped one named a touched file."""
    units, introduced = [], set()
    for chapter in chapters if names else ():
        pieces = {start: (title, text, is_code, above) for start, title, text, is_code, above in chapter_parts(chapter)}
        introduction = _introduction(chapter)
        matched: dict = {}  # start: (is_listing, rank, title, text, reason)
        for start, (title, body, is_code, _above) in pieces.items():
            if not is_code and body.strip() == introduction and not resident_selectable:
                if mentions(body, names)[0]:
                    introduced.add(chapter.source_path)
                continue
            if is_code:
                body, title = "\n".join(line for line in body.splitlines() if mentions(line, names)[0]), title + LISTING
            files, count = mentions(body, names)
            if files:
                matched[start] = (is_code, -files * 1000 - count, title, body, f"mentions {files} touched file(s), {count} time(s)")
        around: dict = {}  # a parent or a part takes the rank of the best section it goes with, and the sort keeps their order
        for start, (_title, _text, _code, above) in pieces.items():
            if start in matched:
                for up in above:
                    around.setdefault(up, []).append((matched[start][1], "opens the section a matched one stands in"))
            for up in above if parts else ():
                if up in matched:
                    around.setdefault(start, []).append((matched[up][1], "a part of a section that names a touched file"))
        for start, reasons in around.items():
            rank, reason = min(reasons)
            own = matched.get(start)
            matched[start] = (False, min(rank, own[1]), *own[2:]) if own else (False, rank, *pieces[start][:2], reason)
        units += [((listing, rank, chapter.source_path, start), f"{chapter.source_path}#{title}", text, reason)
                  for start, (listing, rank, title, text, reason) in matched.items()]
    return sorted(units), introduced


def cited_units(chapters, units: Iterable[tuple]) -> list:
    """The sections that a selected unit names by title, in quotes, in its own chapter, in the shape of ``units``."""
    units = list(units)
    selected, out = {address for _order, address, _text, _reason in units}, {}
    paths = {address.split("#", 1)[0] for address in selected}
    by_title = {(chapter.source_path, title.rsplit(" › ", 1)[-1]): ((False, 0, chapter.source_path, start),
                                                                    f"{chapter.source_path}#{title}", text)
                for chapter in chapters if chapter.source_path in paths for start, title, text, _above in sections(chapter)}
    for _order, address, text, _reason in units:
        path, _, name = address.partition("#")
        for title in re.findall(r"[\"“]([^\"“”\n]+?)[.,;]?[\"”]", text):
            cited = by_title.get((path, title))
            if cited and cited[1] not in selected:
                out.setdefault(cited[1], (*cited, f"`{name}` refers to it by its title"))
    return list(out.values())


def rest_units(chapters, matched: Iterable[str], carried: Iterable[str]) -> list:
    """``(address, text)`` of what the chapters at the ``matched`` paths say beyond their introductions and the units
    already carried: rules that hold for every change and so name no file. The chapter with the least left comes first,
    so that short chapters arrive whole before a long one takes the room; within a chapter its own order stands."""
    matched, carried, rests = set(matched), set(carried), []
    for chapter in chapters:
        if chapter.source_path in matched:
            introduction = _introduction(chapter)
            rests.append([(address, text) for _start, title, text, _code, _above in chapter_parts(chapter)
                          for address in [f"{chapter.source_path}#{title}"]
                          if address not in carried and text != introduction and not re.fullmatch(r"#+ .*", text)])
    return [unit for rest in sorted(rests, key=lambda rest: sum(len(text) for _address, text in rest)) for unit in rest]
