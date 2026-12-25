"""What governs one plan that changes Ouroboros's own body: the constitutional pack its council reads.

Every judge reads the same few texts whole: BIBLE.md, the key invariants and the frozen contracts, because a plan can
break any of them without naming it. Then come the parts the plan changes, as the reference books describe them today:
the chapters that own the declared files and the sections of other chapters that name one (``plan_sources``). Everything
else is named, so that a judge knows what it has not read (owner decision 2026-12-24: the map and the needed chapters,
not the whole Architecture). The declared ``affected_paths`` choose, never the plan's prose (BIBLE P5).

One capture serves every delivery of an ask (``body_governance``). ``BodyPack.reads`` is the part of a seat with tools: the
first texts are mandatory full reads, the owning chapters are where it starts, the Body Map leads to the rest.
``BodyPack.texts`` is the part of a seat without: the texts themselves, the chosen ones as far as its own window holds
them, and the packet index of both books with line ranges, by which it can ask for a section.
"""

from __future__ import annotations

import itertools
import os
import pathlib
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional

from ouroboros.tools.book_matches import book_units, cited_units, touched_names
from ouroboros.tools.governance_context import BODY_INVARIANTS_CHAPTER

CONTRACT_CHAPTERS = (BODY_INVARIANTS_CHAPTER, "docs/architecture/11-frozen-contracts-v1.md")
HANDBOOK_FOLDER = "docs/development/"
LISTING = "-module-directory.md"  # a list of files is no chapter to read whole: its rows that name a declared file ride


class PlanPacketError(ValueError):
    """Typed assembly failure: a body plan's pack without its governance documents."""


@dataclass(frozen=True)
class BookSource:
    """One piece of the reference books: a chapter whole or, with ``section``, a part of it."""

    path: str
    chapter: str  # its title, the address inside a composed copy
    text: str
    why: str
    section: str = ""
    excerpt: bool = False  # a listing's rows that name a declared file: a text to carry, no address to read
    parts: tuple = ()  # the chapter's sections that name a declared file, for a packet with no room for it whole

    def address(self, root: Optional[pathlib.Path] = None, copies: Optional[Mapping[str, str]] = None) -> str:
        """Where a reader finds it: its repository path, the file under ``root`` in that reader's own separators, or its
        chapter in the composed copy of its book."""
        copy = (copies or {}).get("DEVELOPMENT.md" if self.path.startswith(HANDBOOK_FOLDER) else "ARCHITECTURE.md")
        where = f"`{copy or (root.joinpath(*self.path.split('/')) if root else self.path)}`"
        return where + (f', chapter "{self.chapter}"' if copy and self.chapter else "") + (
            f', section "{self.section}"' if self.section else "")

    def carried(self) -> str:
        return f"## {self.address()}: {self.why}\n\n{self.text}\n\n---\n"


def _body_path(root: pathlib.Path, declared: Any) -> str:
    """A declared path as the body's repository spells it, a folder with its slash; ``""`` for what names no place in it.

    A plan may name a file of a candidate or a clone by its full path: its place here is the tail that begins at a top
    entry of the installed body and lacks the fewest parts here. A pattern stands for the folder it begins in, and a new
    name without a suffix is a folder too: its bare word would match half of the books."""
    from ouroboros.tools.plan_evidence import _split_selector
    from ouroboros.tools.plan_spec import _is_path_locator

    locator = _split_selector(str(declared or "").strip())[0].replace("\\", "/")
    parts = [part for part in locator.split("/") if part not in ("", ".")] if _is_path_locator(locator) else []
    fixed = list(itertools.takewhile(lambda part: not set("*?[") & set(part), parts))
    if not fixed:
        return f"{'/'.join(parts)}/" if parts else ""
    top = {entry.name for entry in root.iterdir()}
    absolute = locator.startswith("/") or pathlib.PureWindowsPath(locator).is_absolute()  # as either kind of system writes it

    def lacking(tail: str) -> int:  # ``os.path`` answers False where the filesystem refuses the name itself (over-long)
        here = tail.split("/")
        return next(at for at in range(len(here) + 1) if os.path.exists(root.joinpath(*here[:len(here) - at])))

    tails = ["/".join(fixed[at:]) for at, part in enumerate(fixed) if part in top]
    placed = min(tails, key=lacking) if tails and (absolute or fixed[0] not in top) else "/".join(fixed) if tails else ""
    path = placed or "/".join(fixed[-1:] if absolute else fixed)
    named = "." in path.rsplit("/", 1)[-1] or os.path.isfile(root / path)
    if absolute and not placed and not named:
        return ""  # the root of some checkout, or a place outside every one
    return path if named and len(fixed) == len(parts) and not os.path.isdir(root / path) else f"{path}/"


def plan_sources(root: pathlib.Path, architecture: Any, handbook: Any, manifest: Any,
                 affected_paths: Iterable[Any]) -> tuple[tuple, tuple, list]:
    """``(floor, chosen, gaps)``: ``CONTRACT_CHAPTERS``; what the books say about the declared files, the most needed
    first; a sentence for each thing the books lack or leave to a manual of its own.

    The chapters that own a file come first, whole. A declared chapter owns itself; any other path has the manuals that
    ``ouroboros/domains.toml`` ``[references]`` names for it, the first of them before the others. Then come the sections
    of other Architecture chapters that name a declared file, the match a packet reviewer of a change gets
    (``book_matches.book_units``). A book of one physical file is the floor itself: nothing to choose."""
    from ouroboros.code_shape_facts import is_test_source

    if architecture.legacy:
        entry = architecture.entrypoint
        return (BookSource(entry.source_path, "", entry.text, "the whole book, one file"),), (), []
    chapters = {chapter.source_path: chapter for book in (architecture, handbook) if book is not None and not book.legacy
                for chapter in book.chapters}

    def source(path: str, text: str, why: str, **more: Any) -> BookSource:
        return BookSource(path, chapters[path].headings[0].title, text, why, **more)

    paths = [path for path in dict.fromkeys(_body_path(root, raw) for raw in affected_paths or ()) if path]
    owners = {path: [path] if path in chapters else [manual for manual in (manifest.manuals_for(path) if manifest else ())
                                                     if manual in chapters] for path in paths}
    # a folder's own name is a common word, so ``touched_names`` has none for it
    beyond = [chapter for chapter in architecture.chapters if chapter.source_path not in CONTRACT_CHAPTERS]
    units, _introduced = book_units(beyond, touched_names(paths), resident_selectable=False)
    sections = [source(path, text, why, section="" if title.startswith("opening block") else title,
                       excerpt=bool(listing) or path.endswith(LISTING))  # the words before a list's rows are no chapter either
                for (listing, *_order), address, text, why in [*units, *cited_units(beyond, units)]
                for path, title in [address.split("#", 1)]]
    first = Counter(found[0] for found in owners.values() if found)
    others = Counter(manual for found in owners.values() for manual in found[1:] if manual not in first)
    whole = [path for path, _count in (*first.most_common(), *others.most_common())
             if path not in CONTRACT_CHAPTERS and not path.endswith(LISTING)]
    chosen = [source(path, chapters[path].text, f"{'owns' if path in first else 'also covers'} "
                     f"{first.get(path) or others[path]} of the declared files",
                     parts=tuple(part for part in sections if part.path == path)) for path in whole]
    chosen += [part for part in sections if part.path not in whole]
    floor = [source(path, chapters[path].text, "every plan for the body is held to it")
             for path in CONTRACT_CHAPTERS if path in chapters]

    def listed(items: Iterable[str]) -> str:
        return ", ".join(f"`{item}`" for item in items)

    gaps = [f"This body's Architecture holds no `{path}`." for path in CONTRACT_CHAPTERS if path not in chapters]
    unowned = [path for path in paths if not owners[path] and not is_test_source(path)]
    beside = dict.fromkeys(manual for path in paths if path not in chapters and manifest
                           for manual in manifest.manuals_for(path) if manual not in chapters)
    if unowned:
        gaps.append(f"No chapter owns {listed(unowned)}.")
    if beside:
        gaps.append(f"These files also have manuals of their own, not carried here: {listed(beside)}.")
    if not paths:
        gaps.append("This ask declares no file of the body, so no chapter was chosen for it.")
    elif not chosen and not unowned:
        gaps.append("No chapter was chosen for this ask: the books describe none of the files it declares.")
    return tuple(floor), tuple(chosen), gaps


@dataclass(frozen=True)
class BodyPack:
    """One body plan's pack, from one capture."""

    root: pathlib.Path
    bible: str
    floor: tuple  # what every judge reads whole beside BIBLE
    chosen: tuple
    gaps: tuple  # sentences that name what the pack lacks
    design: Optional[str]
    architecture: Any
    handbook: Any

    @property
    def reading_chars(self) -> int:
        """What a seat with tools is ordered to read in full."""
        return len(self.bible) + sum(len(source.text) for source in self.floor)

    def books(self) -> dict:
        """The capture's books by the name of the copy a session seat reads on a managed work engine, which never reaches
        the serving checkout (``plan_dialogue.session_copies`` places them with the ask's other sources)."""
        from ouroboros.reference_books import compose_book

        texts = {"BIBLE.md": self.bible, "ARCHITECTURE.md": compose_book(self.architecture),
                 "DEVELOPMENT.md": compose_book(self.handbook) if self.handbook else "", "DESIGN.md": self.design}
        return {name: text.encode("utf-8") for name, text in texts.items() if text}

    def reads(self, copies: Optional[Mapping[str, str]] = None) -> str:
        """For a seat with tools; ``copies`` maps the names of ``books`` to where a managed work engine reads them."""
        from ouroboros.context_layout import design_navigation
        from ouroboros.reference_books import BODY_MAP_READER, body_map

        copies, root = copies or {}, None if copies else self.root
        # the map's own line names ``read_file``, which a hosted session does not have: the words before it say where to read
        books = body_map(self.architecture, self.handbook)[0].text.replace(f"{BODY_MAP_READER}\n\n", "")

        def rows(sources: Iterable[BookSource]) -> str:
            return "".join(f"- {source.address(root, copies)}: {source.why}\n" for source in sources if not source.excerpt)

        start = rows(self.chosen)
        return ("## Governance pack (this plan touches Ouroboros's own body) — MANDATORY FULL READS\n\n"
                "You are a retrieving participant. Before judging, read each of these in full with your own tools. A packet "
                "participant receives them inline (same pack, same authority).\n\n"
                f"- `{copies.get('BIBLE.md') or self.root / 'BIBLE.md'}`: the constitution\n{rows(self.floor)}"
                + (f"\nThe parts this plan changes, as the books describe them today. Start here, and judge no part whose "
                   f"owning chapter you have not read:\n\n{start}" if start else "")
                + "".join(f"\n{gap}\n" for gap in self.gaps)
                + "\nThe map below says what every other chapter is about. Open those your judgment rests on, and name in "
                "your answer what you left unread. "
                + ("On this engine each book is one file, and a chapter begins at its title: "
                   + ", ".join(f"`{path}`" for path in copies.values()) + ". The other documents the map names are not here: "
                   "name the one you lack, and the author can attach it to the next ask."
                   if copies else f"Its paths lie under `{self.root}`, a listed name in place of `<name>`.")
                + f"\n\n{books}\n\n---\n\n"
                + design_navigation(self.design, source=copies.get("DESIGN.md", "docs/DESIGN.md") if copies
                                    else str(self.root / "docs/DESIGN.md"))
                + "\n\nRead relevant original DESIGN sections with your own tools.\n")

    def texts(self, room: Optional[int] = None, *, managed: bool = False) -> str:
        """For a seat that opens no file of the body: a packet seat, or (``managed``) a session whose copies are not placed.
        The chosen texts ride in their order as far as ``room`` characters hold them beside the rest (``None``: all). A
        chapter with no room gives its sections that name a declared file and is itself named as left out. What every
        plan carries comes first, so other declared files leave the longest cached prefix."""
        inline, left_out = [], []
        if room is not None:
            room -= len(self._texts(inline, list(self.chosen), managed))
        queue = list(self.chosen)
        while queue:
            source = queue.pop(0)
            size = len(source.carried())
            if room is None or size <= room:
                inline.append(source)
                room = None if room is None else room - size
            else:
                left_out += [source] if source in self.chosen else []  # its parts add no names: the room counts the chosen
                queue[:0] = source.parts
        return self._texts(inline, left_out, managed)

    def left_out(self, text: str) -> list:
        """The chosen sources that ``text`` (a rendering of ``texts``) does not carry, by address."""
        return [source.address() for source in self.chosen if source.carried() not in text]

    def _texts(self, inline: list, left_out: list, managed: bool) -> str:
        from ouroboros.context_layout import PACKET_INDEX, book_navigation, design_navigation

        carried = "".join(source.carried() for source in self.floor)
        lacking = [*([f"Left out of this packet for room: {'; '.join(source.address() for source in left_out)}."]
                     if left_out else []), *self.gaps]
        index = "\n\n".join([PACKET_INDEX, *(book_navigation(book, instructions=False, inline=carried)
                                             for book in (self.architecture, self.handbook) if book is not None)])
        return (f"## BIBLE.md (constitution — this plan touches Ouroboros's own body)\n\n{self.bible}\n\n---\n{carried}"
                f"## The reference books: what is where\n\n{index}\n\n---\n"
                # as in the packet of a change: no path it could open, the document named as its other addresses are
                + design_navigation(self.design, source="docs/DESIGN.md", disclosure="Navigation only.")
                + ("\n\nThe work engine cannot read the serving checkout. Use attached DESIGN sections and name any gaps.\n"
                   if managed else
                   "\n\nThis participant has no repository tools: relevant DESIGN text must be attached as evidence; "
                   "a heading map is not those excerpts.\n")
                + "\n---\n## What the books say about the files this plan declares\n\n"
                + "".join(f"{line}\n\n" for line in lacking)
                + "A chapter named above and not carried here was not delivered. When your judgment rests on one, leave that "
                "judgment open and name in your answer the chapter and its lines; the author can attach them to the next "
                "ask.\n\n---\n" + "".join(source.carried() for source in inline))


def body_governance(system_root: Any, read_text: Callable[[pathlib.Path, str], str],
                    affected_paths: Iterable[Any] = ()) -> BodyPack:
    """The pack of a body plan that declares ``affected_paths``. No BIBLE, or an Architecture that cannot be assembled, is
    a typed ``PlanPacketError``, never an empty pack; any other missing source is named in ``gaps``."""
    from ouroboros.code_intelligence_architecture import load_domain_manifest
    from ouroboros.reference_books import load_reference_book

    root, gaps, handbook, manifest = pathlib.Path(system_root), [], None, None
    bible = read_text(root, "BIBLE.md")
    if not bible:
        raise PlanPacketError("a body plan's pack requires BIBLE.md; none could be read")
    try:
        book = load_reference_book(root, "architecture")
    except (OSError, ValueError, KeyError) as exc:
        raise PlanPacketError(f"a body plan's pack requires ARCHITECTURE.md; its book could not be assembled ({exc})"
                              ) from exc
    if not book.legacy:
        try:
            handbook = load_reference_book(root, "development")
        except (OSError, ValueError, KeyError) as exc:
            gaps.append(f"The engineering handbook `docs/DEVELOPMENT.md` could not be assembled ({exc}).")
        try:
            manifest = load_domain_manifest(root)
        except (OSError, ValueError, KeyError) as exc:
            gaps.append(f"The table of owning chapters could not be read ({exc}), so only sections that name a declared "
                        "file were chosen.")
    floor, chosen, lacking = plan_sources(root, book, handbook, manifest, affected_paths)
    return BodyPack(root, bible, floor, chosen, (*gaps, *lacking), read_text(root, "docs/DESIGN.md") or None, book, handbook)
