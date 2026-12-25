"""The resident Body Map, the DESIGN slice and reference-book views.

Every mode (Max, Low, Nano) and every focus (roots, wakes, Presence, children, nannies, voice) carries one
resident Body Map rendered from the Architecture book's sources (``reference_books.body_map``): what each
part gives me, how I reach it, which limit changes a choice and where its manuals live. The manuals behind
it (the chapters of both books and the documents its Reference Atlas names) are read on demand; a task's own
direct requirement adds the whole Development handbook in any mode. ``book_navigation`` remains the
chapter-addressed view reviewers and plan seats use.

Source bytes belong to ReferenceBook; this module only renders the selected
view. Stable full prefixes contain no cwd, task identity or revision counters.
SYSTEM, BIBLE and the common identity/narrative core remain caller-owned.
"""

from __future__ import annotations

import pathlib
import posixpath
import re
from typing import Any, Collection, List, Mapping, Optional

from ouroboros.reference_books import ReferenceBook, overview_book

# Protected core: always rendered in full, in every context mode. Encoded as
# data so a drift-guard test can assert no future change demotes it. The marks I
# keep in view never become addresses (``memory_floor`` has no step for them);
# conversations are the memory view's, whose physical floor alone degrades them.
# The shared-understanding overview rides whole too: the owner chose on 20.10.2026
# that the window never shortens it (its headings are no substitute for it).
TIER0_ALWAYS_FULL = frozenset({
    "system",
    "bible",
    "identity",
    "scratchpad",
    "memory_marks",
    "shared_understanding",
})


# Resident where present; only the physical window may choose its outline: the knowledge
# indexes and, last, the hand-written registry (owner 2.11.2026: whole in every mode).
INDEX_STEPS = ("project_knowledge_index", "knowledge_index")
WHOLE_OR_OUTLINE_STEPS = (*INDEX_STEPS, "registry")
# The global shelf's navigation as an integrating view and a helper's start carry it: with the overview before it, the
# opening of the changing block every work of that kind repeats (``section_floor._system_blocks``).
GLOBAL_NAVIGATION = ("knowledge_index", "knowledge_outline")
TIER0_WHOLE_OR_OUTLINE = frozenset(WHOLE_OR_OUTLINE_STEPS)


def generate_doc_nav_map(text: str, *, title: str, rel_path: str, instructions: bool = True,
                         compact: bool = False) -> str:
    """Build a compact, fence-aware navigation map of a markdown doc.

    Lists every ``##`` through ``####`` heading with its inclusive line range
    so the agent knows what exists and where, and can pull the full section on demand via
    ``read_file(root="system_repo", path=rel_path, start_line=A, max_lines=N)``.
    A parent's range includes its complete descendant group, so parent and child
    ranges intentionally overlap. This is a lossless index
    (P1: no silent truncation) — the single canonical file on disk is unchanged.
    """
    entries = _nav_entries(text)
    out = [f"## {title} (navigation map)", ""]
    if instructions:
        out += [
            f"Full text is NOT inlined to keep the working context window fit. Read any "
            f"section on demand with `read_file(root=\"system_repo\", path=\"{rel_path}\", "
            f"start_line=A, max_lines=N)` (untruncated). Ranges are inclusive; a "
            f"parent includes its complete descendant group, and `max_lines=B-A+1` "
            f"for `lines A-B`. Sections:",
            "",
        ]
    if not entries:
        out.append("- (no `##`/`###`/`####` headings; "
                   + (f"read `{rel_path}` directly)" if instructions else f"source: `{rel_path}`)"))
    return "\n".join([*out, *_nav_lines(entries, compact=compact)])


def _nav_entries(text: str) -> List[tuple[int, str, int, int]]:
    """Each ``##``-``####`` heading outside code fences: ``(level, title, first line, last line)``, 1-based."""
    lines = text.splitlines()
    headings: List[tuple[int, str, int]] = []  # (level, title, 1-based line)
    in_fence = False
    for i, line in enumerate(lines, start=1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if line.startswith("## "):
            headings.append((2, line[3:].strip(), i))
        elif line.startswith("### "):
            headings.append((3, line[4:].strip(), i))
        elif line.startswith("#### "):
            headings.append((4, line[5:].strip(), i))
    return [(level, title, lineno, next((later - 1 for later_level, _title, later in headings[idx + 1:]
                                         if later_level <= level), len(lines)))
            for idx, (level, title, lineno) in enumerate(headings)]


def _nav_lines(entries: List[tuple[int, str, int, int]], *, compact: bool = False) -> List[str]:
    """``compact``: the packet notation ``first-last title`` (``PACKET_INDEX``); nesting is the ranges' own (a parent's
    range starts at its heading, before its children's, and contains them), so no indent repeats it."""
    if compact:
        return [f"{first}-{last} {title}" for _level, title, first, last in entries]
    return [f"{'  ' * (level - 2)}- {title} — lines {first}-{last}" for level, title, first, last in entries]


def design_section(text: str, title: str) -> Optional[tuple[str, int, int]]:
    """A DESIGN section and its inclusive lines: from its level-2 title (optional ``: `` subtitle) to the
    next level-1 or level-2 heading outside a fence. Subheadings stay whole. Readers see LF; a file digest
    still names its original bytes."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").splitlines(keepends=True)
    first, in_fence = None, False
    for number, line in enumerate(lines, start=1):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        elif in_fence:
            continue
        elif first is None and re.fullmatch(rf"## {re.escape(title)}(?:: .*)?", line.rstrip()):
            first = number
        elif first is not None and line.startswith(("# ", "## ")):
            return "".join(lines[first - 1:number - 1]).strip(), first, number - 1
    return None if first is None else ("".join(lines[first - 1:]).strip(), first, len(lines))


def design_bible_section(text: str) -> Optional[str]:
    """The one DESIGN slice an author, a session and a reviewer of an interface change each carry whole: the
    design bible section, its principles, seed table and recipes; ``None`` when the book has none."""
    found = design_section(text, "Design bible")
    return found[0] if found else None


# The first line of an installed book read for work whose own tree is not established as the body (Fable F3, RVD1 N2).
INSTALLED_DESIGN = ("These are the interface rules of Ouroboros itself, from its installed body; this work's own tree is "
                    "not established as that body.")


def design_bible_view(text: Optional[str], *, source: str, installed: bool = False) -> str:
    """An author's DESIGN: its design bible whole, the rest of the book by headings and ranges, the exact source.

    Only the file's bytes and its path shape it (no time, counter or service state), so the block it rides keeps its
    bytes through a return. A source that cannot be read, or a book without the section, keeps the navigation's own
    honest form (``design_navigation``). ``installed``: the book is the installed body's for work whose own tree is
    not established as that body (``author_design_source``), and its first line says whose interface it governs
    (``INSTALLED_DESIGN``), in every form."""
    whose = [INSTALLED_DESIGN, ""] if installed else []
    found = None if text is None else design_section(text, "Design bible")
    if found is None:
        navigation = design_navigation(text, source=source)
        return "\n".join([*whose, navigation if text is None else navigation
                          + " This source has no `## Design bible` section."])
    section, first, last = found
    rest = [(level, f"{title} (whole above)", first, last) if line == first else (level, title, line, end)
            for level, title, line, end in _nav_entries(text) if not first < line <= last]
    return "\n".join([*whose, section, "", "## DESIGN.md (navigation map)", "", *_nav_lines(rest), "",
                      f"Source: {source}. Use this exact source path when reading; relative paths may address a "
                      f"candidate. Ranges are inclusive. Inlined above: its design bible whole (lines {first}-{last}); "
                      "every other section by its heading and range only. Availability is not evidence of reading or "
                      "application. Select relevant original sections; a participant without source-reading tools "
                      "needs those excerpts in its packet."])


def design_navigation(text: str | None, *, source: str, disclosure: str = "", compact: bool = False) -> str:
    """Index DESIGN headings; a review supplies its actual inline coverage and its own reader guidance. ``compact``:
    the packet notation, whose convention the packet states once (``PACKET_INDEX``)."""
    locator = f"Source: {source}."
    if text is None:
        return f"## DESIGN.md source unavailable\n\n{locator} No DESIGN content or navigation delivered."
    if disclosure:
        locator += f"{'' if compact else ' Ranges are inclusive.'} {disclosure} Availability is not evidence of reading or application."
    else:
        locator += (" Use this exact source path when reading; relative paths may address a candidate. "
                    "Ranges are inclusive. Navigation only: DESIGN content is not inlined; "
                    "availability is not evidence of reading or application. Select relevant original sections; "
                    "a participant without source-reading tools needs those excerpts in its packet.")
    return (
        generate_doc_nav_map(text, title="DESIGN.md", rel_path="docs/DESIGN.md", instructions=False, compact=compact)
        + f"\n\n{locator}"
    )


def task_design_source(ctx: Any, task: Mapping[str, Any]) -> pathlib.Path | None:
    """Select the author's body source by the same identity as workspace/review tools.

    A default false self-body flag cannot hide a recognized body. Conversely an
    explicit true flag never turns a known foreign workspace into Ouroboros.
    Folderless self-body work can address system_repo without reclassifying scratch.
    """
    return _design_source(ctx, task)[0]


def _design_source(ctx: Any, task: Mapping[str, Any]) -> tuple[pathlib.Path | None, str]:
    """``task_design_source`` and the active root's body fact it read (``review_body_fact.BODY_*``)."""
    from ouroboros import body_candidate
    from ouroboros.context_input_selection import _explicit_self_body_docs_flag
    from ouroboros.review_body_fact import BODY_FALSE, BODY_TRUE, BODY_UNKNOWN, body_fact
    from ouroboros.tool_access_roots import folderless_scratch_dir
    from ouroboros.tools.tool_resolution import active_repo_dir_for, system_repo_dir_for
    from ouroboros.workspace_copies import copy_binding, same_directory

    system = system_repo_dir_for(ctx)
    try:
        active = active_repo_dir_for(ctx)
    except ValueError:
        return (system if _explicit_self_body_docs_flag(dict(task)) is True else None), BODY_UNKNOWN
    binding = copy_binding(task) or copy_binding(ctx)
    if binding and binding.get("source_is_system_repo") is not False and any(
            same_directory(parent, binding.get("execution_root")) for parent in (active, *active.parents)):
        return pathlib.Path(binding["execution_root"]), BODY_TRUE
    # A false copy flag means a separate Git directory, not necessarily a foreign
    # project: body_fact also recognizes the configured upstream/fork chain.
    folderless = folderless_scratch_dir(ctx, create=False) is not None
    if body_candidate.is_bound(ctx) and folderless:
        # Explicit preparation/restoration selects the body while scratch stays
        # the default cwd. A foreign workspace/room still follows its own identity.
        return pathlib.Path(body_candidate.descriptor(ctx)["path"]), BODY_TRUE
    fact = body_fact(active, system_repo=system,
                     data_dir=getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None))
    if fact.body == BODY_TRUE:
        if fact.how == "dir":
            return system, BODY_TRUE
        # Read-only investigators may start below a body's Git worktree root.
        # Identity is already established; Git metadata locates its document.
        return next((parent for parent in (active, *active.parents)
                     if (parent / ".git").exists()), active), BODY_TRUE
    if fact.body == BODY_FALSE:
        return None, BODY_FALSE
    if _explicit_self_body_docs_flag(dict(task)) is True and folderless:
        return system, fact.body
    return None, fact.body


def author_design_source(ctx: Any, task: Mapping[str, Any]) -> tuple[pathlib.Path | None, bool]:
    """Whose DESIGN an author's own context carries, and whether it is the installed body's for a tree not
    established as that body (owner 21.11.2026 item 97; 30.11.2026 2A).

    The recognized body's book first (``task_design_source``). Otherwise the installed one, never an unadopted
    candidate the context is bound to (``body_candidate.serving_repo_dir_for``): for work the task itself declares
    Ouroboros's (``context_requires_self_body_docs`` true, from any folder), and for folderless work whose body is
    not proven foreign (Main or a project room without a folder). An explicit external folder not established as
    Ouroboros's body does not preload DESIGN; the resident Body Map points there when working on Ouroboros's own UI
    or host-styled widgets.
    """
    from ouroboros.body_candidate import serving_repo_dir_for
    from ouroboros.context_input_selection import _explicit_self_body_docs_flag
    from ouroboros.review_body_fact import BODY_FALSE, BODY_TRUE
    from ouroboros.tool_access_roots import folderless_scratch_dir
    from ouroboros.workspace_copies import copy_binding

    root, body = _design_source(ctx, task)
    if body == BODY_TRUE:
        return root, False
    if _explicit_self_body_docs_flag(dict(task)) is True or (
        body != BODY_FALSE and (
            folderless_scratch_dir(ctx, create=False) is not None
            or bool(copy_binding(task) or copy_binding(ctx))
        )
    ):
        return serving_repo_dir_for(ctx), True
    return None, False


def read_design_source(path: pathlib.Path) -> tuple[bytes, str] | None:
    """One scoped read supplies both the UTF-8 view and the original bytes a session binds by digest."""
    from subprocess import TimeoutExpired

    from ouroboros import work_domain
    from ouroboros.workspace_executor_paths import ManagedPathRefused

    try:
        raw = work_domain.read_bytes(path)
        return raw, raw.decode("utf-8")
    except (OSError, UnicodeError, work_domain.WorkDomainRefused, ManagedPathRefused, TimeoutExpired):
        return None


def task_design_navigation(ctx: Any, task: Mapping[str, Any]) -> str:
    """Capture once before context fitting; the task-specific root stays out of A'.

    The author's view is a host section whose operative form is the book's navigation. Its whole excerpt stays
    while the request can hold it beside my shortest tellings and, on an owned local Nano text start, its reserves."""
    root, installed = author_design_source(ctx, task)
    if root is None:
        return ""
    path = root / "docs/DESIGN.md"
    _, text = read_design_source(path) or (None, None)
    source = f"`{path}`"
    view = design_bible_view(text, source=source, installed=installed)
    if text is None or design_bible_section(text) is None:
        return view  # no section, nothing shorter to yield to
    from ouroboros.section_floor import HostSection  # section_floor reads TIER0_ALWAYS_FULL from here

    navigation = "\n\n".join([*([INSTALLED_DESIGN] if installed else []), design_navigation(text, source=source)])
    return HostSection("design_bible", view, navigation)


def book_navigation(book: ReferenceBook, *, instructions: bool = True, inline: str = "",
                    lines_of: Collection[str] | None = None) -> str:
    """The compact, CHAPTER-ADDRESSED view of one reference book.

    The authored introductions are the overview (there is no second editable
    summary corpus), and beside each one sits that chapter's own heading index
    with line ranges into the PHYSICAL chapter file. A composed-book line
    number is never a `read_file` locator: the composition exists only in the
    prompt, so an offset taken from it would address the wrong bytes of the
    entrypoint. Each fact is written once, for every reader (``_book_index``); ``instructions`` tells one who can open
    files, whose view keeps the Reference Atlas, from one who cannot. A book whose Chapters list carries prose keeps
    the longer overview (`overview_book`), which keeps that prose.

    The one place a source's SHAPE still decides anything: an exact historical
    revision is one physical file, and the single-source mapper is the right
    map for it. That is a fact about the revision, not a migration switch —
    callers declare the VIEW they want and both shapes answer.

    ``lines_of``, for a reader who can neither open a file nor ask for lines (a change's packet): only the chapters
    at these paths keep their introduction and their headings with ranges: those the change touches, where the ranges
    place a hunk of the diff, and those whose introduction names a touched file, which is sent nowhere else. Any other
    chapter is one line, its title and file: more about a text he cannot open would only take room from the changed
    files, and more of it with every longer book. ``None`` keeps every range: a plan's participant without tools names
    the lines he lacks, and the author attaches them.
    """
    if book.legacy:
        return generate_doc_nav_map(
            book.entrypoint.text,
            title=pathlib.PurePosixPath(book.entrypoint.source_path).name,
            rel_path=book.entrypoint.source_path,
            instructions=instructions,
        )
    if _plain_contents(book):
        return _book_index(book, inline=inline, lines_of=None if instructions else lines_of, atlas=instructions)
    return overview_book(
        book,
        lambda chapter: generate_doc_nav_map(
            chapter.text,
            title=chapter.headings[0].title if chapter.headings else chapter.source_path,
            rel_path=chapter.source_path,
            instructions=False,
        ),
        instructions=instructions,
    ).text


# The notation of ``_book_index``, stated once beside the indexes.
PACKET_INDEX = ("Indexes: `first-last title` per heading, inclusive lines of the file above; a heading within another's "
                "range is its subheading. An introduction inlined above is not repeated.")
# The index of a change's or a skill's packet (``book_navigation``, ``lines_of``): one string, sent and bound whole.
PACKET_CHANGE_INDEX = f"{PACKET_INDEX} A chapter named without an index is not changed by what you review."
PACKET_CHAPTER_DIR = "Chapters in `{folder}/`:"
CHAPTER_FILES = "Chapters, each with its file:"  # in its place for a reader who opens them and gets whole paths
PACKET_ATLAS = "Reference Atlas: not delivered in this packet; a seat without tools opens none of its documents."


def _contents(book: ReferenceBook) -> tuple:
    """The entrypoint's Chapters list span and its link labels (the membership loader proved them one per chapter)."""
    entry = book.entrypoint
    section = next(h for h in entry.headings if h.level == 2 and h.title == "Chapters")
    listed = next(s for s in entry.lists if section.span.end_byte <= s.start_byte < section.section.end_byte)
    items = [s for s in entry.list_items if listed.start_byte <= s.start_byte < listed.end_byte]
    links = [link for link in entry.links if listed.start_byte <= link.span.start_byte < listed.end_byte]
    return listed, items, links


def _plain_contents(book: ReferenceBook) -> bool:
    """Every Chapters item is its link alone; an item that also carries prose keeps the overview form, which keeps it."""
    listed, items, links = _contents(book)
    return len(items) == len(links) and all(
        book.entrypoint.text_at(item).strip().lstrip("-*+ ").strip() == book.entrypoint.text_at(link.span).strip()
        for item, link in zip(items, links))


def _book_index(book: ReferenceBook, *, inline: str = "", lines_of: Collection[str] | None = None, atlas: bool = False) -> str:
    """The index a reviewer gets: the same facts as the overview, each written once.

    The overview repeats each chapter's title and address (the contents list, the chapter heading, its source
    line, its map's heading) and spells the range convention on every heading. Here the contents list gives way
    to one line per chapter (title, the list's own wording where it differs, physical path); the entrypoint's
    other text, each authored introduction and every heading with its range stay verbatim, in the notation
    ``PACKET_INDEX`` states once for the brief. A chapter outside ``lines_of`` keeps that first line alone
    (``book_navigation``). An introduction is skipped only when ``inline`` (the text the same
    brief already carries: a chapter inlined whole, a selected opening) holds it verbatim, so it is sent once.
    Without ``atlas`` the entrypoint's Reference Atlas is one line (``PACKET_ATLAS``): the resident Body Map carries
    it for a mind that can open its documents, and a reader without tools can open none."""
    from ouroboros.reference_books import BODY_MAP_ATLAS, _preamble

    entry = book.entrypoint
    listed, _items, links = _contents(book)
    cuts = [(listed.start_byte, listed.end_byte, b""),
            *((h.span.start_byte, h.section.end_byte, PACKET_ATLAS.encode() + b"\n")
              for h in entry.headings if h.level == 2 and h.title == BODY_MAP_ATLAS and not atlas)]
    raw = entry.raw
    for first, last, said in sorted(cuts, reverse=True):
        raw = raw[:first] + said + raw[last:]
    rows = [raw.decode("utf-8").rstrip()]
    folders = {posixpath.dirname(chapter.source_path) for chapter in book.chapters}
    folder = folders.pop() if len(folders) == 1 and not atlas else ""  # stated once; who opens a file gets its whole path
    rows.append(PACKET_CHAPTER_DIR.format(folder=folder) if folder else f"\n{CHAPTER_FILES}")
    for chapter, link in zip(book.chapters, links):
        title = chapter.headings[0].title
        listed_as = "" if link.label == title else f" (listed as {link.label})"
        address = chapter.source_path[len(folder) + 1:] if folder else chapter.source_path
        rows.append(f"{title}{listed_as}: {address}")
        if lines_of is None or chapter.source_path in lines_of:
            opening = chapter.text_at(_preamble(chapter)).strip()
            rows += [] if opening in inline else [opening]  # the packet already carries it (a whole or selected unit)
            rows += (_nav_lines(_nav_entries(chapter.text), compact=True)
                     or [f"1-{len(chapter.text.splitlines())} (no headings)"])  # a list of files says that it is long
    return "\n".join(rows)


BODY_MAP_SOURCE = "read_file(root='system_repo', path={path!r})"  # the pointers' own notation (``section_floor._reader``)


def body_map_section(body_map: str, parts: str = "", *, steppable: bool) -> str:
    """The resident Body Map as the governance block carries it (BIBLE P1).

    The owner's Max holds it whole: there it is a plain part with nothing shorter to take. A frame the window
    lowered, and the owner's own Low or Nano, carry the same bytes as a host section whose operative view is the
    Map's parts and addresses, taken before any memory item of that frame would go below a telling
    (``memory_floor.BOOK_MAPS``) and never while none would. Without ``parts`` (a legacy single-file revision)
    there is no shorter form. A Map that names its reader carries its own source too (the Architecture
    entrypoint, from which it is rendered): where an actor cannot read a retained text back, the parts point there.
    """
    from ouroboros.reference_books import BODY_MAP_READER, BOOK_ENTRYPOINTS
    from ouroboros.section_floor import HostSection, report_text  # section_floor reads TIER0_ALWAYS_FULL from here

    if not body_map.strip():
        return ""
    if steppable and parts.strip():
        return HostSection("body_map", body_map, parts, BODY_MAP_SOURCE.format(
            path=BOOK_ENTRYPOINTS["architecture"]) if BODY_MAP_READER in body_map else "")
    return report_text(body_map, "body_map")


def whole_development_book(text: str) -> str:
    """The composed handbook as its own context block: entrypoint and every chapter."""
    from ouroboros.section_floor import report_text

    return report_text("## DEVELOPMENT.md\n\n" + text, "development")


def reference_doc_sections(
    *,
    context_mode: str,
    body_map: str,
    body_map_parts: str = "",
    development_text: str = "",
    required_book: bool = False,
) -> tuple[List[str], str]:
    """The common reference sections and the separate handbook block.

    Every mode and focus carries the one resident Body Map; no mode or binding preloads a manual behind it. A
    task's own direct requirement (``required_book``) adds the whole Development handbook as its own block in
    any mode, so every other task keeps one shared prefix. Where no Map could be rendered the addresses of the
    two books stand in its place beside the capture's own disclosure of the gap.
    """
    section = body_map_section(body_map, body_map_parts, steppable=context_mode != "max")
    parts: List[str] = [section] if section else [
        "## Reference docs available on demand\n\n"
        "Not inlined in the working context: `docs/ARCHITECTURE.md`, `docs/DEVELOPMENT.md`, `README.md`, "
        "`docs/CHECKLISTS.md`. Read them in full (untruncated) with "
        "`read_file(root=\"system_repo\", path=...)` when relevant."]
    development = whole_development_book(development_text) if required_book and development_text.strip() else ""
    return parts, development
