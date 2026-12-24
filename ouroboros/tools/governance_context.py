"""The ONE decision about which governance documents a reviewer receives in full.

Owner decision (2026-09-17, batch 2 question 1 = A): every review surface —
triad, scope, advisory, deep self-review — asks this module which rules it must
carry inline and which it reaches through a navigation map. Three tiers:

1. **Rules, always inline.** The surface's applicable ``docs/CHECKLISTS.md``
   section (supplied by the caller, which owns its own section name), the
   shared section every reviewer of this repository's code applies
   (:data:`SHARED_CHECKLIST_SECTION`, loaded here), ``BIBLE.md`` whole,
   ``docs/CHECKLISTS_ARCHIVE.md`` whole and the installed key-invariants chapter
   (:data:`BODY_INVARIANTS_CHAPTER`) whole, for packet and retrieving rows alike,
   so a proposal is judged by the installed text even where it edits that chapter.
   This tier is byte-stable across commits, so the caller puts it in its
   cache-marked prefix.
2. **Rules by change class, within a budget share.** ``docs/DESIGN.md`` when the
   change touches ``web/`` (its design bible alone when the whole book does not fit
   the share), its design bible alone for changed words elsewhere, and its numbered
   principles alone where the share cannot hold the whole bible. Body packets with frozen frames also
   fit the whole screen-building section, since a packet seat cannot open its source while judging pixels;
   the review-and-commit protocol chapter always; and
   every DEVELOPMENT chapter whose text mentions a touched file NAME. Bounded by
   :data:`~ouroboros.runtime_limits.REVIEW_GOVERNANCE_INLINE_SHARE` of the
   reviewer's usable window, largest-relevance-first. Whenever DESIGN is not
   inlined, every body reviewer receives its generated heading map.
3. **Map, never whole.** ``docs/ARCHITECTURE.md`` arrives as book navigation for
   every delivery. A PACKET reviewer (a row with no tools of its own)
   additionally receives, from the same budget, the top-level sections and the
   opening blocks (text before a chapter's first subheading; of a code listing,
   only its lines) whose text mentions a touched file name; a RETRIEVING row gets
   the navigation and reads what it needs with its own ``read_file``.

Every document that is not inlined is NAMED in the returned manifest and in the
navigation text, never silently dropped (BIBLE P1), and the manifest is the
disclosure record the durable review evidence carries.

The budget share of tiers 2 and 3 is a first selection, not the last word: a
packet's own size settles it once its fit ladder has chosen a rendering
(:func:`settled_by_fit`), carrying what the share left out where the packet
holds it and giving the share's units up, in its order, before a review is
refused. A unit the share does not inline rides in its document's full file
while the packet carries that file with the installed text; a differing,
withheld or dropped file leaves it out, returned and named like any other
matched unit (``GovernanceContext.without_full_files``).

The tiers above are the **body layer**: they govern a change to Ouroboros's own
body. A change review of another repository runs the **core layer**
(``layer="core"``; `review_body_fact.layer_for` decides): tier 1 is the
supplied universal checklist alone, the body's constitution, handbook, design
system, architecture map and standing disclosures are recorded
``not_applicable`` (named, never silently dropped), and the navigation indexes
the SUBJECT's own documents (``subject_root``) plus its required-source
manifest. The shared-contract section is a rule of this repository's CODE and
travels with the body layer only.

A skill payload runs the **skill layer** (``layer="skill"``, owner 21.10 1A/F1):
tier 1 inline is the Skill Review Checklist section the surface supplies plus
BIBLE whole; tier 2 is required of every skill reviewer — the three architecture
chapters that bind what a skill may touch and the module-size handbook chapter —
plus, by the manifest's own facts (``manifest_facts``: ``type`` and what it
declares), the PluginAPI contract and the extension UI validator; tier 3 is both
books' navigation and the CREATING_SKILLS heading map. A packet seat receives
tiers 1–2 inline and tier 3 as the index of what was NOT delivered; a retrieving
seat receives tier 1 inline, tier 2 as required rows ("one read away") and tier
3 as navigation. Selecting a contract by a manifest fact is context assembly,
never a gate: nothing the reviewer decides depends on the match.

Choosing which reference chapter to inline from an exact file-name mention is
context ASSEMBLY, not behaviour selection: no verdict, routing decision or
reviewer judgment depends on the match, and the reviewer may read anything else
it wants. No LLM call; one tree plus one touched-path list gives one result.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from ouroboros.runtime_limits import REVIEW_GOVERNANCE_INLINE_SHARE
from ouroboros.utils import estimate_tokens

BIBLE_PATH = "BIBLE.md"
CHECKLISTS_PATH = "docs/CHECKLISTS.md"
# One home in CHECKLISTS for a rule the triad, scope, advisory and deep review
# all apply whatever their own section; plan and skill review never receive it.
SHARED_CHECKLIST_SECTION = "Shared Contract Ownership"
CHECKLISTS_ARCHIVE_PATH = "docs/CHECKLISTS_ARCHIVE.md"
DESIGN_PATH = "docs/DESIGN.md"
_DESIGN_BIBLE_PATH = f"{DESIGN_PATH}#Design bible"
_DESIGN_PRINCIPLES_PATH = f"{_DESIGN_BIBLE_PATH} principles"
_SCREEN_TITLE = "How to build a screen"
_DESIGN_SCREEN_PATH = f"{DESIGN_PATH}#{_SCREEN_TITLE}"
_DESIGN_SCREEN_GAP = f"`{_DESIGN_SCREEN_PATH}` is unavailable; leave judgments requiring it open."
_DESIGN_REVIEW_MAP = {
    DESIGN_PATH: "Navigation only: no DESIGN rules are inlined as governance.",
    _DESIGN_BIBLE_PATH: "Inlined above: the whole design bible section; the rest is indexed only.",
    _DESIGN_PRINCIPLES_PATH: "Inlined above: the design bible's opening and numbered principles only.",
}
DEVELOPMENT_BOOK_ID = "development"
ARCHITECTURE_BOOK_ID = "architecture"
# Always relevant: it is the protocol the reviewer is executing right now.
REVIEW_PROTOCOL_CHAPTER = "docs/development/05-review-and-commit-protocol.md"
# The body's cross-cutting invariants: one numbered list before the chapter's first subheading, so a section
# selector never reaches it. Every body reviewer gets the installed chapter whole in tier 1, as it gets BIBLE.
BODY_INVARIANTS_CHAPTER = "docs/architecture/10-key-invariants.md"
# The body navigation's line when it could not be read (review-contract words, ``navigation_material``).
_INVARIANTS_UNAVAILABLE = (f"`{BODY_INVARIANTS_CHAPTER}` (the body's cross-cutting invariants) is UNAVAILABLE at this "
                           "governance root and was not delivered; state the uncertainty that leaves.")

PACKET_DELIVERY = "packet"
RETRIEVING_DELIVERY = "retrieving"
_CARRIED_REASON = "carried by this surface's own delivery"

CORE_LAYER = "core"
BODY_LAYER = "body"
SKILL_LAYER = "skill"
GOVERNANCE_LAYERS = (CORE_LAYER, BODY_LAYER, SKILL_LAYER)
# The skill layer's tier 2 (owner 21.10 F1): read in full by every skill reviewer.
SKILL_REQUIRED_CHAPTERS = (
    BODY_INVARIANTS_CHAPTER,
    "docs/architecture/12-host-service-companions-and-chat-ids.md",
    "docs/architecture/13-external-skills-layer.md",
    "docs/development/03-module-size-and-complexity.md",
)
SKILL_PLUGIN_API_PATH = "ouroboros/contracts/plugin_api.py"
SKILL_UI_VALIDATION_PATH = "ouroboros/extension_ui_validation.py"
CREATING_SKILLS_PATH = "docs/CREATING_SKILLS.md"
# Manifest facts that make a host contract a required read: the PluginAPI contract for an
# extension or any manifest that declares a host-mediated capability; the UI validator for
# an extension (widgets may be registered dynamically from plugin.py) or a declared UI surface.
SKILL_PLUGIN_API_FACTS = ("env_from_settings", "permissions", "subscribe_events", "companion_processes",
                         "scheduled_tasks", "plugin_api")
SKILL_UI_FACTS = ("ui_tab", "contributes", "page_module")
# What a seat is told about the governance it was given and owes, by layer and delivery ("every" reaches both):
# operative words of the review contract (``commit_gate.commit_review_contract_fingerprint``), never the
# documents they name. Each layer's navigation below is rendered from its own entry.
NAVIGATION_WORDS = {
    CORE_LAYER: {
        # (heading, rule set with a supplied section, rule set without one, what the subject is and is not)
        "every": (
            "## Governance navigation (core layer)",
            "The checklist section inlined above is the whole rule set for this review",
            f"NO section of `{CHECKLISTS_PATH}` is inlined for this review (this surface supplies none); the "
            "universal change-review rules are the whole rule set",
            ": the subject is not the Ouroboros body, so Ouroboros's constitution, engineering handbook, design "
            "system, architecture map and standing disclosures do not govern it and are not delivered. The "
            "subject's own documents are evidence of what it promises, not law: use them to judge behavioural "
            "documentation, public contracts and release metadata."),
        PACKET_DELIVERY: (" This row has no repository tools: the documents named below were NOT delivered; state "
                          "any resulting uncertainty rather than claim to have read them.",),
        RETRIEVING_DELIVERY: (" Everything named below is complete on disk in the subject repository; read any "
                              "range you need with your own tools.",),
    },
    BODY_LAYER: {
        PACKET_DELIVERY: (
            "## Governance navigation (index of sources not inlined)",
            "This packet delivers the supplied rules and selected sections as governance evidence. This row has no "
            "repository tools: indexed-only ranges were NOT delivered as governance. State any remaining uncertainty."),
        RETRIEVING_DELIVERY: (
            "## Governance navigation (read on demand)",
            "The rules above are the ones this change activates. Available sources below remain complete on disk "
            "and untruncated; missing sources are named. Read any range with `read_file(root=\"system_repo\", "
            "path=..., start_line=A, max_lines=N)`. Ranges are inclusive and a parent heading includes its "
            "descendant group. A document named here and not inlined was NOT dropped — it is one read away, and "
            "the review's governance manifest records the disposition of each one."),
    },
    SKILL_LAYER: {
        PACKET_DELIVERY: (
            "## Governance navigation (index of sources not inlined)",
            "The checklist section, BIBLE.md and the host contracts inlined above are the governance evidence "
            "this packet delivers. This row has no repository tools: the maps below identify sources that were "
            "NOT delivered, not additional evidence. State any resulting uncertainty; do not claim to have read "
            "the named sources."),
        RETRIEVING_DELIVERY: (
            "## Governance navigation (read on demand)",
            "The checklist section and BIBLE.md are inlined above. The sources named REQUIRED in your manifest "
            "({required}) bind what a skill may touch: read each in full with `read_file(root=\"system_repo\", "
            "path=..., start_line=A, max_lines=N)` before you judge. Everything else below is one read away, "
            "complete on disk and untruncated; a document named here and not inlined was NOT dropped, and the "
            "review's governance manifest records the disposition of each one."),
    },
}
# A body document in a core-layer manifest: named, not delivered, by rule.
NOT_APPLICABLE_DISPOSITION = "not_applicable"
_CORE_NOT_APPLICABLE = "core layer: governs Ouroboros's own body, not this subject"
# Bounds of the core layer's index of the subject's own documents (root
# Markdown files and docs/**): listed by name and size, the first few mapped.
SUBJECT_DOCS_MAX_LISTED = 24
SUBJECT_DOCS_MAX_MAPPED = 6
SUBJECT_DOC_MAP_MAX_BYTES = 120_000


@dataclass(frozen=True)
class GovernanceContext:
    """What one reviewer receives, and the record of what it did not receive.

    ``stable_inline``/``selected_inline`` render the same sections for the
    caller's two prompt regions: tier 1 belongs in the cache-marked prefix, tier
    2/3 in the change-relative tail. ``inline_whole_documents`` maps a path to
    the exact text inlined here, so a caller that also packs touched files
    suppresses the duplicate instead of sending one document twice."""

    inline_sections: list = field(default_factory=list)   # [(title, text)] in prompt order
    navigation: str = ""
    manifest: list = field(default_factory=list)          # [{path, tier, disposition, chars, reason}]
    tokens_estimate: int = 0
    stable_inline: str = ""
    selected_inline: str = ""
    inline_whole_documents: dict = field(default_factory=dict)
    # A packet whose selection skipped chapter openings already resident in its navigation keeps, as ``fallback``,
    # the selection that re-sends them instead (smaller where that skip admitted larger sections): the fit ladder's
    # last step before refusing, so a packet sendable before the skip stays sendable.
    fallback: Any = None
    layer: str = BODY_LAYER
    # The inline share is provisional: the packet's own size has the last word (``settled_by_fit``). Each list is
    # ``[(manifest path, estimated tokens)]`` in the order the matched units were considered: those the share
    # admitted, and those not in the packet. ``resettle`` renders this context again with some decisions
    # overruled (``{path: True}`` carried, ``{path: False}`` left out).
    share_admitted: list = field(default_factory=list)
    left_out: list = field(default_factory=list)
    resettle: Any = field(default=None, compare=False, repr=False)
    # A matched unit the share does not inline whose document the packet's touched-file pack carries whole with the
    # installed text rides in that file, neither named nor carried twice. ``without_full_files`` renders this selection
    # for the packet that has dropped the files (the fit ladder's fit note): every such unit is then left out like any
    # other, returned by ``settled_by_fit`` in the same order or named. None when the pack holds no matched unit's
    # document.
    without_full_files: Any = field(default=None, compare=False, repr=False)


def _normalize(path: Any) -> str:
    return str(path or "").replace("\\", "/").lstrip("./")


def _touched_names(touched_paths: Optional[Iterable[Any]]) -> tuple[tuple[re.Pattern, ...], ...]:
    """One group per touched file: its repo-relative path, its basename and a Python module's member as the books write
    it, each compiled once as a token matcher (a broad change matches hundreds of names against every candidate text).

    Directory prefixes are deliberately absent — ``web/`` or ``ouroboros/``
    would match nearly every chapter and so select nothing."""
    groups: list[tuple[str, ...]] = []
    seen: set[str] = set()
    for raw in touched_paths or ():
        rel = _normalize(raw)
        if not rel or rel.endswith("/") or rel in seen:
            continue
        seen.add(rel)
        base = rel.rsplit("/", 1)[-1]
        stem, _dot, suffix = base.rpartition(".")  # a stem of one word is a common word: ``owner_hurry.gate``, never ``loop.x``
        member = [rf"{re.escape(stem)}\.(?!py\b)[A-Za-z_]\w*"] if suffix == "py" and "_" in stem.strip("_") else []
        groups.append(tuple(re.compile(rf"(?<![A-Za-z0-9_-])(?:{name})(?![A-Za-z0-9_-])")
                            for name in (*dict.fromkeys((re.escape(rel), re.escape(base))), *member)))
    return tuple(groups)


def _mentions(text: str, groups: Iterable[tuple[re.Pattern, ...]]) -> tuple[int, int]:
    """``(touched files mentioned, mentions)`` of those files in ``text``.

    A name matches only as its own token: ``git.py`` inside ``review_git.py`` is
    not a mention, while ``ouroboros/git.py`` is one (a path separator may
    precede a basename). The largest per-spelling count wins, so a full path
    beside its own basename is one mention, not two."""
    files = mentions = 0
    for group in groups:
        found = max(len(pattern.findall(text)) for pattern in group)
        if found:
            files += 1
            mentions += found
    return files, mentions


def _carried_reasons(already_inline: Any) -> dict:
    """``{path: reason}`` for the documents the CALLER's delivery already carries.

    A plain iterable of paths takes the default wording; a mapping lets the
    caller state the existing inline location, such as a constitutional head.
    A pointer or an instruction to read later is not inline delivery."""
    if isinstance(already_inline, Mapping):
        return {_normalize(path): str(reason or _CARRIED_REASON) or _CARRIED_REASON
                for path, reason in already_inline.items()}
    return {_normalize(path): _CARRIED_REASON for path in already_inline or ()}


def _design_excerpts(design_text: str, chapter_text: dict) -> tuple[Optional[str], Optional[str]]:
    from ouroboros.context_layout import design_bible_section

    bible = design_bible_section(design_text)
    if not bible:
        return None, None
    chapter_text[_DESIGN_BIBLE_PATH] = bible
    # The whole excerpt or its opening and all numbered principles, never an arbitrary text cut.
    listed = re.search(r"(?ms)\A.*?^1\. .*?(?=^(?!\d+\. )\S|\Z)", bible)
    principles = None
    if listed and listed[0].strip() != bible:
        last = re.findall(r"(?m)^(\d+)\. ", listed[0])[-1]
        principles = f"{_DESIGN_BIBLE_PATH} (excerpt: principles 1–{last} only)"
        chapter_text[_DESIGN_PRINCIPLES_PATH] = listed[0].strip()
    return f"{_DESIGN_BIBLE_PATH} (excerpt: the whole section)", principles


def _row(path: str, tier: int, disposition: str, chars: int, reason: str) -> dict:
    return {"path": path, "tier": tier, "disposition": disposition,
            "chars": int(chars), "reason": reason}


def _render(title: str, text: str) -> str:
    return f"## {title}\n\n{text}"


def _join(parts: Iterable[str]) -> str:
    return "\n\n".join(part for part in parts if str(part or "").strip())


def _load_book(repo_dir: Path, book_id: str):
    """``(book, "")`` or ``(None, reason)`` — an unreadable book is disclosed,
    never rendered as a delivered one."""
    from ouroboros.reference_books import load_reference_book

    try:
        return load_reference_book(repo_dir, book_id), ""
    except (OSError, ValueError, KeyError) as exc:
        return None, f"{type(exc).__name__}: {exc}"


def _book_sources(book) -> tuple:
    """A chaptered book's chapters; a legacy revision has none to select from."""
    return () if book is None or book.legacy else tuple(book.chapters)


def _sections(source) -> list:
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


def _opening_units(source) -> list:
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


def _book_units(chapters, names, *, resident_selectable: bool) -> tuple[list, bool]:
    """The matched units of a book in the order the share considers them, ``(order, "<chapter>#<title>", text, reason)``:
    the smallest headed sections and the opening blocks whose text names a touched file, each section after the words
    that open the sections it stands in, because a part of a rule is read with what introduces it. A listing (the module
    directory) gives only its lines that name one, and comes after the authored prose: by count alone its lines would
    displace the sections that explain those files. An opening the packet navigation carries anyway (the chapter's
    preamble) is skipped unless ``resident_selectable``; the flag returned says a skipped one named a touched file."""
    from ouroboros.reference_books import _preamble

    any_name = re.compile("|".join(pattern.pattern for group in names for pattern in group))
    units, skipped_resident = [], False
    for chapter in chapters if names else ():
        if chapter.source_path == BODY_INVARIANTS_CHAPTER:  # tier 1, whole
            continue
        sections = {start: (title, text, above) for start, title, text, above in _sections(chapter)}
        found = [(start, f"opening block {number}", text, is_code, ())
                 for number, (start, text, is_code) in enumerate(_opening_units(chapter), 1)]
        found += [(start, title, text, False, above) for start, (title, text, above) in sections.items()]
        resident = chapter.text_at(_preamble(chapter)).strip()
        matched: dict = {}  # start: [is_listing, rank, title, text, reason]
        for start, title, body, is_code, above in found:
            if not is_code and body.strip() == resident and not resident_selectable:
                skipped_resident = skipped_resident or bool(_mentions(body, names)[0])
                continue
            if is_code:
                body = "\n".join(line for line in body.splitlines() if any_name.search(line))
                title += " (excerpt: its lines naming a touched file)"
            files, mentions = _mentions(body, names)
            if files:
                rank = -files * 1000 - mentions
                own = [is_code, rank, title, body, f"mentions {files} touched file(s), {mentions} time(s)"]
                matched[start] = own if start not in matched else [is_code, min(rank, matched[start][1]), *own[2:]]
                for up in above:  # not yet read: a parent stands before its parts
                    matched.setdefault(up, [False, rank, *sections[up][:2], "opens the section a matched one stands in"])
                    matched[up][1] = min(matched[up][1], rank)
        units += [((listing, rank, chapter.source_path, start), f"{chapter.source_path}#{title}", text, reason)
                  for start, (listing, rank, title, text, reason) in matched.items()]
    return sorted(units), skipped_resident


def _book_navigation(repo_dir: Path, book_id: str, book, load_doc, *, instructions: bool = True,
                     inline: str = "") -> str:
    from ouroboros.context_layout import book_navigation, generate_doc_nav_map
    from ouroboros.reference_books import BOOK_ENTRYPOINTS

    entrypoint = BOOK_ENTRYPOINTS[book_id]
    if book is not None:
        return book_navigation(book, instructions=instructions, inline=inline)
    # No book: map whatever the entrypoint reader returns, so the document stays
    # named and addressable even when its membership cannot be assembled.
    text = load_doc(repo_dir, entrypoint, on_missing="explicit")
    return generate_doc_nav_map(
        text, title=entrypoint.rsplit("/", 1)[-1], rel_path=entrypoint, instructions=instructions,
        compact=not instructions)


def _subject_documents(subject_root: Path) -> list:
    """The subject's own Markdown documents: root files (README, CONTRIBUTING
    first), then ``docs/**``. Two bounded roots, never the whole tree."""
    def _rank(path: Path):
        name = path.name.lower()
        return (0 if name.startswith("readme") else 1 if name.startswith("contributing") else 2, name)

    try:
        root_docs = sorted((p for p in subject_root.glob("*.md") if p.is_file()), key=_rank)
        docs_dir = subject_root / "docs"
        nested = sorted(p for p in docs_dir.rglob("*.md") if p.is_file()) if docs_dir.is_dir() else []
    except OSError:
        return []
    return root_docs + nested


# The core layer's frame of the subject's own documents (the documents and their maps are data).
_SUBJECT_DOCS = {
    "unsupplied": ("### Subject documents\n\nNo subject root was supplied: the subject's own documents were not "
                   "indexed for this review"),
    PACKET_DELIVERY: " and were not delivered to this packet.", RETRIEVING_DELIVERY: "; read them with your own tools.",
    "none": "### Subject documents\n\nThe subject keeps no Markdown document at its root or under `docs/` (root: `{root}`).",
    "listed": "### Subject documents (root: `{root}`)", "item": "- `{rel}` ({size:,} bytes)",
    "more": "- … {count} more Markdown document(s) under the same roots, not listed",
}


def _checklist_pointer(rules: bool, shared: bool) -> str:
    """The body navigation's line on the checklist book: which of its sections are inlined above."""
    inlined = [label for label, present in (("the section that applies to this review", rules),
                                            (f"its `{SHARED_CHECKLIST_SECTION}` section", shared)) if present]
    pointer = (f"{' and '.join(inlined)} {'are' if len(inlined) > 1 else 'is'} inlined above."
               if inlined else "NO section of it is inlined for this review.")
    return f"- `{CHECKLISTS_PATH}` — the complete checklist book; {pointer}"


def _screen_disclosure(delivered: str) -> str:
    excerpts = ([delivered] if delivered != DESIGN_PATH else []) + [_DESIGN_SCREEN_PATH]
    return "Inlined above: " + ", ".join(f"`{path}`" for path in excerpts) + "."


def navigation_material(layer: str, delivery: str, *, packet_frames: bool = False) -> list:
    """Review-contract material (``commit_gate.commit_review_contract_fingerprint``): a layer's governance navigation
    as its renderer composes it for ``delivery``, over placeholders (the subject's documents, the sources a skill
    owes). The documents it names, their headings and the guides' own text are not here."""
    from ouroboros.context_layout import PACKET_ATLAS, PACKET_CHAPTER_DIR, PACKET_INDEX, design_navigation
    from ouroboros.tools.review_helpers import GOVERNANCE_OMISSION

    words = NAVIGATION_WORDS.get(layer, {})
    if layer != CORE_LAYER:
        pointers = [_checklist_pointer(rules, shared) for rules in (True, False) for shared in (True, False)]
        omissions = [text.format(rel_path="⟨path⟩", path="⟨path⟩", error="⟨error⟩") for text in GOVERNANCE_OMISSION.values()]
        if layer == BODY_LAYER:
            compact = delivery == PACKET_DELIVERY
            notes = list(_DESIGN_REVIEW_MAP.values())
            if compact and packet_frames:
                notes.extend(_screen_disclosure(path) for path in _DESIGN_REVIEW_MAP)
                pointers += [_DESIGN_SCREEN_GAP, _left_out_line([(_DESIGN_SCREEN_PATH, 0)], {})]
            pointers.extend(design_navigation("", source="⟨source⟩", disclosure=note, compact=compact) for note in notes)
            pointers.append(_INVARIANTS_UNAVAILABLE)
        return [*(text.format(required="⟨required⟩") for text in words.get(delivery, ())), *omissions,
                *(pointers if layer == BODY_LAYER else ()), *([PACKET_INDEX, PACKET_CHAPTER_DIR.format(folder="⟨folder⟩"), PACKET_ATLAS]
                  if delivery == PACKET_DELIVERY else ())]
    heading, with_rules, without_rules, subject_words = words["every"]
    (tail,) = words[delivery]
    return [heading, *(rules + subject_words + tail for rules in (with_rules, without_rules)),
            _SUBJECT_DOCS["unsupplied"] + _SUBJECT_DOCS[delivery], _SUBJECT_DOCS["none"].format(root="⟨root⟩"),
            _SUBJECT_DOCS["listed"].format(root="⟨root⟩"), _SUBJECT_DOCS["item"].format(rel="⟨path⟩", size=1),
            _SUBJECT_DOCS["more"].format(count=1)]


def _subject_navigation(subject_root: Any, *, packet: bool) -> tuple[str, list]:
    """The core layer's index of the SUBJECT's documents, with its manifest rows."""
    from ouroboros.context_layout import generate_doc_nav_map

    rows: list[dict] = []
    if subject_root is None:
        return _SUBJECT_DOCS["unsupplied"] + _SUBJECT_DOCS[PACKET_DELIVERY if packet else RETRIEVING_DELIVERY], rows
    root = Path(subject_root)
    docs = _subject_documents(root)
    if not docs:
        return _SUBJECT_DOCS["none"].format(root=root), rows
    lines = [_SUBJECT_DOCS["listed"].format(root=root), ""]
    for index, path in enumerate(docs[:SUBJECT_DOCS_MAX_LISTED]):
        rel = path.relative_to(root).as_posix()
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        rows.append(_row(f"subject:{rel}", 3, "navigation", size,
                         "the subject's own document: evidence of what it promises, not a rule"))
        if index < SUBJECT_DOCS_MAX_MAPPED and 0 < size <= SUBJECT_DOC_MAP_MAX_BYTES:
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                text = ""
            if text.strip():
                lines.append(generate_doc_nav_map(text, title=rel, rel_path=rel, instructions=False))
                lines.append("")
                continue
        lines.append(_SUBJECT_DOCS["item"].format(rel=rel, size=size))
    if len(docs) > SUBJECT_DOCS_MAX_LISTED:
        lines.append(_SUBJECT_DOCS["more"].format(count=len(docs) - SUBJECT_DOCS_MAX_LISTED))
    return "\n".join(lines).rstrip(), rows


def _core_layer_context(*, surface: str, touched_paths: Optional[Iterable[Any]], delivery: str,
                        checklist_section_text: str, subject_root: Any) -> GovernanceContext:
    """The core layer: the subject is not the Ouroboros body.

    Tier 1 is the supplied universal checklist alone; the body's constitution,
    handbook, design system, architecture map and standing disclosures are
    recorded ``not_applicable`` — named, never silently dropped (P1). The
    navigation indexes the SUBJECT's own documents and its required-source
    manifest (empty by rule: no body inventory applies to another repository)."""
    from ouroboros.tools.scope_required_sources import render_required_sources, scope_required_sources

    packet = str(delivery or PACKET_DELIVERY) == PACKET_DELIVERY
    checklist_text = str(checklist_section_text or "")
    rows: list[dict] = []
    if checklist_text.strip():
        rows.append(_row(CHECKLISTS_PATH, 1, "inline", len(checklist_text),
                         f"applicable {surface} checklist section (core layer), supplied by the surface"))
    else:
        rows.append(_row(CHECKLISTS_PATH, 1, "navigation", 0,
                         "this surface supplies no checklist section"))
    for path, tier in ((f"{CHECKLISTS_PATH}#{SHARED_CHECKLIST_SECTION}", 1), (BIBLE_PATH, 1),
                       (CHECKLISTS_ARCHIVE_PATH, 1), ("docs/DEVELOPMENT.md", 2), (DESIGN_PATH, 2),
                       ("docs/ARCHITECTURE.md", 3)):
        rows.append(_row(path, tier, NOT_APPLICABLE_DISPOSITION, 0, _CORE_NOT_APPLICABLE))
    subject_nav, subject_rows = _subject_navigation(subject_root, packet=packet)
    rows.extend(subject_rows)
    pairs = [("M", _normalize(path)) for path in (touched_paths or ()) if _normalize(path)]
    # The scope brief states its own required-source manifest (with its identity)
    # in its tail; every other surface receives the layer's statement here.
    required = (scope_required_sources(subject_root, pairs, layer=CORE_LAYER)
                if subject_root is not None and surface != "scope" else [])
    words = NAVIGATION_WORDS[CORE_LAYER]
    heading, with_rules, without_rules, subject_words = words["every"]
    (tail,) = words[PACKET_DELIVERY if packet else RETRIEVING_DELIVERY]
    navigation = _join([
        heading, (with_rules if checklist_text.strip() else without_rules) + subject_words + tail, subject_nav,
        render_required_sources(required, layer=CORE_LAYER) if surface != "scope" else "",
    ])
    return GovernanceContext(navigation=navigation, manifest=rows,
                             tokens_estimate=estimate_tokens(navigation), layer=CORE_LAYER)


def _contract_text(root: Path, path: str) -> str:
    """A host contract rendered for a reviewer: a Python source in a fence, a document as it is."""
    from ouroboros.tools.review_helpers import load_governance_doc
    from ouroboros.tools.review_prompt_text import format_prompt_code_block

    text = load_governance_doc(root, path, on_missing="explicit")
    return format_prompt_code_block(text, "python") if path.endswith(".py") and not text.startswith("[⚠️") else text


def _skill_layer_context(repo_dir: Any, *, surface: str, delivery: str, checklist_section_text: str,
                         manifest_facts: Any) -> GovernanceContext:
    """The skill layer (module docstring): tiers by the manifest's facts, never by a verdict."""
    from ouroboros.context_layout import PACKET_INDEX, generate_doc_nav_map
    from ouroboros.tools.review_helpers import load_governance_doc

    root = Path(repo_dir)
    packet = str(delivery or PACKET_DELIVERY) == PACKET_DELIVERY
    facts = dict(manifest_facts or {}) if isinstance(manifest_facts, Mapping) else {}
    kind = str(facts.get("type") or "")
    declares = {str(item) for item in (facts.get("declares") or ())}
    rows: list[dict] = []
    tier1: list[tuple[str, str]] = []
    selected: list[tuple[str, str]] = []
    inline_texts: dict[str, str] = {}
    checklist_text = str(checklist_section_text or "")
    rows.append(_row(CHECKLISTS_PATH, 1, "inline", len(checklist_text),
                     f"applicable {surface} checklist section (skill layer), supplied by the surface")
                if checklist_text.strip() else
                _row(CHECKLISTS_PATH, 1, "navigation", 0, "this surface supplies no checklist section"))
    rows.append(_row(f"{CHECKLISTS_PATH}#{SHARED_CHECKLIST_SECTION}", 1, NOT_APPLICABLE_DISPOSITION, 0,
                     "a rule of this repository's own code; a skill payload is not it"))
    bible = load_governance_doc(root, BIBLE_PATH, on_missing="explicit")
    tier1.append((BIBLE_PATH, bible))
    inline_texts[BIBLE_PATH] = bible
    rows.append(_row(BIBLE_PATH, 1, "inline", len(bible), "tier 1: every reviewer carries it"))
    rows.append(_row(CHECKLISTS_ARCHIVE_PATH, 1, NOT_APPLICABLE_DISPOSITION, 0,
                     "standing disclosures of the body's own changes; not a skill rule"))
    required = [(path, "tier 2: binds what a skill may touch (the chapters the checklist names)")
                for path in SKILL_REQUIRED_CHAPTERS]
    plugin_facts = sorted(declares & set(SKILL_PLUGIN_API_FACTS))
    ui_facts = sorted(declares & set(SKILL_UI_FACTS))
    conditional = (
        (SKILL_PLUGIN_API_PATH, kind == "extension" or bool(plugin_facts),
         "the host contract of " + ("an extension" if kind == "extension" else f"a manifest declaring {', '.join(plugin_facts)}"),
         "not an extension and the manifest declares no host-mediated capability"),
        (SKILL_UI_VALIDATION_PATH, kind == "extension" or bool(ui_facts),
         "the host's widget and contribution validator for " + (
             "an extension (widgets may be registered from plugin.py)" if kind == "extension" else f"a manifest declaring {', '.join(ui_facts)}"),
         "not an extension and the manifest declares no UI surface"),
    )
    for path, reason in required:
        text = _contract_text(root, path)
        if packet:
            selected.append((path, text))
            inline_texts[path] = text
            rows.append(_row(path, 2, "inline", len(text), reason))
        else:
            rows.append(_row(path, 2, "required", len(text), reason + "; read it in full"))
    for path, needed, reason, skipped in conditional:
        text = _contract_text(root, path)
        if not needed:
            rows.append(_row(path, 2, "navigation", len(text), f"tier 2 by manifest facts: {skipped}"))
        elif packet:
            selected.append((path, text))
            inline_texts[path] = text
            rows.append(_row(path, 2, "inline", len(text), f"tier 2 by manifest facts: {reason}"))
        else:
            rows.append(_row(path, 2, "required", len(text), f"tier 2 by manifest facts: {reason}; read it in full"))
    maps: list[str] = []
    for book_id, entrypoint in ((DEVELOPMENT_BOOK_ID, "docs/DEVELOPMENT.md"), (ARCHITECTURE_BOOK_ID, "docs/ARCHITECTURE.md")):
        book, problem = _load_book(root, book_id)
        rows.append(_row(entrypoint, 3, "navigation", 0,
                         "book navigation; a chapter not required above is one read away" if _book_sources(book)
                         else problem or "no chaptered membership: navigation only"))
        for chapter in _book_sources(book):
            if chapter.source_path not in SKILL_REQUIRED_CHAPTERS:
                rows.append(_row(chapter.source_path, 3, "navigation", len(chapter.text), "the map is never inlined whole"))
        maps.append(_book_navigation(root, book_id, book, load_governance_doc, instructions=not packet,
                                     inline="\n".join(text for _title, text in tier1 + selected)))
    creating = load_governance_doc(root, CREATING_SKILLS_PATH, on_missing="explicit")
    rows.append(_row(CREATING_SKILLS_PATH, 3, "navigation", len(creating), "the skill author's guide: its heading map"))
    maps.append(generate_doc_nav_map(creating, title=CREATING_SKILLS_PATH.rsplit("/", 1)[-1], rel_path=CREATING_SKILLS_PATH,
                                     instructions=not packet, compact=packet)
                if not creating.startswith("[⚠️") else creating)
    required_names = [row["path"] for row in rows if row["disposition"] == "required"]
    heading, words = NAVIGATION_WORDS[SKILL_LAYER][PACKET_DELIVERY if packet else RETRIEVING_DELIVERY]
    navigation = _join([heading, words.format(required=", ".join(f"`{name}`" for name in required_names)),
                        PACKET_INDEX if packet else "", *maps])
    stable_inline = _join(_render(title, text) for title, text in tier1)
    selected_inline = _join(_render(title, text) for title, text in selected)
    return GovernanceContext(
        inline_sections=tier1 + selected, navigation=navigation, manifest=rows,
        tokens_estimate=estimate_tokens(_join([stable_inline, selected_inline, navigation])),
        stable_inline=stable_inline, selected_inline=selected_inline, inline_whole_documents=inline_texts,
        layer=SKILL_LAYER)


def governance_context(
    repo_dir: Any,
    *,
    surface: str,
    touched_paths: Optional[Iterable[Any]] = None,
    usable_window_tokens: int = 0,
    delivery: str = PACKET_DELIVERY,
    checklist_section_text: str = "",
    already_inline: Any = (),
    layer: str = BODY_LAYER,
    subject_root: Any = None,
    manifest_facts: Any = None,
    review_words: Any = None,
    full_files: Any = None,
    packet_frames: bool = False,
    resident_openings_selectable: bool = False,
    settled: Any = None,
    fallback: Any = None,
) -> GovernanceContext:
    """Tier the governance corpus for ONE reviewer of ONE change.

    ``repo_dir`` is the governance root — always the installed system
    repository, whose rules execute. ``surface`` labels the review surface in
    the disclosure record. ``checklist_section_text`` is the tier-1 section
    that surface already loaded; a surface supplying none has
    ``docs/CHECKLISTS.md`` recorded as read on demand, never as an inlined
    section of zero characters. ``already_inline`` names what the caller's OWN
    delivery carries in full (:func:`_carried_reasons` states the mechanism).
    ``layer`` is the ONE external switch: ``body`` (the subject is Ouroboros's
    body) runs the three tiers; ``core`` (any other subject) runs
    :func:`_core_layer_context` over ``subject_root``; ``skill`` (a skill payload)
    runs :func:`_skill_layer_context` over ``manifest_facts`` (``type`` and the
    manifest's ``declares``). ``full_files(document, text)`` says whether this
    packet's touched-file pack carries that document whole with exactly that text
    (``review_admission.pack_carries``); ``packet_frames`` describes frozen input, not pixel delivery.
    ``fallback`` hands a selection derived
    from this one the fallback this one already built."""
    call = dict(locals())  # this selection's arguments: a selection derived from it overrides only what differs
    settled = dict(settled or {})
    from ouroboros.context_layout import PACKET_INDEX, design_navigation, design_section
    from ouroboros.tools.review_helpers import load_checklist_section, load_governance_doc

    if layer not in GOVERNANCE_LAYERS:
        raise ValueError(f"unknown governance layer {layer!r}; expected one of {GOVERNANCE_LAYERS}")
    if layer == CORE_LAYER:
        return _core_layer_context(surface=surface, touched_paths=touched_paths, delivery=delivery,
                                   checklist_section_text=checklist_section_text,
                                   subject_root=subject_root)
    if layer == SKILL_LAYER:
        return _skill_layer_context(repo_dir, surface=surface, delivery=delivery,
                                    checklist_section_text=checklist_section_text, manifest_facts=manifest_facts)

    root = Path(repo_dir)
    names = _touched_names(touched_paths)
    carried = _carried_reasons(already_inline)
    touched = {_normalize(path) for path in (touched_paths or ())}
    rows: list[dict] = []
    tier1: list[tuple[str, str]] = []
    selected: list[tuple[str, str]] = []
    inline_texts: dict[str, str] = {}

    # --- tier 1: rules, always inline ------------------------------------
    checklist_text = str(checklist_section_text or "")
    if checklist_text.strip():
        rows.append(_row(CHECKLISTS_PATH, 1, "inline", len(checklist_text),
                         f"applicable {surface} checklist section, supplied by the surface"))
    else:
        rows.append(_row(CHECKLISTS_PATH, 1, "navigation", 0,
                         "this surface supplies no checklist section"))
    shared_path = f"{CHECKLISTS_PATH}#{SHARED_CHECKLIST_SECTION}"
    shared_inline = False
    try:
        # Read where every surface reads its own section: the executing
        # review code's checklist, never the reviewed tree's copy, so a
        # contributor proposal cannot rewrite the rule it is judged by.
        shared = load_checklist_section(SHARED_CHECKLIST_SECTION)
        shared_inline = True
    except (OSError, ValueError) as exc:
        shared = f"[⚠️ OMISSION: {shared_path} could not be loaded: {exc}]"
    tier1.append((shared_path, shared))
    rows.append(_row(shared_path, 1, "inline", len(shared),
                     "tier 1: every reviewer of this repository's code carries it"))
    for path in (BIBLE_PATH, CHECKLISTS_ARCHIVE_PATH):
        if path in carried:
            already = load_governance_doc(root, path, on_missing="silent")
            rows.append(_row(path, 1, "inline", len(already), carried[path]))
            continue
        text = load_governance_doc(root, path, on_missing="explicit")
        tier1.append((path, text))
        inline_texts[path] = text
        rows.append(_row(path, 1, "inline", len(text), "tier 1: every reviewer carries it"))
    packet = str(delivery or PACKET_DELIVERY) == PACKET_DELIVERY
    # Read alone, not through the book: a broken sibling chapter must not take the invariants with it. Exact
    # bytes, as book sources keep them, so a caller suppressing a duplicate compares like with like.
    try:
        invariants = (root / BODY_INVARIANTS_CHAPTER).read_bytes().decode("utf-8")
        unavailable = "" if invariants.strip() else "the source is empty"
    except (OSError, UnicodeDecodeError) as exc:
        invariants, unavailable = "", f"{type(exc).__name__}: {exc}"
    if unavailable:
        rows.append(_row(BODY_INVARIANTS_CHAPTER, 1, "navigation", 0,
                         f"the body's cross-cutting invariants are unavailable here ({unavailable})"))
        invariants_pointer = _INVARIANTS_UNAVAILABLE
    else:  # inline for every delivery: a session may not reach the installed tree, and a proposal may edit it
        tier1.append((BODY_INVARIANTS_CHAPTER, invariants))
        inline_texts[BODY_INVARIANTS_CHAPTER] = invariants
        rows.append(_row(BODY_INVARIANTS_CHAPTER, 1, "inline", len(invariants),
                         "tier 1: the installed body's cross-cutting invariants, whole for every body reviewer"))
        invariants_pointer = ""

    # --- the change-class budget: ONE share for tier 2 and tier 3 together,
    # rules by change class drawing first, architecture sections from the rest.
    budget = max(0, int(int(usable_window_tokens or 0) * REVIEW_GOVERNANCE_INLINE_SHARE))
    remaining = budget

    admitted: list[tuple[str, int]] = []
    left_out: list[tuple[str, int]] = []
    rides: dict[str, bool] = {}  # a matched unit's document: whether this packet's pack holds its installed text whole

    def _admit(path: str, title: str, text: str, tier: int, reason: str, *, prefer_full_file: bool = False) -> bool:
        """The share's decision on one matched unit, unless the packet's own size overruled it (``settled``): one
        taken out because no rendering of the packet fit is treated as refused (its smaller form, where it has
        one, is tried in its place), and one not in the packet is carried, uncharged, where the finished packet
        holds it. A refused unit whose document (a section's chapter) the pack carries whole with the installed
        text rides in that file instead (``full_files``); ``prefer_full_file`` avoids sending it twice even if both fit."""
        nonlocal remaining
        cost, document = estimate_tokens(_render(title, text)), path.split("#", 1)[0]
        if document not in rides:
            rides[document] = bool(full_files) and full_files(document, chapter_text.get(document, ""))
        if prefer_full_file and rides[document]:
            rows.append(_row(path, tier, "inline", len(text), f"{reason}; carried in the full touched file"))
            return True
        why = (f"left out for fit: this packet does not hold it ({cost} tokens) within its reviewer's input "
               "limit beside the units carried before it" if settled.get(path) is False
               else f"inline share exhausted ({cost} tokens needed, {remaining} of {budget} left)"
               if cost > remaining and settled.get(path) is not True else "")
        if why:
            rows.append(_row(path, tier, "navigation", len(text), f"{reason}; {why}"))
            if not rides[document]:  # else that file carries it, and the diff its change
                left_out.append((path, cost))
            return False
        if cost > remaining:
            reason += f"; carried beyond the inline share ({cost} tokens): this packet holds it within its reviewer's input limit"
        else:
            remaining -= cost
            admitted.append((path, cost))
        selected.append((title, text))
        if "#" not in path:
            inline_texts[path] = text
        rows.append(_row(path, tier, "inline", len(text), reason))
        return True

    # --- tier 2: rules by change class ------------------------------------
    dev_book, dev_problem = _load_book(root, DEVELOPMENT_BOOK_ID)
    dev_chapters = _book_sources(dev_book)
    rows.append(_row("docs/DEVELOPMENT.md", 2, "navigation", 0,
                     "book navigation; its chapters are selected by change class" if dev_chapters
                     else dev_problem or "no chaptered membership: navigation only"))

    candidates: list[tuple[tuple, str, str, str]] = []  # (order, path, title, reason)
    dev_units, dev_skipped = _book_units([chapter for chapter in dev_chapters if chapter.source_path != REVIEW_PROTOCOL_CHAPTER],
                                         names, resident_selectable=resident_openings_selectable)
    candidates += [((2, *order), address, address, reason) for order, address, _text, reason in dev_units]
    in_parts = {address.split("#", 1)[0] for _order, address, _text, _reason in dev_units}
    for path in (chapter.source_path for chapter in dev_chapters):
        if path == REVIEW_PROTOCOL_CHAPTER:
            candidates.append(((0, 0, path), path, path, "the review protocol this reviewer executes"))
        else:
            rows.append(_row(path, 2, "navigation", 0, "its sections that name a touched file are selected below"
                             if path in in_parts else "no touched file mentioned"))

    web_touched = any(path.startswith("web/") for path in touched)
    has_words = review_words is not None and bool(review_words.changes or review_words.gaps)
    design_text = load_governance_doc(root, DESIGN_PATH, on_missing="explicit")
    chapter_text = {chapter.source_path: chapter.text for chapter in dev_chapters}
    chapter_text.update((address, text) for _order, address, text, _reason in dev_units)
    chapter_text[DESIGN_PATH] = design_text
    design_missing = design_text.startswith("[⚠️ OMISSION") or not design_text.strip()
    bible_path, principles_path = _DESIGN_BIBLE_PATH, _DESIGN_PRINCIPLES_PATH
    bible_title, principles = (None, None) if design_missing else _design_excerpts(design_text, chapter_text)
    bible_absent = "design bible excerpt unavailable; the source has no design bible section"
    screen_path = _DESIGN_SCREEN_PATH
    screen = design_section(design_text, _SCREEN_TITLE) if packet and packet_frames and not design_missing else None
    screen_gap = ""
    if screen:
        chapter_text[screen_path] = screen[0]
        candidates.append(((1, -1, screen_path), screen_path, screen_path, "the packet may receive frozen frames"))
    elif packet and packet_frames:
        rows.append(_row(screen_path, 2, "navigation", 0, "the installed source or section is unavailable"))
        screen_gap = _DESIGN_SCREEN_GAP

    def _admit_bible(reason: str) -> None:  # the whole section, else its principles alone
        if not _admit(bible_path, bible_title, chapter_text[bible_path], 2, reason) and principles:
            _admit(principles_path, principles, chapter_text[principles_path], 2,
                   f"{reason}; the whole section does not fit the inline share, its principles only")
    if design_missing:
        rows.append(_row(DESIGN_PATH, 2, "navigation", 0,
                         design_text or "DESIGN source is empty; content not delivered"))
    elif web_touched:
        candidates.append(((1, -2, DESIGN_PATH), DESIGN_PATH, DESIGN_PATH,
                           "a touched path is under web/"))
        candidates.append(((1, 0, bible_path), bible_path, bible_title,
                           "a touched path is under web/ and the whole book does not fit the inline share; "
                           "design bible excerpt"))
    elif has_words:
        if bible_title:
            candidates.append(((1, 0, bible_path), bible_path, bible_title,
                               "changed source words; design bible excerpt only"))
        else:
            rows.append(_row(bible_path, 2, "navigation", 0, bible_absent))
        rows.append(_row(DESIGN_PATH, 2, "navigation", len(design_text),
                         "heading map for the book; changed source words select its bible"))
    else:
        rows.append(_row(DESIGN_PATH, 2, "navigation", len(design_text),
                         "heading map only; no frontend path or changed source words"))

    for _order, path, title, reason in sorted(candidates):
        if path in (bible_path, screen_path) and (DESIGN_PATH in inline_texts or (screen and rides.get(DESIGN_PATH))):
            continue  # the full installed book is already inline or carried by the touched-file pack
        if path == bible_path:
            if bible_title:
                _admit_bible(reason)
            else:
                rows.append(_row(bible_path, 2, "navigation", 0, bible_absent))
        else:
            _admit(path, title, chapter_text.get(path, ""), 2, reason,
                   prefer_full_file=bool(screen and path in (DESIGN_PATH, screen_path)))

    # --- tier 3: the map, never whole -------------------------------------
    arch_book, arch_problem = _load_book(root, ARCHITECTURE_BOOK_ID)
    arch_chapters = _book_sources(arch_book)
    arch_reason = "the map is delivered as navigation, never whole; " + (
        "the sections that name a touched file are selected below" if packet
        else "this reviewer reads sections on demand with its own tools")
    rows.append(_row("docs/ARCHITECTURE.md", 3, "navigation", 0, arch_reason if arch_chapters
                     else arch_problem or "no chaptered membership: navigation only"))
    rows.extend(_row(chapter.source_path, 3, "navigation", len(chapter.text), "the map is never inlined whole; "
                     "chapter navigation above") for chapter in arch_chapters if chapter.source_path != BODY_INVARIANTS_CHAPTER)
    units, skipped_resident = _book_units(arch_chapters if packet else (), names, resident_selectable=resident_openings_selectable)
    skipped_resident = skipped_resident or (packet and dev_skipped)
    chapter_text.update((chapter.source_path, chapter.text) for chapter in arch_chapters)  # a section's document
    for _order, path, body, reason in units:
        _admit(path, path, body, 3, reason)

    # --- navigation -------------------------------------------------------
    pointers = [_checklist_pointer(bool(checklist_text.strip()), shared_inline), invariants_pointer, screen_gap]
    design_map = ""
    if DESIGN_PATH not in inline_texts and not (screen and rides.get(DESIGN_PATH)):
        delivered = next((row["path"] for row in rows if row["disposition"] == "inline"
                          and row["path"] in (bible_path, principles_path)), DESIGN_PATH)
        disclosure = _DESIGN_REVIEW_MAP[delivered]
        if any(row["path"] == screen_path and row["disposition"] == "inline" for row in rows):
            disclosure = _screen_disclosure(delivered)
        # A packet's seat opens no path: it names the document as its other addresses do, inside the repository
        # (so the packet's size is no function of where the checkout lies); a retrieving seat gets the exact file.
        design_map = design_navigation(
            None if design_missing else design_text, source=DESIGN_PATH if packet else str(root / DESIGN_PATH),
            disclosure=disclosure, compact=packet)
    nav_heading, nav_words = NAVIGATION_WORDS[BODY_LAYER][PACKET_DELIVERY if packet else RETRIEVING_DELIVERY]
    navigation = _join([
        nav_heading, nav_words,
        "\n".join(pointer for pointer in pointers if pointer),
        PACKET_INDEX if packet else "",
        _left_out_line(left_out, inline_texts) if packet else "",
        design_map,
        *(_book_navigation(root, book_id, book, load_governance_doc, instructions=not packet,
                           inline="\n".join(text for _title, text in tier1 + selected)) for book_id, book in ((DEVELOPMENT_BOOK_ID, dev_book),
                                                                                  (ARCHITECTURE_BOOK_ID, arch_book))),
    ])

    if skipped_resident and not settled:  # built once: a selection derived from this one is handed the same object
        fallback = fallback or governance_context(**{**call, "resident_openings_selectable": True})
    stable_inline = _join(_render(title, text) for title, text in tier1)
    selected_inline = _join(_render(title, text) for title, text in selected)
    return GovernanceContext(
        inline_sections=tier1 + selected,
        navigation=navigation,
        manifest=rows,
        tokens_estimate=estimate_tokens(_join([stable_inline, selected_inline, navigation])),
        stable_inline=stable_inline,
        selected_inline=selected_inline,
        inline_whole_documents=inline_texts,
        fallback=fallback if skipped_resident and not settled else None,  # the ladder restarts it with the full files
        share_admitted=admitted, left_out=left_out,
        resettle=lambda decisions: governance_context(**{**call, "settled": {**settled, **decisions}}),
        without_full_files=(lambda: governance_context(**{**call, "full_files": None, "fallback": fallback}))
        if any(rides.values()) else None,
    )


PACKET_LEFT_OUT = "Matched to this change and left out of this packet for fit"


def _left_out_line(left_out: list, inline_texts: dict) -> str:
    """What a packet's seat is told of the matched units it was not given: it cannot open them, and the manifest
    reaches no reviewer, so the packet names their addresses on its own wire, at its own price, and says the
    judgment they own stays open. DESIGN's map says which bible excerpt rode; a whole book covers its sections."""
    withheld = [path for path, _cost in left_out if path.split("#", 1)[0] not in inline_texts
                and (path == _DESIGN_SCREEN_PATH or path.split("#", 1)[0] != DESIGN_PATH)]
    return (f"{PACKET_LEFT_OUT}: {'; '.join(f'`{path}`' for path in withheld)}. Their text is not in this packet and "
            "this seat cannot open it: a judgment that one of them owns stays open, and the answer says which."
            if withheld else "")


def settled_by_fit(governance: Any, tokens: int, limit: int, measure: Any) -> Any:
    """The governance a packet sends once its own size has spoken (``review_admission.fit_triad_prompt``, on the
    rendering its ladder ended with: ``tokens`` of ``limit``; ``measure(candidate)`` is that rendering's size with
    another selection). The inline share orders and bounds a first selection, and by itself it makes delivery
    uneven in the window: a larger unit admitted a little higher up takes the room of a smaller one, or makes the
    packet too large to send (#4419). The packet's physical room is the second word, in the same order. Where no
    rendering fits, every matched unit is taken out, the ones the share had refused too, so none of those rides in
    an admitted one's place (a packet that still does not fit is the irreducible one its refusal names). Then, there
    and where the packet fit at once, each matched unit not in it is tried against the packet's measured size, never
    a sum of standalone prices, and carried where the packet holds it: first the units the share itself had
    selected, in its order, then the others in the order they were considered (a smaller form offered in a refused
    unit's place among them); a unit the packet cannot hold is passed over for the next. Unchanged for a context with nothing to settle (another layer, a selection the share did not bound)."""
    if getattr(governance, "resettle", None) is None:
        return governance
    overflowed, shares = tokens > limit, {path for path, _cost in governance.share_admitted}
    while overflowed and governance.share_admitted:  # a smaller form the share then admits in a unit's place goes too
        governance = governance.resettle(dict.fromkeys(
            (path for path, _cost in (*governance.share_admitted, *governance.left_out)), False))
        tokens = measure(governance)
    tried: set = set()
    while tokens <= limit:
        for path, _cost in sorted(governance.left_out, key=lambda unit: unit[0] not in shares):  # the share's own first
            if path in tried:
                continue
            tried.add(path)
            candidate = governance.resettle({path: True})
            if (size := measure(candidate)) <= limit:
                governance, tokens = candidate, size
                break  # its smaller forms left the list with it: read the list again
        else:
            break
    return governance
