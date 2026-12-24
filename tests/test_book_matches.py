"""Which parts of the reference books a reader that cannot open them is sent for a set of files
(``ouroboros/tools/book_matches.py``): the smallest section that names one, with what keeps so small a part from
misleading its reader. Each rule is held on a small handbook, through the packet a reviewer of a change gets."""

import pathlib

import pytest

from ouroboros.tools.governance_context import governance_context

HANDBOOK = {
    "02-turns.md": ("Turns", """## Ending

A turn ends once. Tests of these rules:

### Who ends it

`ouroboros/loop.py` ends it, under the limit of "What it may cost".

### Who waits

WAITING RULE, no file named.

## What it may cost

COST RULE, no file named. Not told: "Who sleeps".

## Beside

BESIDE RULE, no file named.
"""),
    "03-names.md": ("Names", """## Listed

These words name `ouroboros/loop.py` and announce the list below:

### First

FIRST ITEM.

### Second

SECOND ITEM.
"""),
    "04-other.md": ("Other", "## Apart\n\nAPART RULE, of a chapter that names no touched file.\n"),
    "05-review-and-commit-protocol.md": ("Protocol", "## Steps\n\nHow a commit is reviewed.\n"),
}
TURNS, NAMES = "docs/development/02-turns.md", "docs/development/03-names.md"


@pytest.fixture
def body(tmp_path):
    files = {"BIBLE.md": "# Constitution\n\nP1.\n", "docs/CHECKLISTS_ARCHIVE.md": "# Archive\n\nNone.\n", "docs/DESIGN.md": "# Design\n\nPlain.\n",
             "docs/ARCHITECTURE.md": "# Body\n\nThe map.\n\n## Chapters\n\n- [Core](architecture/01-core.md)\n",
             "docs/architecture/01-core.md": "# Core\n\nThe core.\n\n## Loop\n\nNothing here names a file.\n",
             "docs/DEVELOPMENT.md": "# Change\n\nHow.\n\n## Chapters\n\n" + "".join(f"- [{name}](development/{name})\n" for name in HANDBOOK),
             **{f"docs/development/{name}": f"# {title}\n\nWhat it is for.\n\n{text}" for name, (title, text) in HANDBOOK.items()}}
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text, encoding="utf-8", newline="\n")

    def packet(window=1_000_000, paths=("ouroboros/loop.py",)):
        return governance_context(tmp_path, surface="commit", touched_paths=list(paths), usable_window_tokens=window,
                                  checklist_section_text="## Change Review Checklist\n\n1. item\n")

    return packet


def _units(context) -> list[str]:
    return [title for title, _text in context.inline_sections if title.startswith("docs/development/")]


def test_a_small_section_comes_with_what_introduces_it_what_it_announces_and_what_it_refers_to(body):
    units = _units(body())
    protocol, *matched = [title for title in units if "(the rest of" not in title]
    assert protocol == "docs/development/05-review-and-commit-protocol.md"
    # the words above a matched section before it; the subsections that a section naming the file announces after it
    assert matched.index(f"{TURNS}#Ending") < matched.index(f"{TURNS}#Ending › Who ends it")
    assert matched.index(f"{NAMES}#Listed") < matched.index(f"{NAMES}#Listed › First") < matched.index(f"{NAMES}#Listed › Second")
    assert matched[-1] == f"{TURNS}#What it may cost"  # referred to by its title, so after everything that was matched
    assert f"{TURNS}#Ending › Who waits" not in matched and not any("04-other.md" in title for title in units)


def test_the_rest_of_a_matched_chapter_rides_last_and_only_where_there_is_room(body):
    whole = body()
    rest = [title.split(" (the rest of")[0] for title in _units(whole) if "(the rest of" in title]
    assert rest == [f"{TURNS}#Ending › Who waits", f"{TURNS}#Beside"]  # nothing is left of the other matched chapter
    assert _units(whole)[-2:] == [f"{title} (the rest of a chapter named above)" for title in rest]
    needed = sum(cost for path, cost in whole.share_admitted if path not in rest)
    tight = body(window=5 * (needed + 1))  # the share is a fifth of the window: room for what was matched and no more
    assert _units(tight) == _units(whole)[:-2] and tight.left_out == []  # nothing pushed away, nothing named as missing
    assert "BESIDE RULE" in whole.selected_inline and "BESIDE RULE" not in tight.selected_inline


def test_the_shortest_rest_arrives_first(body):
    """A short chapter is whole before a long one takes the room."""
    from ouroboros.tools.book_matches import rest_units
    from ouroboros.reference_books import load_reference_book

    root = pathlib.Path(__file__).resolve().parents[1]
    chapters = load_reference_book(root, "development").chapters
    units = [((False, -1_001, chapter.source_path, 0), "", "", "") for chapter in chapters]
    order = [address.split("#", 1)[0] for address, _text in rest_units(chapters, units, ())]
    size = {path: sum(len(text) for address, text in rest_units(chapters, units, ()) if address.startswith(f"{path}#")) for path in order}
    assert [size[path] for path in dict.fromkeys(order)] == sorted(size.values()) and len(size) > 5


def test_a_reader_with_tools_gets_no_rest(body):
    context = governance_context(pathlib.Path(__file__).resolve().parents[1], surface="commit", touched_paths=["ouroboros/loop.py"],
                                 usable_window_tokens=1_000_000, delivery="retrieving", checklist_section_text="x")
    assert _units(context) and not any("(the rest of" in title for title in _units(context))  # it opens the book itself
