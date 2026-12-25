"""Which parts of the reference books a reader is sent for a set of files
(``ouroboros/tools/book_matches.py``): the smallest section that names one, with what keeps so small a part from
misleading its reader, and the rest of its chapter where nothing else needs the room. Each rule is held on two small
books, through the governance a reviewer of a change gets."""

import pytest

from ouroboros.tools.book_matches import mentions, touched_names
from ouroboros.tools.governance_context import REST_OF_A_CHAPTER, RETRIEVING_LEFT_OUT, governance_context, with_rest

HANDBOOK = {  # file: (title, introduction, the rest of its text)
    "02-turns.md": ("Turns", "What it is for.", """## Ending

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
    "03-names.md": ("Names", "What it is for.", """## Listed

These words name `ouroboros/loop.py` and announce the list below, unlike "Beside" of another chapter:

### First

FIRST ITEM.

### Second

SECOND ITEM.
"""),
    "04-other.md": ("Other", "What it is for.", "## Apart\n\nAPART RULE, of a chapter that names no touched file.\n"),
    "05-review-and-commit-protocol.md": ("Protocol", "What it is for.", "## Steps\n\nHow a commit is reviewed.\n"),
    "06-plain.md": ("Plain", "What it is for.", "PLAIN FIRST, no file named.\n\n`ouroboros/loop.py` has no heading here.\n\nPLAIN LAST, no file named.\n"),
    "07-introduced.md": ("Introduced", "It is about `ouroboros/loop.py`.", "INTRODUCED RULE, no file named.\n"),
    "08-long.md": ("Long", "What it is for.", "## Large\n\n`ouroboros/loop.py` at length.\n" + "A sentence more.\n" * 40 + "\n## Small\n\nSMALL RULE.\n"),
}
TURNS, NAMES, PLAIN, INTRODUCED, LONG = (f"docs/development/{name}" for name in HANDBOOK if name[:2] not in ("04", "05"))
CORE = "docs/architecture/01-core.md"
# the least left first, whatever the size of the whole chapter; within a chapter its own order
REST = [f"{LONG}#Small", f"{INTRODUCED}#opening block 2", f"{PLAIN}#opening block 2", f"{PLAIN}#opening block 4",
        f"{TURNS}#Ending › Who waits", f"{TURNS}#Beside"]


@pytest.fixture
def body(tmp_path):
    files = {"BIBLE.md": "# Constitution\n\nP1.\n", "docs/CHECKLISTS_ARCHIVE.md": "# Archive\n\nNone.\n", "docs/DESIGN.md": "# Design\n\nPlain.\n",
             "docs/ARCHITECTURE.md": "# Body\n\nThe map.\n\n## Chapters\n\n- [Core](architecture/01-core.md)\n",
             CORE: "# Core\n\nThe core.\n\n## Loop\n\n`ouroboros/loop.py` runs.\n\n### Detail\n\nDETAIL, no file named.\n",
             "docs/DEVELOPMENT.md": "# Change\n\nHow.\n\n## Chapters\n\n" + "".join(f"- [{name}](development/{name})\n" for name in HANDBOOK),
             **{f"docs/development/{name}": f"# {title}\n\n{about}\n\n{text}" for name, (title, about, text) in HANDBOOK.items()}}
    for path, text in files.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(text, encoding="utf-8", newline="\n")

    def selection(window=1_000_000, delivery="packet"):
        return governance_context(tmp_path, surface="commit", touched_paths=["ouroboros/loop.py"], delivery=delivery,
                                  usable_window_tokens=window, checklist_section_text="## Change Review Checklist\n\n1. item\n")

    return selection


def _units(context) -> list[str]:
    return [title for title, _text in context.inline_sections if title.startswith(("docs/development/", "docs/architecture/01"))]


def _size(context) -> int:
    return context.tokens_estimate


def test_a_small_section_comes_with_what_introduces_it_what_it_announces_and_what_it_refers_to(body):
    context = body()
    protocol, *matched = _units(context)
    assert protocol == "docs/development/05-review-and-commit-protocol.md"
    # the words above a matched section before it; the subsections that a section naming the file announces after it
    assert matched.index(f"{TURNS}#Ending") < matched.index(f"{TURNS}#Ending › Who ends it")
    assert matched.index(f"{NAMES}#Listed") < matched.index(f"{NAMES}#Listed › First") < matched.index(f"{NAMES}#Listed › Second")
    assert matched[-1] == f"{TURNS}#What it may cost"  # referred to by its title, so after everything that was matched
    assert all(words in context.selected_inline for words in ("A turn ends once.", "FIRST ITEM.", "COST RULE"))
    assert f"{CORE}#Loop" in matched and "DETAIL" not in context.selected_inline  # a section of the map announces nothing
    assert not any(words in context.selected_inline for words in ("WAITING RULE", "APART RULE", "BESIDE RULE"))


def test_the_rest_of_the_matched_chapters_is_offered_and_never_missed(body):
    context = body()
    assert [path for path, _cost in context.rest] == REST and context.left_out == []
    whole = with_rest(context, 10**9, _size)
    assert _units(whole) == [*_units(context), *(path + REST_OF_A_CHAPTER for path in REST)]
    assert all(whole.selected_inline.count(words) == 1 for words in ("PLAIN FIRST", "PLAIN LAST", "INTRODUCED RULE", "SMALL RULE", "BESIDE RULE"))
    assert f"{INTRODUCED}#opening block 1" in _units(context.fallback)  # the ladder's last resort sends the introduction itself
    about = next(row["reason"] for row in context.manifest if row["path"] == INTRODUCED)
    assert about == "its introduction, in this index, names a touched file"


def test_the_rest_takes_only_what_the_packet_has_left(body):
    context = body()
    assert with_rest(context, _size(context), _size) is context  # a full packet stays as it is
    some = with_rest(context, _size(context) + context.rest[0][1], _size)
    assert _units(some) == [*_units(context), REST[0] + REST_OF_A_CHAPTER] and some.left_out == []
    joined = lambda held: _size(held) + len(_units(held))  # noqa: E731 - units together cost more than their own prices
    room = joined(context) + context.rest[0][1] + context.rest[1][1]
    assert _units(with_rest(context, room, joined)) == [*_units(context), REST[0] + REST_OF_A_CHAPTER]
    needed = sum(cost for _path, cost in context.share_admitted)
    tight = body(window=5 * (needed + 1))  # the share is a fifth of the window and used up: the packet's own room decides
    assert _units(tight) == _units(context) and _units(with_rest(tight, 10**9, _size)) == _units(with_rest(context, 10**9, _size))


def test_the_rest_costs_neither_a_file_nor_a_seat_that_holds_the_packet(body):
    """The gate's ladder takes the rest into a packet whose files already fit, and the seat with the least room to spare
    bounds it; one that cannot hold the packet anyway does not."""
    from ouroboros.tools.review_admission import fit_triad_prompt
    from ouroboros.utils import estimate_tokens

    context, files = body(), "/* a line of the changed file */\n" * 200
    price = estimate_tokens(context.selected_inline + context.navigation + files + "+one line")

    def send(limit, narrow):
        held = [context]

        def assemble(files_section, diff):
            return held[0].selected_inline + held[0].navigation + files_section + diff, 0
        assemble.governance, assemble.settle = (lambda: held[0]), (lambda chosen: held.__setitem__(0, chosen))
        prompt, _stable, error = fit_triad_prompt(["m/wide", "m/narrow"], assemble, files, "+one line", "a.py", ".", calibrated=limit,
                                                  compact_diff=lambda: "+one line", limits={"m/wide": 10**9, "m/narrow": narrow})
        assert not error and files in prompt and _units(held[0])[:len(_units(context))] == _units(context)
        return len(_units(held[0])) - len(_units(context)), estimate_tokens(prompt)

    assert send(price, price) == (0, price)
    room = price + context.rest[0][1] + 2
    assert send(10**9, room) == send(room, 10**9) == (1, send(room, room)[1]) and send(room, room)[1] <= room
    assert send(10**9, price - 1)[0] == len(REST)


def test_a_reader_with_tools_gets_the_matched_sections_and_opens_the_rest(body):
    """The handbook's sections of a packet, with an introduction that names the file, and none of the map's. The rest is not
    offered: it is told that a rule naming no file may bind it, and which matched sections found no room. Whole chapters, for
    one mention each, would make its brief a third larger."""
    context, packet = body(delivery="retrieving"), body()
    assert _units(context) == [path for path in _units(packet.fallback) if not path.startswith(CORE)]
    assert f"{INTRODUCED}#opening block 1" in _units(context) and "BESIDE RULE" not in context.selected_inline
    assert context.rest == [] and context.fallback is None and context.left_out == []
    told = "A rule that names no file can bind this change all the same"
    assert told in context.navigation and told not in packet.navigation and RETRIEVING_LEFT_OUT not in context.navigation
    tight = body(window=5 * sum(cost for _path, cost in context.share_admitted) - 5, delivery="retrieving")
    missing = tight.navigation.split(RETRIEVING_LEFT_OUT)[1].split(". Open each")[0]
    assert tight.left_out and all(f"`{path}`" in missing for path, _cost in tight.left_out)
    untouched = next(row for row in context.manifest if row["path"].endswith("04-other.md"))
    assert (untouched["disposition"], untouched["reason"]) == ("navigation", "no touched file mentioned") and untouched["chars"] > 0


def test_a_name_counts_only_for_its_own_file():
    own = "`README.md`, `a/README.md`, `../a/README.md`, `devtools/benchmarks/a/README.md`"
    assert mentions(own, touched_names(["devtools/benchmarks/a/README.md"])) == (1, 4)
    assert mentions("`devtools/e2e_live/README.md`, `b/README.md`, `OLD-README.md`", touched_names(["devtools/benchmarks/a/README.md"])) == (0, 0)
    assert mentions("`scripts/launcher.py`", touched_names(["launcher.py"])) == (0, 0)
    assert mentions("`.github/workflows/ci.yml` and `ci.yml`", touched_names([".github/workflows/ci.yml"])) == (1, 2)
