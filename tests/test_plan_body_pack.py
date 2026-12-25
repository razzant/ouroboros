"""A body plan's governance as each seat of one real ask receives it (``ouroboros/tools/plan_body_pack.py``): the declared
paths of the stored revision choose the chapters, a packet seat carries what its own window holds, and what it did not
get stands in the packet and on that seat's row, where the plan's author reads it. The choice itself is held against the
real books in ``tests/test_reference_book_pack_assembly.py``."""

from dataclasses import replace

import pytest

from ouroboros import reviewer_window
from ouroboros.reviewer_window import SizedWindow
from tests._plan_harness import CLEAN, _record, _slots
from tests._plan_harness import harness as _plan_harness
from tests._plan_tool_calls import _call, _write
from tests._review_substrate_shared import user_text as _user_text

harness = _plan_harness

OWNER = "docs/architecture/05-loop.md"
BOOKS = {
    "docs/ARCHITECTURE.md": ("# Body\n\nThe map.\n\n## Chapters\n\n- [5. Loop](architecture/05-loop.md)\n- [6. Other](architecture/06-other.md)\n"
                             "- [10. Key Invariants](architecture/10-key-invariants.md)\n"
                             "- [11. Frozen Contracts](architecture/11-frozen-contracts-v1.md)\n"),
    OWNER: "# 5. Loop\n\nHow a turn runs.\n\n## Turns\n\n" + "A turn ends once, and only its owner ends it.\n" * 4_000,
    "docs/architecture/06-other.md": "# 6. Other\n\nAnother part.\n\n## Beside\n\nIt calls `ouroboros/loop.py` twice, for the price in \"What it costs\".\n\n"
                                      "## What it costs\n\nTHE PRICE OF A CALL.\n\n## Apart\n\nNOT NEEDED.\n",
    "docs/architecture/10-key-invariants.md": "# 10. Key Invariants\n\nThe rules.\n\n1. ONE OWNER RULE.\n" + "A reason stands beside its rule.\n" * 1_000,
    "docs/architecture/11-frozen-contracts-v1.md": "# 11. Frozen Contracts\n\nThe contracts.\n\n## Shapes\n\nA FROZEN SHAPE.\n",
    "docs/DEVELOPMENT.md": "# Change\n\nHow.\n\n## Chapters\n\n- [Naming](development/01-naming.md)\n",
    "docs/development/01-naming.md": "# Naming\n\nPlain names.\n",
    "ouroboros/domains.toml": ('[domains]\nD01 = "Core"\n\n[references]\nD01 = ["docs/architecture/05-loop.md"]\n\n'
                               '[modules]\n"ouroboros/loop.py" = "D01"\n'),
}
OWNED = f"## `{OWNER}`: owns 1 of the declared files"
BESIDE = '## `docs/architecture/06-other.md`, section "Beside": mentions 1 touched file(s), 1 time(s)'


@pytest.fixture
def council(harness, monkeypatch):
    """Two packet seats whose windows differ, and one that reads by itself."""
    for path, text in BOOKS.items():
        (harness.system / path).parent.mkdir(parents=True, exist_ok=True)
        (harness.system / path).write_text(text, encoding="utf-8", newline="\n")
    windows = {"m/wide": 1_000_000, "m/narrow": 64_000}
    monkeypatch.setattr(reviewer_window, "reviewer_context_window",
                        lambda model, **_binding: SizedWindow(windows.get(model, 1_000_000)))
    wide, narrow, reader = _slots(("wide", "m/wide"), ("narrow", "m/narrow"), ("reader", "m/reader"))
    harness.state["slots"] = [wide, narrow, replace(reader, native_retrieval_override=True)]
    return harness


def test_each_seat_gets_the_chapters_of_the_declared_file_as_its_own_window_holds_them(council):
    substrate = council.install({"wide": CLEAN, "narrow": CLEAN, "reader": CLEAN})
    ctx = council.make_ctx(active_workspace=False)
    answer, result = _write(ctx, affected_paths=["ouroboros/loop.py"], ask="council")
    assert result.status == "ok", answer
    request = substrate.calls[0]["request"]
    assert [slot.slot_id for slot in substrate.calls[0]["slots"]] == ["wide", "narrow", "reader"]  # nobody was refused
    wide, narrow = (_user_text(request.slot_messages[seat][0]["content"]) for seat in ("wide", "narrow"))
    for text in (wide, narrow):  # what every plan for the body is held to, the one section that names the file, what that refers to
        assert all(text.count(piece) == 1 for piece in ("ONE OWNER RULE.", "A FROZEN SHAPE.", BESIDE, "THE PRICE OF A CALL."))
        assert "NOT NEEDED." not in text
        assert "\n13-15 Apart\n" in text  # an index with lines: the seat names the ones it lacks, the author attaches them
    assert wide.count(OWNED) == 1 and "Left out of this packet" not in wide
    assert OWNED not in narrow and f"Left out of this packet for room: `{OWNER}`." in narrow
    rows = {row["seat_id"]: row for row in _record(council)["asks"][0]["participants"]}
    assert rows["narrow"]["books_left_out"] == [f"`{OWNER}`"] and "books_left_out" not in rows["wide"]
    read, _result = _call(ctx)
    assert read.count(f"[did not get, for room: `{OWNER}`]") == 1  # the author sees it as the host's fact

    task = request.slot_session_tasks["reader"]
    ordered = [council.system / path for path in ("BIBLE.md", *(p for p in BOOKS if p.split("/")[-1][:2] in ("10", "11")))]
    assert all(f"- `{path.resolve()}`" in task for path in ordered) and f"- `{(council.system / OWNER).resolve()}`: owns 1" in task
    assert "ONE OWNER RULE." not in task
    reading = sum(len(path.read_text(encoding="utf-8")) for path in ordered)
    assert request.policy["native_mandatory_read_chars"] >= reading  # the room its conversation gives up is the ordered reading


def test_a_long_talk_never_takes_the_chapters_from_a_continued_seat(council, monkeypatch):
    """The second question leaves no room for the first one beside the chapters: the seat goes out fresh with the same
    pack, byte for byte, and never keeps the old talk in place of the rules."""
    monkeypatch.setattr(reviewer_window, "reviewer_context_window", lambda _model, **_binding: SizedWindow(220_000))
    substrate = council.install({"wide": CLEAN})
    ctx = council.make_ctx(active_workspace=False)
    _write(ctx, affected_paths=["ouroboros/loop.py"], ask=["wide"], reason="one module", message="first " + "a" * 80_000)
    _call(ctx, ask=["wide"], message="second " + "b" * 80_000)
    first, second = (call["request"].slot_messages["wide"] for call in substrate.calls)
    assert _user_text(first[0]["content"]) == _user_text(second[0]["content"]) and OWNED in _user_text(second[0]["content"])
    assert "a" * 1_000 in _user_text(first[-1]["content"]) and "b" * 1_000 in _user_text(second[-1]["content"])


def test_a_later_revision_that_declares_another_file_changes_what_the_council_reads(council):
    substrate = council.install({"wide": CLEAN, "narrow": CLEAN, "reader": CLEAN})
    ctx = council.make_ctx(active_workspace=False)
    _write(ctx, affected_paths=["docs/architecture/06-other.md"], ask="council")
    _call(ctx, affected_paths=["ouroboros/loop.py"], ask=["wide"])
    first, second = (_user_text(call["request"].slot_messages["wide"][0]["content"]) for call in substrate.calls)
    assert "## `docs/architecture/06-other.md`: owns 1 of the declared files" in first and OWNED not in first
    assert OWNED in second and "NOT NEEDED." not in second
    shared = first[:first.index("## What the books say about the files this plan declares")]
    assert second.startswith(shared)  # what every plan carries stays one cached prefix


@pytest.mark.parametrize("lacks, says", [
    ("ouroboros/domains.toml", "The table of owning chapters could not be read"),
    ("docs/development/01-naming.md", "The engineering handbook `docs/DEVELOPMENT.md` could not be assembled"),
    ("docs/architecture/10-key-invariants.md", "This body's Architecture holds no `docs/architecture/10-key-invariants.md`."),
])
def test_an_install_whose_books_lack_something_is_asked_and_told(council, lacks, says):
    (council.system / lacks).unlink()
    entry = council.system / "docs/ARCHITECTURE.md"
    if lacks.startswith("docs/architecture/"):  # another body's book: it never listed that chapter
        entry.write_text("".join(line for line in entry.read_text(encoding="utf-8").splitlines(True) if "10-key" not in line),
                         encoding="utf-8", newline="\n")
    substrate = council.install({"wide": CLEAN, "narrow": CLEAN, "reader": CLEAN})
    _write(council.make_ctx(active_workspace=False), affected_paths=["ouroboros/loop.py"], ask="council")
    request = substrate.calls[0]["request"]
    wide, reader = _user_text(request.slot_messages["wide"][0]["content"]), request.slot_session_tasks["reader"]
    assert says in wide and says in reader
    assert "A FROZEN SHAPE." in wide and "11-frozen-contracts-v1.md`: every plan for the body is held to it" in reader


def test_an_ask_whose_book_cannot_be_assembled_calls_nobody_and_writes_nothing(council):
    (council.system / OWNER).unlink()
    substrate = council.install({})
    ctx = council.make_ctx(active_workspace=False)
    _call(ctx, goal="Ship it", done_when=[{"id": "c1", "claim": "it ships", "support": "run it"}],
          affected_paths=["ouroboros/loop.py"], plan="One step.")
    text, _result = _call(ctx, ask="council")
    assert "PLAN_ASK_PACK_INCOMPLETE" in text and "could not be assembled" in text
    assert substrate.calls == [] and _record(council)["asks"] == []


def test_a_window_too_small_for_what_every_plan_is_held_to_is_refused_and_shrinks_nobody(council, monkeypatch):
    monkeypatch.setattr(reviewer_window, "reviewer_context_window",
                        lambda model, **_binding: SizedWindow(8_000 if model == "m/narrow" else 1_000_000))
    substrate = council.install({"wide": CLEAN, "reader": CLEAN})
    _write(council.make_ctx(active_workspace=False), affected_paths=["ouroboros/loop.py"], ask="council")
    assert [slot.slot_id for slot in substrate.calls[0]["slots"]] == ["wide", "reader"]
    assert OWNED in _user_text(substrate.calls[0]["request"].slot_messages["wide"][0]["content"])
    row = next(row for row in _record(council)["asks"][0]["participants"] if row["seat_id"] == "narrow")
    assert "preflight_oversize" in str(row)
