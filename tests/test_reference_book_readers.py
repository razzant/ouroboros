"""A relocated chapter must be read exactly as the monolith it came out of.

The split turned one physical governance file into an entrypoint plus chapters.
Every reader that used to get ~1 MB of prose from one `read_text()` now gets a
membership list unless it asks for the BOOK, and every predicate keyed on the
path used to answer for the whole corpus with one exact string. This module
pins the four places that difference is load-bearing: the full-book loader, the
canonical-corpus predicate, the pack's duplicate suppression, and the
untruncated-read guarantee -- plus the documentation gate, which must accept the
chapter that actually documents a new module.
"""

import pathlib

import pytest

from ouroboros.reference_books import BOOK_ENTRYPOINTS, book_entrypoint_for, book_path_role

REPO = pathlib.Path(__file__).resolve().parents[1]


def _chaptered_corpus(root: pathlib.Path, *, body: str = "The exact chapter body.\n") -> dict:
    files = {}
    for book_id, entrypoint in BOOK_ENTRYPOINTS.items():
        files[entrypoint] = (
            f"# {book_id.title()}\n\nThe authored orientation.\n\n## Chapters\n\n"
            f"- [Only chapter]({book_id}/only.md)\n"
        )
        files[f"docs/{book_id}/only.md"] = f"# Only chapter\n\nWhy it exists.\n\n## Detail\n\n{body}"
    for rel, text in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return files


# --- path role -------------------------------------------------------------

@pytest.mark.parametrize("path,role", [
    ("docs/ARCHITECTURE.md", "entrypoint"),
    ("docs/architecture/06-1-loop-tools-and-safety.md", "chapter"),
    ("docs/reference-books-migration.md", ""),
    ("docs/CHECKLISTS.md", ""),
    ("docs/architecture/notes.txt", ""),
    ("", ""),
])
def test_book_path_role_answers_by_shape_without_reading_the_tree(path, role):
    assert book_path_role(path) == role


def test_book_entrypoint_for_maps_a_chapter_back_to_its_own_book():
    assert book_entrypoint_for("docs/development/09-process-custody-rule.md") == "docs/DEVELOPMENT.md"
    assert book_entrypoint_for("docs/ARCHITECTURE.md") == "docs/ARCHITECTURE.md"
    assert book_entrypoint_for("BIBLE.md") == ""


# --- the full-book loader --------------------------------------------------

def test_load_governance_doc_delivers_the_composed_book_not_the_membership_page(tmp_path):
    from ouroboros.tools.review_helpers import load_governance_doc

    _chaptered_corpus(tmp_path, body="THE-ONLY-CHAPTER-BODY\n")
    for entrypoint in BOOK_ENTRYPOINTS.values():
        text = load_governance_doc(tmp_path, entrypoint)
        assert "THE-ONLY-CHAPTER-BODY" in text, entrypoint
        assert "## Chapters" in text, entrypoint
    # A non-book governance document is untouched by the book branch.
    (tmp_path / "BIBLE.md").write_text("# Constitution\n", encoding="utf-8")
    assert load_governance_doc(tmp_path, "BIBLE.md") == "# Constitution\n"


def test_an_unassemblable_book_is_a_named_omission_not_a_short_entrypoint(tmp_path):
    from ouroboros.tools.review_helpers import load_governance_doc

    _chaptered_corpus(tmp_path)
    (tmp_path / "docs/architecture/only.md").unlink()
    explicit = load_governance_doc(tmp_path, "docs/ARCHITECTURE.md")
    assert "OMISSION" in explicit and "only.md" in explicit, explicit
    assert "## Chapters" not in explicit, "a failure must not look like a delivered book"
    assert load_governance_doc(tmp_path, "docs/ARCHITECTURE.md", on_missing="silent") == ""


def test_the_live_books_reach_the_packed_review_surfaces_whole():
    from ouroboros.reference_books import compose_book, load_reference_book
    from ouroboros.tools.review_helpers import load_governance_doc

    for book_id, entrypoint in BOOK_ENTRYPOINTS.items():
        book = load_reference_book(REPO, book_id)
        delivered = load_governance_doc(REPO, entrypoint)
        assert delivered == compose_book(book)
        assert len(delivered) > 10 * len(book.entrypoint.text)


# --- the canonical corpus --------------------------------------------------

def test_a_chapter_is_canonical_exactly_as_its_entrypoint_was(tmp_path):
    from ouroboros.tools.review_helpers import (
        canonical_governance_sources,
        is_canonical_governance_path,
    )

    assert is_canonical_governance_path("docs/architecture/06-1-loop-tools-and-safety.md")
    assert is_canonical_governance_path("docs/DEVELOPMENT.md")
    assert not is_canonical_governance_path("docs/reference-books-migration.md")

    _chaptered_corpus(tmp_path)
    (tmp_path / "BIBLE.md").write_text("# Constitution\n", encoding="utf-8")
    sources = canonical_governance_sources(tmp_path)
    assert "docs/architecture/only.md" in sources and "docs/development/only.md" in sources
    assert "BIBLE.md" in sources
    assert "docs/CHECKLISTS.md" not in sources, "an absent document is not claimed"
    assert len(sources) == len(set(sources))


def test_an_unreadable_book_contributes_its_entrypoint_alone(tmp_path):
    from ouroboros.tools.review_helpers import canonical_governance_sources

    _chaptered_corpus(tmp_path)
    (tmp_path / "docs/development/only.md").unlink()
    sources = canonical_governance_sources(tmp_path)
    assert "docs/DEVELOPMENT.md" in sources
    assert not any(s.startswith("docs/development/") for s in sources), (
        "a book that cannot be read must not widen the claimed coverage"
    )


# --- pack duplicate suppression -------------------------------------------

def test_a_touched_chapter_is_withheld_when_the_prefix_carries_its_book(tmp_path):
    from ouroboros.tools.review_file_pack import triad_pack_exclusions
    from ouroboros.tools.review_helpers import load_governance_doc

    _chaptered_corpus(tmp_path)
    composed = load_governance_doc(tmp_path, "docs/ARCHITECTURE.md")
    touched = ["docs/architecture/only.md", "docs/development/only.md"]
    excluded, note = triad_pack_exclusions(
        tmp_path, touched, prefix_texts={"docs/ARCHITECTURE.md": composed},
    )
    assert "docs/architecture/only.md" in excluded
    assert "docs/development/only.md" not in excluded, (
        "only the book whose composed copy IS in the prefix may be withheld"
    )
    assert "docs/architecture/only.md" in note

    # A chapter edited after the prefix was rendered keeps its full text.
    (tmp_path / "docs/architecture/only.md").write_text(
        "# Only chapter\n\nWhy it exists.\n\n## Detail\n\nEdited after the prefix.\n",
        encoding="utf-8",
    )
    excluded_after, _ = triad_pack_exclusions(
        tmp_path, touched, prefix_texts={"docs/ARCHITECTURE.md": composed},
    )
    assert "docs/architecture/only.md" not in excluded_after


_PROTOCOL = "# Review & Commit Protocol\n\nThe gate.\n\n### Release sync\n\nCarriers follow VERSION.\n"


@pytest.mark.parametrize("candidate,withheld", [
    (_PROTOCOL, True),
    (_PROTOCOL.replace("\n", "\r\n"), True),
    (_PROTOCOL[: _PROTOCOL.index("### Release sync")], False),
], ids=["equal", "crlf-checkout", "cut-short"])
def test_a_chapter_the_prefix_carries_under_its_own_path_is_withheld_only_when_equal(tmp_path, candidate, withheld):
    """A body packet's governance prefix inlines the installed review protocol under the chapter's own path: a whole
    document there, so only equal text duplicates it, a CRLF checkout of it included. A candidate that cut the chapter
    short sits inside that copy without being it; withheld, the reviewer would lose the candidate's snapshot and be
    told the cut chapter is byte-identical to the copy it reads (#4922)."""
    from ouroboros.tools.governance_context import REVIEW_PROTOCOL_CHAPTER as chapter
    from ouroboros.tools.review_file_pack import triad_pack_exclusions

    (tmp_path / chapter).parent.mkdir(parents=True)
    (tmp_path / chapter).write_bytes(candidate.encode("utf-8"))
    excluded, note = triad_pack_exclusions(tmp_path, [chapter], prefix_texts={chapter: _PROTOCOL})
    assert (chapter in excluded, chapter in note) == (withheld, withheld)


# --- the documentation gate ------------------------------------------------

def test_the_new_module_gate_asks_the_map_row_and_never_a_chapter_edit(monkeypatch, tmp_path):
    """A new module owes what makes it a row of the map (its ``[modules]`` entry and a docstring lead). No chapter
    edit is demanded and none stands in for the row: whether the owning manual says enough is the reviewer's
    judgment, which the diff pulse serves by naming that manual (BIBLE P3; ``tests/test_diff_pulse.py``)."""
    from ouroboros import commit_admission
    from ouroboros.tools import review

    # Synthetic staged paths need matching synthetic blobs. Reading the actual
    # checkout's index makes this unit test depend on an in-flight version bump.
    values = {"VERSION": "1.2.3\n", "docs/ARCHITECTURE.md": "# Ouroboros v1.2.3 — Architecture\n",
              "ouroboros/brand_new_owner.py": '"""What the new owner is for."""\n',
              "ouroboros/domains.toml": '[domains]\nD01 = "Core"\n\n[modules]\n'}
    monkeypatch.setattr(review, "_git_show_staged", lambda repo, path: values.get(path))
    monkeypatch.setattr(commit_admission, "_head_text", lambda repo, path: values.get(path))
    staged = "A  ouroboros/brand_new_owner.py\n"
    for documented in ("", "M  docs/ARCHITECTURE.md\n", "M  docs/architecture/01-high-level-architecture.md\n"):
        blocked = review._preflight_check("add an owner", staged + documented, tmp_path)
        assert blocked and "no `[modules]` row" in blocked and "Architecture book" not in blocked, documented

    values["ouroboros/domains.toml"] += '"ouroboros/brand_new_owner.py" = "D01"\n'
    assert review._preflight_check("add an owner", staged, tmp_path) is None, "the row and the docstring are all it owes"


# --- chapter reads under the measured first show ---------------------------

def test_a_chapter_read_is_an_ordinary_result_under_the_measured_frame(tmp_path):
    """The books stay whole where they are REQUIRED (the system prompt), while a
    tool READ of a chapter is a result like any other -- whole when the measured
    frame holds it, a head+tail range with its exact source when it does not. No
    path class decides that."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.tool_capabilities import requested_result_view
    from ouroboros.tool_result_delivery import RECOVER_PAGEABLE, RESULT_VIEW_MARKER
    from tests._tool_result_delivery_shared import first_show

    oversized = "x" * 85_000 + "\nLAST LINE"
    for rel in ("docs/architecture/06-1-loop-tools-and-safety.md", "docs/development/06-rules-by-change-class.md",
                "docs/reference-books-migration.md"):
        args = {"path": rel}
        assert requested_result_view(args) is None  # a plain read asks for no particular form
        assert first_show(tmp_path, "read_file", oversized, args, window=200_000)["result"] == oversized, rel
        row = first_show(tmp_path, "read_file", oversized, args, window=20_000)
        view = row["result"]
        assert row["result_partial"] is True and len(view) < len(oversized), rel
        assert "LAST LINE" in view and RESULT_VIEW_MARKER in view and RECOVER_PAGEABLE in view, rel
        assert read_actor_source_bytes(tmp_path, "first-show", row["result_source_ref"]).decode() == oversized, rel


def test_a_chapter_larger_than_its_frame_gets_a_range_never_a_silent_cut(tmp_path):
    """A chapter read is whole only under a frame that actually holds it: a frame
    smaller than the largest chapter receives a range with its next cursor, never a
    silent cut, so range delivery stays load-bearing. Whether every chapter fits one
    default read is the size lane's own test (``tests/test_reference_book_budgets.py``);
    here that band's two numbers are pinned to the reader's own."""
    from ouroboros.reference_books import load_reference_book
    from ouroboros.tool_capabilities import TOOL_RESULT_LIMITS
    from ouroboros.tool_result_delivery import RESULT_VIEW_MARKER
    from tests._tool_result_delivery_shared import first_show

    from ouroboros import reference_books
    from ouroboros.tools.registry import ToolRegistry

    # The chapter band of the size rule is the default read itself: its two numbers are the tool's own.
    read_file = next(row for row in ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data").schemas() if row["function"]["name"] == "read_file")
    assert reference_books.CHAPTER_READ_LINES == read_file["function"]["parameters"]["properties"]["max_lines"]["default"]
    assert reference_books.CHAPTER_READ_CHARS == TOOL_RESULT_LIMITS["read_file"]
    chapters = [chapter for book_id in BOOK_ENTRYPOINTS for chapter in load_reference_book(REPO, book_id).chapters]
    for chapter in chapters:
        assert book_path_role(chapter.source_path) == "chapter"
    largest = max(chapters, key=lambda chapter: len(chapter.raw))
    text = largest.raw.decode("utf-8")
    row = first_show(tmp_path, "read_file", text, {"path": largest.source_path}, window=20_000)
    assert row["result_partial"] is True and len(row["result"]) < len(text) and RESULT_VIEW_MARKER in row["result"]
    (start, end), = row["result_source_view"]["omitted_ranges"]
    cursor = row["result_source_view"]["read_omitted"]
    assert (cursor["tool"], cursor["start_char"], cursor["max_chars"]) == ("read_file", start, end - start)


# --- the mandatory-read corpus --------------------------------------------

def test_the_governance_tiers_account_for_the_chapters_not_the_membership_page():
    """A reviewer budgeted for a book must be budgeted for its CHAPTERS: the
    governance tiers select, measure and disclose chapter sources, so an
    entrypoint's own membership page never stands in for the book it lists."""
    from ouroboros.reference_books import book_path_role
    from ouroboros.tools.governance_context import governance_context

    rows = {row["path"]: row for row in governance_context(
        REPO, surface="preflight", touched_paths=["ouroboros/loop.py"], delivery="retrieving").manifest}
    entrypoints = sum(len((REPO / rel).read_text(encoding="utf-8"))
                      for rel in BOOK_ENTRYPOINTS.values())
    chapters = [row for path, row in rows.items() if book_path_role(path) == "chapter"]
    measured = sum(int(row["chars"]) for row in chapters)
    assert measured > 20 * entrypoints, (
        f"measured {measured} of chapters against {entrypoints} of membership"
    )
    for rel in BOOK_ENTRYPOINTS.values():
        assert rows[rel]["disposition"] == "navigation", rel


# --- physical reference and coverage readers -------------------------------

def test_the_triad_session_task_addresses_chapters_never_the_membership_page():
    """A session receives no assembled evidence, so its map IS its addressing.
    Built from the supplied composed text against the entrypoint path it would
    hand out offsets into a 20-line file."""
    from ouroboros.tools.review_helpers import load_governance_doc
    from ouroboros.tools.review_subject import build_triad_session_task

    sections = dict(
        goal_section="## Goal\n\nx", scope_section="## Scope\n\nx",
        checklist_section="## Checklist\n\nx", rebuttal_section="",
        review_history_section="",
        dev_guide_text=load_governance_doc(REPO, "docs/DEVELOPMENT.md"),
        architecture_text=load_governance_doc(REPO, "docs/ARCHITECTURE.md"),
    )
    with_book = build_triad_session_task(governance_repo_dir=REPO, **sections)
    assert "Source: `docs/architecture/06-1-loop-tools-and-safety.md`" in with_book
    assert "Source: `docs/development/14-build-and-ci.md`" in with_book
    assert "## ARCHITECTURE.md (navigation map)" not in with_book

    # No governance root: an explicitly historical or synthetic input is still
    # mapped, as the one source it was handed.
    without = build_triad_session_task(**sections)
    assert "## ARCHITECTURE.md (navigation map)" in without


def test_the_scope_session_governance_map_addresses_chapters():
    from ouroboros.tools.governance_context import governance_context

    maps = governance_context(
        REPO, surface="scope", touched_paths=(), delivery="retrieving",
        checklist_section_text="(scope checklist)").navigation
    assert "Source: `docs/architecture/10-key-invariants.md`" in maps
    # The checklist book arrives as its applicable section plus a pointer to the
    # rest, so the navigation names it without mapping it.
    assert "`docs/CHECKLISTS.md` — the complete checklist book" in maps


def test_a_crlf_checkout_still_withholds_the_chapter_its_composed_book_carries(tmp_path):
    """Windows: a checkout that rewrote the chapter files with CRLF (no LF pin, or a
    fixture written with the platform newline) composes the book from those exact
    bytes, so the pack's duplicate check must compare the touched chapter's exact
    bytes too — a newline-translating read never finds it inside the composition."""
    from ouroboros.tools.review_file_pack import triad_pack_exclusions
    from ouroboros.tools.review_helpers import load_governance_doc

    files = _chaptered_corpus(tmp_path)
    for rel, text in files.items():
        (tmp_path / rel).write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    composed = load_governance_doc(tmp_path, "docs/ARCHITECTURE.md")
    assert composed == "\n\n".join(
        files[rel].replace("\n", "\r\n") for rel in ("docs/ARCHITECTURE.md", "docs/architecture/only.md")
    )
    excluded, _note = triad_pack_exclusions(
        tmp_path, ["docs/architecture/only.md"], prefix_texts={"docs/ARCHITECTURE.md": composed},
    )
    assert "docs/architecture/only.md" in excluded
    # A plain document's prefix copy came through a newline-translating read:
    # the CRLF file on disk is still the same text and is still withheld.
    (tmp_path / "BIBLE.md").write_bytes(b"# Constitution\r\nOne law.\r\n")
    excluded, _note = triad_pack_exclusions(
        tmp_path, ["BIBLE.md"], prefix_texts={"BIBLE.md": "# Constitution\nOne law.\n"},
    )
    assert "BIBLE.md" in excluded
