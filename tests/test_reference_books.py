"""One book source works for complete context and exact physical retrieval."""

from pathlib import Path

import pytest

from ouroboros.reference_books import compose_book, load_reference_book, overview_book, read_book_range


def sources():
    return {
        "docs/ARCHITECTURE.md": b"# Ouroboros v7.0.0\n\nThe body and its reasons.\n\n## Chapters\n\n- [Runtime](architecture/runtime.md)\n- [Memory][memory]\n\n[memory]: architecture/memory.md\n\n## See also\n\n[Not a member](outside.md)\n",
        "docs/architecture/runtime.md": b"# Runtime\n\nProcesses carry the work; this explains their lifetime.\n\n## Startup\n\nThe full startup mechanism.\n",
        "docs/architecture/memory.md": "# Memory\n\nПамять is continuous; details live in notes.\n\n## Sources\n\nThe full source mechanism.\n".encode(),
    }


def test_exact_source_composition_is_independent_of_checkout_and_reader(tmp_path):
    corpus = sources()
    for path, raw in corpus.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    disk = load_reference_book(tmp_path, "architecture")
    git_snapshot = load_reference_book(Path("/different/checkout"), "architecture", corpus.__getitem__)
    expected = b"\n\n".join(corpus[p] for p in corpus).decode()
    assert compose_book(disk) == compose_book(git_snapshot) == expected
    assert compose_book(disk).count("Processes carry the work") == 1
    assert str(tmp_path) not in compose_book(disk)
    assert disk.entrypoint.sha256 not in compose_book(disk)


def test_overview_is_authored_introduction_and_details_have_physical_addresses():
    book = load_reference_book(Path("unused"), "architecture", sources().__getitem__)
    view = overview_book(book)
    assert "Processes carry the work; this explains their lifetime." in view.text
    assert "Память is continuous; details live in notes." in view.text
    assert "The full startup mechanism" not in view.text
    assert view.text.count('read_file(root="system_repo", path=...)') == 1
    assert "physical Source path" in view.text
    assert "not complete chapters" in view.text
    assert not view.source_complete
    part = read_book_range(book, "docs/architecture/memory.md", 3, 1)
    assert part.text == "Память is continuous; details live in notes.\n"
    assert part.sources[0].path == "docs/architecture/memory.md"
    assert part.sources[0].span.start_line == part.sources[0].span.end_line == 3
    assert part.sources[0].sha256 == book.chapters[1].sha256
    assert not part.source_complete
    assert read_book_range(book, "docs/architecture/memory.md").source_complete
    with pytest.raises(ValueError, match="not a member"):
        read_book_range(book, "docs/outside.md")


@pytest.mark.parametrize("membership", [
    "- [Outside](../outside.md)",
    "- [Remote](https://example.com/a.md)",
    "- No link",
    "",
])
def test_incomplete_membership_never_returns_a_partial_full_book(membership):
    corpus = sources()
    corpus["docs/ARCHITECTURE.md"] = f"# Book\n\nPurpose.\n\n## Chapters\n\n{membership}\n".encode()
    with pytest.raises((ValueError, KeyError)):
        load_reference_book(Path("unused"), "architecture", corpus.__getitem__)


def test_missing_authored_preamble_is_not_generated_from_body():
    corpus = sources()
    corpus["docs/architecture/runtime.md"] = b"# Runtime\n\n## Startup\n\nBody is not an introduction.\n"
    with pytest.raises(ValueError, match="introductory paragraph"):
        load_reference_book(Path("unused"), "architecture", corpus.__getitem__)


def test_a_historical_monolith_revision_still_reads_as_one_complete_legacy_source():
    """The migration is forward-only; an exact older revision must still compose."""
    monolith = b"# Book\n\nOrientation.\n\n## Runtime\n\nProcesses carry the work.\n"
    book = load_reference_book(Path("unused"), "architecture", lambda _: monolith)
    assert book.legacy and not book.chapters
    assert compose_book(book).encode() == monolith
    view = overview_book(book)
    assert "docs/ARCHITECTURE.md" in view.text
    assert "Runtime" in view.text and not view.source_complete


@pytest.mark.parametrize("book_id,path", [
    ("architecture", "docs/ARCHITECTURE.md"),
    ("development", "docs/DEVELOPMENT.md"),
])
def test_current_production_books_are_chaptered_and_composition_covers_the_closure(book_id, path):
    root = Path(__file__).resolve().parents[1]
    book = load_reference_book(root, book_id)
    assert not book.legacy and book.chapters
    closure = (book.entrypoint, *book.chapters)
    composed = compose_book(book)
    for source in closure:
        # Every declared source, whole, exactly once: a composed book is the
        # complete book or it is a lie about coverage.
        assert composed.count(source.text) == 1, source.source_path
        assert source.source_path == path or source.source_path.startswith(f"docs/{book_id}/")
    assert len(composed) >= sum(len(source.text) for source in closure)
    view = overview_book(book)
    assert view.sources[0].path == path
    for chapter in book.chapters:
        # The compact view orients by authored introduction and addresses the
        # PHYSICAL chapter, never a line of the composed book.
        assert f"Source: `{chapter.source_path}`" in view.text
    assert not view.source_complete


def test_exact_bytes_memo_rereads_membership_and_mtime_restored_edits(tmp_path, monkeypatch):
    import os
    from ouroboros import reference_books as books

    corpus = sources()
    for path, raw in corpus.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    books._book_source.cache_clear()
    parsed, read = [], []
    original = books.parse_markdown_source
    def parse(raw, path):
        parsed.append(path)
        return original(raw, path)
    def reader(path):
        read.append(path)
        return (tmp_path / path).read_bytes()
    monkeypatch.setattr(books, "parse_markdown_source", parse)
    cold = load_reference_book(tmp_path, "architecture", reader)
    assert load_reference_book(tmp_path, "architecture", reader) == cold
    assert len(parsed) == 3 and len(read) == 6
    chapter = tmp_path / "docs/architecture/runtime.md"
    stamp = chapter.stat()
    chapter.write_bytes(chapter.read_bytes().replace(b"full startup", b"next startup"))
    os.utime(chapter, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    edited = load_reference_book(tmp_path, "architecture", reader)
    assert edited != cold and "next startup" in compose_book(edited) and len(parsed) == 4
    entry = tmp_path / "docs/ARCHITECTURE.md"
    entry.write_bytes(entry.read_bytes().replace(b"- [Memory][memory]\n", b""))
    assert len(load_reference_book(tmp_path, "architecture", reader).chapters) == 1
    chapter.unlink()
    with pytest.raises(OSError):
        load_reference_book(tmp_path, "architecture", reader)
    assert books._book_source.cache_info().maxsize == 64


def test_book_memo_does_not_share_mutable_frontmatter():
    corpus = sources()
    path = "docs/architecture/runtime.md"
    corpus[path] = b"---\nlabels: [original]\n---\n" + corpus[path]
    first = load_reference_book(Path("unused"), "architecture", corpus.__getitem__)
    first.chapters[0].frontmatter["labels"].append("reader edit")
    second = load_reference_book(Path("unused"), "architecture", corpus.__getitem__)
    assert second.chapters[0].frontmatter == {"labels": ["original"]}


@pytest.mark.parametrize(("stem", "title", "said"), [
    ("14-build-and-ci", "Build & CI", ""), ("change", "Change", ""),
    ("03-size", "Size, stores, views", "stores, views"), ("01-review", "Review: R&D", "R&D"),
    ("01-review", "Review protocol", "Review protocol"), ("change", "Changes", "Changes"), ("change", "Rework", "Rework")])
def test_the_handbook_list_adds_only_what_a_title_says_beyond_its_file_name(stem, title, said):
    """The Body Map lists a handbook chapter by its file's name; a title that repeats the name is not said twice, and
    a title that says anything else reaches the mind unchanged."""
    from ouroboros.markdown_source import parse_markdown_source
    from ouroboros.reference_books import _title_beyond_name

    chapter = parse_markdown_source(f"# {title}\n\nWhat it holds.\n".encode("utf-8"), f"docs/development/{stem}.md")
    assert _title_beyond_name(chapter) == said
