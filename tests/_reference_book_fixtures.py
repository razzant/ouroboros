"""Shared source text for reference-book balance and context-view tests.

Keep these fixtures outside test modules so tests can reuse the same book shape
without creating a test-to-test import dependency.
"""

from __future__ import annotations

from ouroboros.memory_view_job import canonical_view
import json
import pathlib
import subprocess

from ouroboros.reference_books import BOOK_ENTRYPOINTS

CHAPTER = "docs/architecture/01-one.md"
ENTRY = "# Architecture\n\nThe map.\n\n## Chapters\n\n- [One](architecture/01-one.md)\n"
BODY = "# One\n\nThe first chapter.\n\nP1 honest and long enough to shorten.\n"


def _git(root: pathlib.Path, *args: str) -> str:
    return subprocess.check_output(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                                   cwd=root).decode("utf-8").strip()


def _book_repo(root: pathlib.Path, *, official: bool = True) -> pathlib.Path:
    for path, text in {BOOK_ENTRYPOINTS["architecture"]: ENTRY, CHAPTER: BODY,
                       # every revision of this body renders a Body Map (``reference_books.map_renderer_at``)
                       "ouroboros/reference_books.py": "# the book contract\ndef body_map(): ...\n",
                       "ouroboros/loop.py": "x = 1\n",
                       "notes.md": "notes\n"}.items():
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_text(text, encoding="utf-8", newline="\n")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    if official:
        _git(root, "remote", "add", "canonical", "https://github.com/razzant/ouroboros.git")
        _git(root, "update-ref", "refs/remotes/canonical/ouroboros", "HEAD")
    return root


def _registry(tmp_path: pathlib.Path, *, external: bool):
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    system = _book_repo(tmp_path / "system")
    drive = tmp_path / "drive"
    drive.mkdir()
    registry = ToolRegistry(repo_dir=system, drive_root=drive)
    if external:  # a user's own project that happens to carry the same docs layout
        project = _book_repo(tmp_path / "project")
        registry.set_context(ToolContext(repo_dir=system, system_repo_dir=system, drive_root=drive,
                                         workspace_root=project, workspace_mode="external"))
    return registry


def booked(core, root: pathlib.Path, *, headings: int = 150, body: str = "", development_title: str = "Change",
           readable: bool = True):
    """``core`` with two real chaptered books and the resident Body Map the real renderer gives them
    (``reference_books.body_map``): ``body_map`` whole and ``body_map_parts``, its parts and addresses, which a
    lowered frame shows with the Map's full text one retained read away (``context_layout.body_map_section``).
    The Architecture chapter's authored opening names ``headings`` mechanisms (``Mechanism {i}: its facts.``, each
    with ``body``), so they size the Map and stand only in its whole form; the Development chapter carries
    ``headings`` rules (``## Rule {i}``, each with ``body``), which only the whole handbook holds. The entrypoint's
    Reference Atlas gives the Map one Atlas row (``DESIGN.md``). ``readable`` false: the Map as an actor with no
    ``read_file`` for these addresses carries it, its reader line saying so (and so with no source of its own to
    point at where no retained text can be read back)."""
    from dataclasses import replace

    from ouroboros.reference_books import body_map, compose_book, load_reference_book

    repo = pathlib.Path(root) / "books"
    opening = "How the core works.\n" + "\n".join(f"Mechanism {i}: its facts. {body}".rstrip() for i in range(headings))
    for path, text in {
            "docs/ARCHITECTURE.md": ("# Body\n\nThe body map.\n\n## Chapters\n\n- [Core](architecture/core.md)\n\n"
                                     "## Reference Atlas\n\n- [DESIGN.md](DESIGN.md) — how the screens look.\n"),
            "docs/DEVELOPMENT.md": "# Engineering\n\nHow I change.\n\n## Chapters\n\n- [Change](development/change.md)\n",
            "docs/architecture/core.md": f"# Core\n\n{opening}\n\n## Manual\n\nThe engineering manual.\n",
            "docs/development/change.md": f"# {development_title}\n\nHow changes stay coherent.\n\n" + "".join(
                f"## Rule {i}\n\nIts practice. {body}\n\n" for i in range(headings))}.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text, encoding="utf-8", newline="\n")  # LF on every OS, as .gitattributes keeps books
    books = tuple(load_reference_book(repo, book_id) for book_id in ("architecture", "development"))
    view, parts = body_map(*books, readable=readable)
    return replace(core, reference_books=books, body_map=view.text, body_map_parts=parts,
                   development_md=compose_book(books[1]))


def map_saving(core) -> int:
    """What the Body Map of ``core`` saves at its parts and addresses beside a retained reader's receipt
    (``relocated_text``): the lawful step of a lowered frame (``section_floor.lowered_maps``)."""
    from ouroboros import context_layout, memory_floor
    from ouroboros.section_floor import relocated_text

    section = context_layout.body_map_section(core.body_map, core.body_map_parts, steppable=True)
    reader = f"read_file(root='artifact_store', path='source_handles/context_checkpoints/host-body_map-{'0' * 64}.md')"
    return memory_floor.view_tokens(section.full_text) - memory_floor.view_tokens(relocated_text(section, reader))


RESERVE = 65_536
RATIO = 1.25
SCHEMAS = [{"type": "function", "function": {"name": name, "description": "d", "parameters": {"type": "object"}}}
           for name in ("read_file", "enable_tools", "compact_context", "list_available_tools", *(f"x{i}" for i in range(40)))]


MAP_PARTS = ("## Body map (parts and addresses)\n\n- Core: `docs/architecture/core.md`\n\n"
             "Each reads with `read_file(root=\"system_repo\", path=...)`.")


def _core(root, *, required=False, book_tokens=40_000, assignment="Do the work.", memory=True,
          arch_words=4_000, page_chars=16_000):
    """A real capture shape over synthetic memory: pages, rows and task lines the floor can walk. ``arch_words`` sizes
    the resident Body Map; its parts and addresses are short, and the capture keeps a reader for its full text
    (``section_root``), so a frame the window lowered from Max may stand it at its parts (``section_floor.lowered_maps``)."""
    from ouroboros import context_fit as fit
    from tests import _memory_view_synthetic as syn

    lane = [*(syn.spoken(i, "ouroboros", 8_000) for i in range(2, 8)),
            {**syn.spoken(1, "human", 200), "owner_side": True, "immune": True}]
    snapshot = syn.snapshot(room_facts=syn.room("1", lane1=lane, lane2=6, legacy=4, legacy_chars=8_000),
                            story=syn.pages(12, page_chars), conversations=[syn.conversation(i) for i in range(4)], mark_count=2)
    return fit.ContextCore(
        base_prompt="SYSTEM", bible_md="BIBLE", body_map="## Body map\n\n" + "body " * arch_words,
        body_map_parts=MAP_PARTS if arch_words else "",
        development_md="# Development\n\n## Review\n\n" + "handbook " * (book_tokens * 4 // 9),
        semi_stable_text="IDENTITY", dynamic_text="", user_content_json=json.dumps(assignment),
        development_required=required, section_root=str(root), section_task_id="t",
        memory_view=canonical_view(snapshot) if memory else None)
