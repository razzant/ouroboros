"""Shared source text for reference-book balance and context-view tests.

Keep these fixtures outside test modules so tests can reuse the same book shape
without creating a test-to-test import dependency.
"""

from __future__ import annotations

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
                       "ouroboros/reference_books.py": "# the book contract\n", "ouroboros/loop.py": "x = 1\n",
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


def booked(core, root: pathlib.Path, *, headings: int = 150, body: str = "", development_title: str = "Change"):
    """``core`` with two real chaptered books: a Low frame shows each as its detailed map, a host section whose chapter
    list is one retained read away (``context_layout.book_map_section``); ``body`` sizes every section's text."""
    from dataclasses import replace

    from ouroboros.reference_books import compose_book, load_reference_book

    repo = pathlib.Path(root) / "books"
    for path, text in {
            "docs/ARCHITECTURE.md": "# Body\n\nThe body map.\n\n## Chapters\n\n- [Core](architecture/core.md)\n",
            "docs/DEVELOPMENT.md": "# Engineering\n\nHow I change.\n\n## Chapters\n\n- [Change](development/change.md)\n",
            "docs/architecture/core.md": "# Core\n\nHow the core works.\n\n" + "".join(
                f"## Mechanism {i}\n\nIts facts. {body}\n\n" for i in range(headings)),
            "docs/development/change.md": f"# {development_title}\n\nHow changes stay coherent.\n\n" + "".join(
                f"## Rule {i}\n\nIts practice. {body}\n\n" for i in range(headings))}.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text, encoding="utf-8", newline="\n")  # LF on every OS, as .gitattributes keeps books
    books = tuple(load_reference_book(repo, book_id) for book_id in ("architecture", "development"))
    return replace(core, reference_books=books, architecture_md=compose_book(books[0]), development_md=compose_book(books[1]))


def map_saving(book, section_id: str) -> int:
    """What one detailed map saves at its chapter list beside a retained reader's receipt (``relocated_text``)."""
    from ouroboros import context_layout, memory_floor
    from ouroboros.section_floor import relocated_text

    section = context_layout.book_map_section(book, section_id)
    reader = f"read_file(root='artifact_store', path='source_handles/context_checkpoints/host-{section_id}-{'0' * 64}.md')"
    return memory_floor.view_tokens(section.full_text) - memory_floor.view_tokens(relocated_text(section, reader))


RESERVE = 65_536
RATIO = 1.25
SCHEMAS = [{"type": "function", "function": {"name": name, "description": "d", "parameters": {"type": "object"}}}
           for name in ("read_file", "enable_tools", "compact_context", "list_available_tools", *(f"x{i}" for i in range(40)))]


def _core(root, *, required=False, subject=False, book_tokens=40_000, assignment="Do the work.", memory=True,
          arch_words=40_000, page_chars=16_000):
    """A real capture shape over synthetic memory: pages, rows and task lines the floor can walk."""
    from ouroboros import context_fit as fit, memory_view
    from tests import _memory_view_synthetic as syn

    lane = [*(syn.spoken(i, "ouroboros", 8_000) for i in range(2, 8)),
            {**syn.spoken(1, "human", 200), "owner_side": True, "immune": True}]
    snapshot = syn.snapshot(room_facts=syn.room("1", lane1=lane, lane2=6, legacy=4, legacy_chars=8_000),
                            story=syn.pages(12, page_chars), conversations=[syn.conversation(i) for i in range(4)], mark_count=2)
    return fit.ContextCore(
        base_prompt="SYSTEM", bible_md="BIBLE", architecture_md="# Architecture\n\n" + "body " * arch_words,
        development_md="# Development\n\n## Review\n\n" + "handbook " * (book_tokens * 4 // 9),
        semi_stable_text="IDENTITY", dynamic_text="", user_content_json=json.dumps(assignment),
        docs_need_development=subject, development_required=required, section_root=str(root), section_task_id="t",
        memory_view_json=memory_view.snapshot_json(snapshot) if memory else "")
