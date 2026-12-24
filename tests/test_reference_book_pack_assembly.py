"""Packet assembly on the REAL chaptered tree, with no model call.

The unit cutover can be green while an assembled packet is still wrong: a prompt
builder that received a membership page produces a packet that looks complete
and carries none of the book. A body plan's packet is the surface where that
would ship — it carries whole chapters of a reference book, chosen by the files
the plan declares — and it is asserted against the actual chapters in this
repository rather than a synthetic corpus, because the synthetic corpora are
exactly what hid the regression.

No provider is contacted: the prompt builders are pure assembly.
"""

import pathlib

import pytest

from ouroboros.reference_books import BOOK_ENTRYPOINTS, load_reference_book

REPO = pathlib.Path(__file__).resolve().parents[1]


def _chapter_tails() -> dict[str, str]:
    """The last 200 chars of every chapter: a needle no other file carries."""
    tails = {}
    for book_id in BOOK_ENTRYPOINTS:
        for chapter in load_reference_book(REPO, book_id).chapters:
            tails[chapter.source_path] = chapter.text[-200:]
    return tails


# A real change (December 2026) whose critic without tools missed a rule of its own chapter: no authored section names
# these files, only the module directory's lines do, and ``ouroboros/domains.toml`` knows which chapter owns them.
RESTORE = ["ouroboros/tools/git.py", "ouroboros/tools/git_vcs_ops.py"]
CONTRACTS = ["docs/architecture/10-key-invariants.md", "docs/architecture/11-frozen-contracts-v1.md"]
OWNER = "docs/architecture/08-git-branching-ci-and-build.md"


def _carried(prompt: str) -> list[str]:
    return [path for path, tail in _chapter_tails().items() if tail in prompt]


def test_a_body_plan_packet_carries_the_chapters_its_files_need_and_names_every_other():
    from ouroboros.tools import plan_ask, plan_packet

    prompt = plan_ask.stable_prompts(body=True, system_root=REPO, affected_paths=RESTORE).packet
    assert _carried(prompt) == [OWNER, *CONTRACTS]
    assert all(prompt.count(_chapter_tails()[path]) == 1 for path in (OWNER, *CONTRACTS))
    assert "`docs/architecture/01-module-directory.md`: its lines name 2 of the declared files" in prompt
    for path in _chapter_tails():  # the map names what is not here
        assert f"`{path}`" in prompt, path

    # The claim and the bytes are one fact: a body packet that has only the
    # membership page must not be assemblable at all.
    with pytest.raises(plan_packet.PlanPacketError):
        plan_packet.build_stable_prompt(
            checklist_section="x", body=True, bible_text=plan_ask._governance_text(REPO, "BIBLE.md"))


def test_the_declared_files_choose_the_chapters_however_the_plan_spells_them():
    """A plan may name a file of a candidate or a clone by its full path, a file that does not exist yet, or a folder,
    whose name is a common word and is not looked up as a file's."""
    from ouroboros.tools import plan_ask

    def reads(*paths):
        return plan_ask.stable_prompts(body=True, system_root=REPO, affected_paths=paths).retrieving

    same = reads(RESTORE[1])
    assert reads(f"/work/clone-of-the-body/{RESTORE[1]}") == same == reads(str(REPO / RESTORE[1]))
    assert f"{REPO.joinpath(*OWNER.split('/'))}`: owns 1 of the declared files" in same
    assert "No chapter owns or names" not in same
    new = reads("ouroboros/tools/not_written_yet.py", "ouroboros/gateway")
    assert ("No chapter owns or names these declared paths: `ouroboros/tools/not_written_yet.py`, `ouroboros/gateway`."
            in new and "of the declared files" not in new)
    prompts = reads("prompts/SYSTEM.md")  # its manuals are chapters of the handbook
    assert f"{REPO / 'docs' / 'development' / '02-naming-and-boundaries.md'}`: owns 1 of the declared files" in prompts


def test_a_plan_that_declares_nothing_still_gets_what_every_body_plan_is_held_to():
    from ouroboros.tools import plan_ask

    prompts = plan_ask.stable_prompts(body=True, system_root=REPO)  # a reading of the request, before any plan
    assert _carried(prompts.packet) == CONTRACTS
    for text in (prompts.packet, prompts.retrieving):
        assert "## Body map" in text and "No chapter owns or names" not in text


def test_a_small_packet_leaves_a_chapter_out_by_name_and_keeps_its_sections_that_name_the_files():
    from ouroboros.tools import plan_ask
    from ouroboros.utils import estimate_tokens

    declared = ["ouroboros/tools/plan_packet.py", "ouroboros/tools/plan_ask.py"]
    whole = plan_ask.stable_prompts(body=True, system_root=REPO, affected_paths=declared).packet
    least = plan_ask.stable_prompts(body=True, system_root=REPO).packet
    owner = "docs/architecture/06-4-self-change-and-review.md"
    assert owner in _carried(whole) and "Left out of this packet" not in whole
    room = 12_000
    small = plan_ask.stable_prompts(body=True, system_root=REPO, affected_paths=declared, inline_tokens=room).packet
    assert owner not in _carried(small)
    assert f"Left out of this packet for room: `{owner}`" in small
    assert estimate_tokens(least) < estimate_tokens(small) <= estimate_tokens(least) + room + 1_000


def test_a_packet_seat_with_a_272k_window_takes_a_plan_that_changes_the_body(monkeypatch):
    """The whole Architecture beside BIBLE (203 000 estimated tokens in December 2026) was past this window's limit, so
    the seat was refused before any call (``preflight_oversize``)."""
    from types import SimpleNamespace

    from ouroboros import reviewer_window
    from ouroboros.reference_books import compose_book
    from ouroboros.tools import plan_ask, plan_review_runtime

    monkeypatch.setattr(reviewer_window, "reviewer_context_window",
                        lambda _model, **_binding: reviewer_window.SizedWindow(272_000))
    seat = SimpleNamespace(slot_id="packet", model="example/model", effort="high", use_local=False, retrieves=False)
    room = plan_ask._governance_room([seat])
    prompt = plan_ask.stable_prompts(body=True, system_root=REPO, affected_paths=RESTORE, inline_tokens=room).packet

    def takes(chars):
        return bool(plan_review_runtime.plan_slot_fit([seat], prompt_chars=chars)[0])

    assert takes(len(prompt)) and takes(len(prompt) + 4 * room)  # with room for the plan, its evidence and the talk
    assert not takes(len(prompt) + len(compose_book(load_reference_book(REPO, "architecture"))))
    assert plan_ask._governance_room([SimpleNamespace(retrieves=True)]) is None  # nobody here needs a bound


def test_an_ordinary_plan_packet_inlines_no_chapter():
    from ouroboros.tools import plan_ask

    prompt = plan_ask.stable_prompts(body=False, system_root=REPO, affected_paths=RESTORE).packet
    for path, tail in _chapter_tails().items():
        assert tail not in prompt, f"an ordinary plan's packet must not inline {path}"


def test_a_retrieving_body_plan_seat_is_told_to_read_the_same_chapters_from_the_same_capture(monkeypatch):
    """A seat with tools used to be told to read the entrypoint alone: the map and membership list, none of
    the book. Both seats' prompts come from one capture, and the retrieving one names each source the packet
    carries, as a path the seat's own reader opens on this platform (native separators)."""
    from ouroboros import reference_books
    from ouroboros.tools import plan_ask

    loads, real = [], reference_books.load_reference_book

    def counted(root, book_id, *args, **kwargs):
        loads.append(book_id)
        return real(root, book_id, *args, **kwargs)

    monkeypatch.setattr(reference_books, "load_reference_book", counted)
    prompts = plan_ask.stable_prompts(body=True, system_root=REPO, affected_paths=RESTORE)
    assert loads == ["architecture", "development"]
    ordered = [line[3:].split("`", 1)[0] for line in prompts.retrieving.splitlines() if line.startswith("- `/")
               or line.startswith(f"- `{REPO.drive}") and REPO.drive]
    needed = ["BIBLE.md", *CONTRACTS, OWNER, "docs/architecture/01-module-directory.md"]
    assert ordered == [str(REPO.joinpath(*path.split("/"))) for path in needed]
    assert all(pathlib.Path(path).is_file() for path in ordered)
    assert not _carried(prompts.retrieving) and _carried(prompts.packet)
    whole = {chapter.source_path: len(chapter.text) for chapter in real(REPO, "architecture").chapters}
    assert prompts.reading_chars >= len((REPO / "BIBLE.md").read_text(encoding="utf-8")) + sum(
        whole[path] for path in (*CONTRACTS, OWNER))


def test_a_body_plan_whose_book_cannot_be_assembled_is_refused_not_sent_empty(tmp_path):
    from ouroboros.tools import plan_ask, plan_packet

    (tmp_path / "docs").mkdir()
    (tmp_path / "BIBLE.md").write_text("# Bible\n", encoding="utf-8")
    (tmp_path / "docs/ARCHITECTURE.md").write_text(
        "# Map\n\nThe map.\n\n## Chapters\n\n- [1. Gone](architecture/01-gone.md)\n", encoding="utf-8")
    with pytest.raises(plan_packet.PlanPacketError, match="could not be assembled"):
        plan_ask.stable_prompts(body=True, system_root=tmp_path)
    assert plan_ask.stable_prompts(body=False, system_root=tmp_path).retrieving  # an ordinary plan needs no book
