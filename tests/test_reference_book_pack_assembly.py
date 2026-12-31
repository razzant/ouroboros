"""Packet assembly on the REAL chaptered tree, with no model call.

The unit cutover can be green while an assembled packet is still wrong: a prompt
builder that received a membership page produces a packet that looks complete
and carries none of the book. A body plan's packet is the surface where that
would ship — it carries whole chapters of the reference books, chosen by the
files the plan declares — and it is asserted against the actual chapters in this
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
# these files, only the module directory's rows do, and ``ouroboros/domains.toml`` knows which chapters own them.
RESTORE = ["ouroboros/tools/git.py", "ouroboros/tools/git_vcs_ops.py"]
CONTRACTS = ["docs/architecture/10-key-invariants.md", "docs/architecture/11-frozen-contracts-v1.md"]
OWNER, SECOND = "docs/architecture/08-git-branching-ci-and-build.md", "docs/architecture/06-4-self-change-and-review.md"


def _prompts(*paths, **kwargs):
    from ouroboros.tools import plan_ask

    return plan_ask.stable_prompts(body=True, system_root=REPO, affected_paths=paths, **kwargs)


def _carried(prompt: str) -> set[str]:
    return {path for path, tail in _chapter_tails().items() if tail in prompt}


def test_a_body_plan_packet_carries_the_chapters_its_files_need_and_names_every_other():
    from ouroboros.tools import plan_ask, plan_body_pack

    prompt = _prompts(*RESTORE).packet()
    assert _carried(prompt) == {OWNER, SECOND, *CONTRACTS}
    tails = _chapter_tails()
    assert all(prompt.count(tails[path]) == 1 for path in (OWNER, SECOND, *CONTRACTS))
    assert prompt.index(tails[OWNER]) < prompt.index(tails[SECOND]), "the first owner comes first"
    assert "`docs/architecture/01-module-directory.md`: mentions 2 touched file(s)" in prompt
    for path in tails:  # the index names what is not here, with line ranges to ask by
        assert path.rsplit("/", 1)[-1] in prompt, path

    # The claim and the bytes are one fact: with no BIBLE there is no pack at all.
    with pytest.raises(plan_body_pack.PlanPacketError):
        plan_body_pack.body_governance(REPO, lambda _root, _path: "")
    assert plan_ask._governance_text(REPO, "BIBLE.md") in prompt


def test_the_declared_files_choose_the_chapters_however_the_plan_spells_them():
    """A plan may name a file of a candidate or a clone by its full path, a file that does not exist yet, a folder, whose
    name is a common word and is not looked up as a file's, or a chapter, which speaks for itself."""
    def reads(*paths):
        return _prompts(*paths).retrieving()

    def owned(path):
        return f"- `{REPO.joinpath(*path.split('/'))}`: owns 1 of the declared files\n"

    same = reads(RESTORE[1])
    assert reads(f"/work/clone-of-the-body/{RESTORE[1]}") == same == reads(str(REPO / RESTORE[1]))
    windows = RESTORE[1].replace("/", "\\")
    assert reads(windows) == same == reads(f"C:\\work\\clone-of-the-body\\{windows}")
    assert owned(OWNER) in same and "No chapter owns" not in same
    assert owned("docs/architecture/04-server-api-endpoints.md") in reads("ouroboros/gateway/not_written_yet.py")
    assert owned("docs/architecture/04-server-api-endpoints.md") in reads("ouroboros/gateway")
    assert owned("docs/development/02-naming-and-boundaries.md") in reads("prompts/SYSTEM.md")
    assert owned("docs/architecture/05-supervisor-loop.md") in reads("docs/architecture/05-supervisor-loop.md")
    unknown = reads("ouroboros/not_written_yet.py", "https://example.org/a/b.py", "tests/test_not_written_yet.py")
    assert "No chapter owns `ouroboros/not_written_yet.py`." in unknown and "example.org" not in unknown
    assert "No chapter owns `loop.py`." in reads("loop.py")  # a section names it, and still nobody owns a bare name
    # A clone's folder can carry the package's name; a pattern stands for its folder; a new folder's name is a common word.
    assert reads("/home/u/ouroboros/server.py") == reads("server.py") and owned("docs/architecture/04-server-api-endpoints.md") in reads("server.py")
    assert reads("ouroboros/gateway/**") == reads("ouroboros/gateway/*.py") == reads("ouroboros/gateway")
    fresh = reads("ouroboros/plan/")
    assert "No chapter owns `ouroboros/plan/`." in fresh and "Start here" not in fresh and reads("ouroboros/plan") == fresh
    for checkout in ("/Users/x/Ouroboros/repo", "C:\\Users\\x\\Ouroboros\\repo"):  # its own folder, on either kind of system
        assert "This ask declares no file of the body" in reads(checkout), checkout
    skills = "docs/architecture/13-external-skills-layer.md"
    assert owned(skills) in reads("/home/u/ouroboros/skills/my_skill/SKILL.md") and owned(skills) in reads("skills/my_skill/SKILL.md")
    assert "No chapter owns `web/scripts/new.js`" not in reads("web/scripts/new.js") and "`scripts/new.js`" not in reads("web/scripts/new.js")
    assert "No chapter owns `**/*.py/`." in reads("**/*.py", "ouroboros/loop.py")  # a choice of nothing is told
    assert "the books describe none of the files it declares" in reads("tests/test_not_written_yet.py")
    listing = "docs/architecture/01-module-directory.md"  # every change that adds a module edits it: no chapter to read whole
    assert listing not in reads(listing, "ouroboros/tools/plan_packet.py").split("## Body map", 1)[0]
    assert listing not in _carried(_prompts(listing, "ouroboros/tools/plan_packet.py").packet())
    assert "No chapter owns `ouroboros/" in reads(f"ouroboros/{'x' * 300}.py")  # a name the filesystem refuses is no failure
    planning = "docs/architecture/06-5-planning-memory-and-skills.md"  # by the file's own row, before its domain's
    assert owned(planning) in reads("ouroboros/tools/plan_packet.py") and planning not in reads(
        "ouroboros/review_ledger.py").split("## Body map", 1)[0]
    assert "manuals of their own, not carried here: `docs/PERSISTENCE.md`" in reads("ouroboros/memory.py")


def test_a_section_that_names_a_module_only_by_its_function_is_found():
    """``worker_chat_lane.admit_owner_turn``: the rule that words written while the runtime stops are saved stands in the
    shutdown chapter, which does not own that module. A one-word module (``loop.py``) is a common word."""
    from ouroboros.tools.book_matches import mentions, touched_names

    text = _prompts("supervisor/worker_chat_lane.py").packet()
    assert "worker_chat_lane.admit_owner_turn" in text.split("## What the books say about the files this plan declares", 1)[1]
    names = touched_names(["ouroboros/owner_hurry.py", "ouroboros/loop.py"])
    assert mentions("`owner_hurry.plan_gate_decision` alone", names) == (1, 1)
    assert mentions("`owner_hurry.plan_gate_decision` and `owner_hurry.py`", names) == (1, 1)
    assert mentions("the loop. It ends; `loop.run` too, `owner_hurry.json`, and my_owner_hurry.gate", names) == (0, 0)


def test_a_plan_that_declares_nothing_gets_what_every_body_plan_is_held_to_and_is_told_so():
    prompts = _prompts()  # a reading of the request, before any plan
    assert _carried(prompts.packet()) == set(CONTRACTS)
    for text in (prompts.packet(), prompts.retrieving()):
        assert "This ask declares no file of the body, so no chapter was chosen for it." in text


def test_a_small_packet_leaves_a_chapter_out_by_name_and_keeps_its_sections_that_name_the_files():
    prompts, planning = _prompts("ouroboros/tools/plan_packet.py"), "docs/architecture/06-5-planning-memory-and-skills.md"
    asking = "docs/architecture/06-10-how-a-review-runs.md"  # how the reviewers of a plan are asked
    whole = prompts.packet()
    assert {asking, planning} <= _carried(whole) and not prompts.pack.left_out(whole)
    chapters = [source for source in prompts.pack.chosen if not source.section and not source.excerpt]
    room = len(prompts.packet(0)) + min(len(source.text) for source in chapters)  # too little for any chapter whole
    small = prompts.packet(room)
    assert len(small) <= room and not {asking, planning} & _carried(small)
    assert {f"`{asking}`", f"`{planning}`"} <= set(prompts.pack.left_out(small))
    assert f"Left out of this packet for room: `{planning}`; `{asking}`" in small
    assert f'## `{planning}`, section "' in small, "what its sections say of these files still rides"
    many = _prompts(*(f"ouroboros/tools/plan_{name}.py" for name in ("ask", "dialogue", "evidence", "packet", "review", "spec")),
                    "ouroboros/loop.py", "supervisor/workers.py", "web/app.js")
    least, whole = len(many.packet(0)), len(many.packet())
    for room in range(least, whole, (whole - least) // 60):  # one character over the room loses the seat its place
        assert len(many.packet(room)) <= room, room


def test_a_packet_seat_with_a_272k_window_takes_a_plan_that_changes_the_body(monkeypatch):
    """The whole Architecture beside BIBLE (203 000 estimated tokens in December 2026) was past this window's limit, so
    the seat was refused before any call (``preflight_oversize``)."""
    from types import SimpleNamespace

    from ouroboros import reviewer_window
    from ouroboros.reference_books import compose_book
    from ouroboros.tools import plan_review_runtime

    monkeypatch.setattr(reviewer_window, "reviewer_context_window",
                        lambda _model, **_binding: reviewer_window.SizedWindow(272_000))
    seat = SimpleNamespace(slot_id="packet", model="example/model", effort="high", use_local=False, retrieves=False)
    cap = plan_review_runtime.packet_input_limits([seat])["packet"]
    prompts = _prompts(*RESTORE)

    def takes(chars):
        return bool(plan_review_runtime.plan_slot_fit([seat], prompt_chars=chars)[0])

    assert takes(len(prompts.packet(4 * cap))) and not prompts.pack.left_out(prompts.packet(4 * cap))
    assert not takes(len(_prompts().packet()) + len(compose_book(load_reference_book(REPO, "architecture"))))


def test_an_ordinary_plan_packet_inlines_no_chapter():
    from ouroboros.tools import plan_ask

    prompt = plan_ask.stable_prompts(body=False, system_root=REPO, affected_paths=RESTORE).packet()
    for path, tail in _chapter_tails().items():
        assert tail not in prompt, f"an ordinary plan's packet must not inline {path}"


def test_a_retrieving_body_plan_seat_is_handed_the_same_chapters_from_the_same_capture(monkeypatch):
    """A seat with tools used to be told to read the entrypoint alone: the map and membership list, none of
    the book. Both seats' prompts come from one capture. The retrieving one orders BIBLE and the contracts in full and
    names the owners as where to start, each as a path the seat's own reader opens on this platform (native
    separators); the module directory's rows are a text for a packet and no order to read that whole list."""
    from ouroboros import reference_books

    loads, real = [], reference_books.load_reference_book

    def counted(root, book_id, *args, **kwargs):
        loads.append(book_id)
        return real(root, book_id, *args, **kwargs)

    monkeypatch.setattr(reference_books, "load_reference_book", counted)
    prompts = _prompts(*RESTORE)
    text = prompts.retrieving()
    assert loads == ["architecture", "development"] and _carried(prompts.packet()) and loads == ["architecture", "development"]
    ordered, start = text.split("Start here", 1)
    listed = [str(REPO.joinpath(*path.split("/"))) for path in ("BIBLE.md", *CONTRACTS)]
    assert [line.split("`")[1] for line in ordered.splitlines() if line.startswith("- `")] == listed
    begin = [line.split("`")[1] for line in start.split("## Body map", 1)[0].splitlines() if line.startswith("- `")]
    assert begin[:2] == [str(REPO.joinpath(*path.split("/"))) for path in (OWNER, SECOND)]
    assert all(pathlib.Path(path).is_file() for path in (*listed, *begin)) and not any("01-module" in path for path in begin)
    assert not _carried(text)
    chapters = {chapter.source_path: len(chapter.text) for chapter in real(REPO, "architecture").chapters}
    bible = len((REPO / "BIBLE.md").read_text(encoding="utf-8"))
    assert prompts.pack.reading_chars == bible + sum(chapters[path] for path in CONTRACTS)


def test_a_body_plan_whose_book_cannot_be_assembled_is_refused_not_sent_empty(tmp_path):
    from ouroboros.tools import plan_ask, plan_body_pack

    (tmp_path / "docs").mkdir()
    (tmp_path / "BIBLE.md").write_text("# Bible\n", encoding="utf-8")
    (tmp_path / "docs/ARCHITECTURE.md").write_text(
        "# Map\n\nThe map.\n\n## Chapters\n\n- [1. Gone](architecture/01-gone.md)\n", encoding="utf-8")
    with pytest.raises(plan_body_pack.PlanPacketError, match="could not be assembled"):
        plan_ask.stable_prompts(body=True, system_root=tmp_path)
    assert plan_ask.stable_prompts(body=False, system_root=tmp_path).retrieving()  # an ordinary plan needs no book
