"""One brief, two parts (PR-3 B): ``review_admission.build_two_part_brief``.

The pure builder renders the brief ONE seat would receive for a frozen subject,
callable outside the gate (step R). A retrieving seat is asked both questions —
Part 1 the change, Part 2 the coupling — and answers contract B; a packet seat
is asked the change alone and answers contract A; a coupling-only seat answers
the coupling alone. Every brief carries exactly one anti pattern-lock guard and
the author's questions ride the goal section.
"""

from __future__ import annotations

import functools
import hashlib
import json
import pathlib
import subprocess
from types import SimpleNamespace

import pytest

from ouroboros import work_domain
from ouroboros.review_ledger import PART_CHANGE, PART_COUPLING, seat_parts
from ouroboros.tools import review_file_pack as file_pack
from ouroboros.tools.review_admission import build_two_part_brief
from ouroboros.tools.review_prompt_text import format_prompt_code_block
from ouroboros.tools.review_brief_coupling import COUPLING_CHECKLIST_SECTION, answer_format_section
from ouroboros.tools.review_multi_model import TRIAD_USER_TURN
from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject
from ouroboros.triad_review import REVIEW_JSON_ARRAY_CONTRACT, REVIEW_TWO_PART_OBJECT_CONTRACT

GUARD_HEADING = "Before returning, challenge the behavior promised"


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True)


def _subject(tmp_path, *, before="def f():\n    return 1\n", after="def f():\n    return 2\n"):
    repo = tmp_path / "system"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    _git(repo, "config", "commit.gpgsign", "false")
    (repo / "mod.py").write_text(before, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    (repo / "mod.py").write_text(after, encoding="utf-8")
    _git(repo, "add", "-A")
    data = tmp_path / "data"
    (data / "logs").mkdir(parents=True)
    ctx = SimpleNamespace(repo_dir=str(repo), drive_root=str(data), task_id="t-brief", task_metadata=None,
                          _review_history=[], _review_advisory=[], _review_iteration_count=0,
                          drive_logs=lambda: data / "logs")
    spec = ReviewSubjectSpec(root_kind="system_repo", root=str(repo), kind="index", surface="commit_gate", layer="body")
    return freeze_subject(ctx, spec), repo


RETRIEVING = {"slot_id": "seat-native", "model": "openai/gpt-x", "route": "api_chat", "retrieves": True}
PACKET = {"slot_id": "seat-packet", "model": "openai/gpt-y", "route": "api_chat", "retrieves": False}


def test_seat_parts_follow_the_one_fact():
    assert seat_parts(RETRIEVING) == (PART_CHANGE, PART_COUPLING)
    assert seat_parts(PACKET) == (PART_CHANGE,)
    assert seat_parts(RETRIEVING, coupling_only=True) == (PART_COUPLING,)
    slot = SimpleNamespace(retrieves=True, route=None, subagent_id="")
    assert seat_parts(slot) == (PART_CHANGE, PART_COUPLING)


def test_seat_parts_without_the_derived_property_use_the_delivery_predicate_not_the_id():
    """A slot-like object that lacks ``retrieves`` is classified by the ONE delivery
    predicate over its route and its own native-delivery fact; its catalog id is not
    a signal (F8) — a packet api row with an id is still asked ``change`` alone."""
    from ouroboros.review_execution import ReviewRouteKind

    def seat(route, native):
        return SimpleNamespace(route=route, native_retrieval=native, subagent_id="api-critic")

    assert seat_parts(seat(ReviewRouteKind.API_CHAT, True)) == (PART_CHANGE, PART_COUPLING)
    assert seat_parts(seat(ReviewRouteKind.API_CHAT, False)) == (PART_CHANGE,)
    assert seat_parts(seat(ReviewRouteKind.API_CHAT, None)) == (PART_CHANGE,)
    assert seat_parts(seat(ReviewRouteKind.AGENT_SESSION, None)) == (PART_CHANGE, PART_COUPLING)
    assert seat_parts(SimpleNamespace(route="api_chat", subagent_id="api-critic")) == (PART_CHANGE,)


def test_retrieving_seat_gets_both_parts_and_contract_b(tmp_path):
    frozen, _repo = _subject(tmp_path)
    brief = build_two_part_brief(frozen, RETRIEVING, goal="raise f", commit_message="bump f",
                                 author_questions=["Is the new value covered by a test?"])

    assert brief["parts"] == [PART_CHANGE, PART_COUPLING] and brief["delivery"] == "retrieving"
    assert brief["user"] == TRIAD_USER_TURN
    system = brief["system"]
    assert "## Part 1 — The change" in system and "## Part 2" in system
    assert "## Staged diff" in system and "return 2" in system
    assert COUPLING_CHECKLIST_SECTION.split(" / ")[0] in system or "coupling" in system.lower()
    # Contract B is the answer format of a seat asked both questions.
    assert REVIEW_TWO_PART_OBJECT_CONTRACT.strip() in system
    # The author's questions ride the goal as the ONE owner renders them for every
    # door (review_change, the gate, this builder): numbered, as asked.
    assert "Author questions (answer each as asked):\n1. Is the new value covered by a test?" in system
    # Exactly ONE anti pattern-lock guard per brief.
    assert system.count(GUARD_HEADING) == 1
    sha = brief["sha"]
    assert sha["brief"] == hashlib.sha256(system.encode("utf-8")).hexdigest()
    assert sha["change_prompt_sha"] and sha["coupling_brief_sha"] and sha["change_prompt_sha"] != sha["coupling_brief_sha"]
    manifest = brief["manifest"]
    assert manifest["parts"] == [PART_CHANGE, PART_COUPLING] and manifest["diff_delivery"] == "inline"
    assert manifest["sha"] == sha and manifest["first_send_bound"] > 0


def test_builder_is_pure_over_the_frozen_subject(tmp_path):
    frozen, _repo = _subject(tmp_path)
    one = build_two_part_brief(frozen, RETRIEVING, goal="raise f", commit_message="bump f")
    two = build_two_part_brief(frozen, RETRIEVING, goal="raise f", commit_message="bump f")
    assert one["sha"] == two["sha"] and one["system"] == two["system"]
    # A different intent is a different brief — the sha is the brief's, not the seat's:
    # Part 1 carries the intent, so its sha moves; Part 2 is the coupling question over
    # the same subject's tree and the same history, so its sha does not.
    other = build_two_part_brief(frozen, RETRIEVING, goal="lower f", commit_message="bump f")
    assert other["sha"]["brief"] != one["sha"]["brief"]
    assert other["sha"]["change_prompt_sha"] != one["sha"]["change_prompt_sha"]
    assert other["sha"]["coupling_brief_sha"] == one["sha"]["coupling_brief_sha"] != ""


def test_packet_seat_gets_the_change_alone_and_contract_a(tmp_path):
    frozen, _repo = _subject(tmp_path)
    brief = build_two_part_brief(frozen, PACKET, goal="raise f", commit_message="bump f")

    assert brief["parts"] == [PART_CHANGE] and brief["delivery"] == "packet"
    assert brief["user"] == TRIAD_USER_TURN and brief["stable_prefix_len"] > 0
    system = brief["system"]
    assert "## Part 2" not in system and REVIEW_TWO_PART_OBJECT_CONTRACT.strip() not in system
    assert REVIEW_JSON_ARRAY_CONTRACT.strip() in system
    assert "## Staged diff" in system and "return 2" in system
    assert system.count(GUARD_HEADING) == 1
    assert brief["sha"]["coupling_brief_sha"] == "" and brief["sha"]["change_prompt_sha"] == brief["sha"]["brief"]


def test_coupling_only_seat_answers_the_coupling_alone(tmp_path):
    frozen, _repo = _subject(tmp_path)
    brief = build_two_part_brief(frozen, RETRIEVING, goal="raise f", commit_message="bump f", coupling_only=True)

    assert brief["parts"] == [PART_COUPLING]
    system = brief["system"]
    assert "## Part 2" in system and system.count(GUARD_HEADING) == 1
    assert answer_format_section((PART_COUPLING,)).strip() in system
    assert "This seat is asked Part 2 ONLY" in answer_format_section((PART_COUPLING,))


def test_answer_format_names_the_parts_asked():
    both = answer_format_section((PART_CHANGE, PART_COUPLING))
    assert REVIEW_TWO_PART_OBJECT_CONTRACT.strip() in both
    change_only = answer_format_section((PART_CHANGE,))
    assert REVIEW_JSON_ARRAY_CONTRACT.strip() in change_only and REVIEW_TWO_PART_OBJECT_CONTRACT.strip() not in change_only


def test_slot_object_seat_is_accepted(tmp_path):
    frozen, _repo = _subject(tmp_path)
    seat = SimpleNamespace(slot_id="seat-obj", model="openai/gpt-x", route=SimpleNamespace(value="api_chat"),
                           retrieves=True, subagent_id="", session_profile="", use_local=None)
    brief = build_two_part_brief(frozen, seat, goal="raise f", commit_message="bump f")
    assert brief["parts"] == [PART_CHANGE, PART_COUPLING]


def test_packet_fit_failure_is_a_typed_error(tmp_path, monkeypatch):
    from ouroboros.tools import review as _facade, review_admission

    # The gate facade binds its own alias of the fit ladder at its first import (``review._fit_triad_prompt``): import
    # it before the replacement, or a first import here would keep the refusing stub for every later test.
    assert _facade._fit_triad_prompt is review_admission.fit_triad_prompt
    frozen, _repo = _subject(tmp_path)
    monkeypatch.setattr(review_admission, "fit_triad_prompt", lambda *a, **k: ("", 0, "pack does not fit"))
    with pytest.raises(ValueError, match="pack does not fit"):
        build_two_part_brief(frozen, PACKET, goal="raise f", commit_message="bump f")


# --- what a tool-less packet seat receives, against the pre-PR target ------------------------------------------


def _installed_and_subject(tmp_path, *, manifest=True):
    """An installed body (the governance root) and a clone of it whose index is the reviewed subject."""
    installed = tmp_path / "installed"
    (installed / "ouroboros").mkdir(parents=True)
    _git(installed, "init", "-q")
    for key, value in (("user.email", "t@example.com"), ("user.name", "t"), ("commit.gpgsign", "false")):
        _git(installed, "config", key, value)
    leads = {"ouroboros/a.py": "Installed lead of a.", "ouroboros/b.py": "Lead of b.", "ouroboros/c.py": "Lead of c."}
    for path, lead in leads.items():
        (installed / path).write_text(f'"""{lead}"""\n', encoding="utf-8")
    if manifest:
        (installed / "ouroboros" / "domains.toml").write_text(
            '[domains]\nD06 = "Review stack"\n\n[references]\nD06 = ["docs/architecture/06-4.md"]\n\n[modules]\n'
            + "".join(f'"{path}" = "D06"\n' for path in leads), encoding="utf-8")
    _git(installed, "add", "-A")
    _git(installed, "commit", "-q", "-m", "installed")
    subject = tmp_path / "subject"
    _git(tmp_path, "clone", "-q", str(installed), str(subject))
    for key, value in (("user.email", "t@example.com"), ("user.name", "t"), ("commit.gpgsign", "false")):
        _git(subject, "config", key, value)
    return installed, subject


def test_the_synchronous_gate_reads_the_same_structured_set_from_the_staged_index(tmp_path):
    """No frozen subject: the staged index against HEAD, NUL-decoded, rename sides kept, names unquoted."""
    from ouroboros.tools.review_subject import subject_changes

    _installed, subject = _installed_and_subject(tmp_path)
    (subject / "ouroboros" / "a.py").write_text('"""Changed."""\n', encoding="utf-8")
    _git(subject, "mv", "ouroboros/c.py", "ouroboros/c\u00e9.py")
    _git(subject, "add", "-A")
    assert subject_changes(str(subject)) == (("M", "ouroboros/a.py", ""),
                                             ("R100", "ouroboros/c\u00e9.py", "ouroboros/c.py"))
    assert subject_changes(str(tmp_path / "not-a-repo")) == ()


def _fixture_js(lines: int, word: str = "fixture") -> bytes:
    """Frozen synthetic bytes this test owns (the shipped web tree may change freely)."""
    return "".join(f"// {word} line {index:05d}: " + "x" * 60 + "\n" for index in range(lines)).encode()


# The delivery witnesses below were first pinned to what the target before razzant/ouroboros#4325 delivered. The
# resident Body Map change then added governance text every body packet inlines, deliberately: BIBLE.md +402
# characters and the change-review checklist +903 (both approved by the owner), chapter 10's Closed roads +1,060,
# the books' entry lines and the Reference Atlas line +242; about 650 tokens. The expectations are re-measured to
# what the packet delivers with that text (28 Nov 2026, against the target at ca7009c149c1, whose own boundary is
# named beside each): one line of the fixture, or one 250-token step of the window, less and the witness fails.
# Since the packet's own room settles what the inline share selected (``governance_context.settled_by_fit``,
# razzant/ouroboros#4419), a packet too large with that selection gives its units up in the share's order before
# it is refused: ``SELECTED`` holds the units each such size carries, and the refusal is the irreducible packet's.
# Re-measured 3 Dec 2026 against the target at e915c1724d: the DESIGN.md text every body packet inlines (its heading
# map and the design bible section) changed with the DESIGN edits merged since razzant/ouroboros#4557 restored these
# rows; the irreducible packet is about three fixture lines (~60 tokens) smaller, the design bible section 217
# characters longer. Each boundary moved one line on (three for the refusal), named beside each row as before.
# Re-measured again 3 Dec 2026 at d94d2b0788: razzant/ouroboros#4762 shortened chapter 12's opening paragraph (its
# Safety identity sentence moved into a section of its own), which the books' navigation inlines; the packet is 14
# characters smaller, the last reviewed size moved one line on (587 -> 588) and the last whole source too (287 -> 288).
# Re-measured again 3 Dec 2026 at 1e8e05a7d8 (the target at abb481e562 merged in): razzant/ouroboros#4789 lengthened
# the paragraph after invariant 32 of chapter 10 (``park_task`` and the closed stop/refusal projections), which every
# body packet inlines whole; reverting that chapter alone gives every earlier row back. Each boundary moved four lines
# back: the whole design bible through 277 (was 281), the last reviewed size 584 (was 588), the last whole source 284.
# Re-measured again 4 Dec 2026 at 037e3d70fa: razzant/ouroboros#4818 (#4736) added a residency-seed clause to row 13 of
# docs/CHECKLISTS.md, which every body packet inlines; the packet grew 169 characters (a dump at abb481e562 against
# this tree differs only there and in line numbers of chapter maps). Each boundary moved two lines back: the whole
# design bible through 275, the last reviewed size 582, the last whole source 282.
# Re-measured again 5 Dec 2026 at 992a11329f: razzant/ouroboros#4896 added one sentence (145 characters, on contributor
# API receipts and routing drift) to docs/development/05-review-and-commit-protocol.md, which every body packet
# inlines whole; a dump at 998836bfc2 against fe6c24b04a differs only there, and the tip with that sentence alone
# removed passes every earlier row. Each boundary moved two lines back: the whole design bible through 274 (was 276),
# the last whole source 280 (was 282); the last reviewed size stays 582, where the protocol is left out.
# Re-measured again 7 Dec 2026 at 1587089a58 (the target at 87c17e8df8 merged in): razzant/ouroboros#5034 added one
# sentence to principle 2 of the design bible in docs/DESIGN.md ("During a file drag the window softens around the
# receiving room's field.", 76 characters with its line break), which every packet carrying that section whole or as
# its principles inlines; a dump with the target's documents against this tree differs only there and in line numbers
# of DESIGN.md's heading map, and the tip with that sentence alone removed passes every earlier row. The pull request's
# other texts are in no measured packet: the rest of DESIGN.md's 668 added bytes, the two modules named in
# docs/architecture/01-module-directory.md (91 bytes) and two lines of docs/architecture/03-web-ui-pages-and-buttons.md
# (746 bytes); either chapter reverted alone moves no row. Each boundary whose packet holds the design section moved
# one line back: the whole design bible through 273 (was 274), the last whole source 279 (was 280); the last reviewed
# size stays 582, where no form of that section is carried.
# Re-measured again 8 Dec 2026 with the target at 121f4a75bf merged in: the owner-approved paragraph of row 26 of
# docs/CHECKLISTS.md (07.12.2026: inspect the frames first, say "not seen" for what was not seen) replaced its first
# sentence, which every body packet inlines; the packet grew 628 characters, and this tree with only that row as the
# target holds it passes every earlier row. The whole design bible now holds through 265 (was 273) and the last
# reviewed size is 574 (was 582), eight lines back each; the last whole source is 272 (was 279), seven lines back.
# Re-measured again 9 Dec 2026 at a7eaf8d6a1, on the development title, by fixture line at each first-parent merge
# since 9cb38a83a7 (which still gives every row above): razzant/ouroboros#5160 rewrote invariant 32 of chapter 10
# (735 characters more in every body packet; at 2519f93897 the whole design bible holds through 257, the last
# reviewed size is 566, the last whole source 263), and razzant/ouroboros#5172 added a standing disclosure to
# docs/CHECKLISTS_ARCHIVE.md and a Closed roads line to chapter 10, which the packet inlines too (about 1,480
# characters; eighteen lines more at b8685c4295). A dump of the same packet differs between those merges only in
# those texts and a chapter map's line range; no merge since moves a row. The whole design bible now holds through
# 239 (was 265), the last reviewed size is 548 (was 574), the last whole source 245 (was 272).
# Re-measured again 9 Dec 2026 after the deliberate static-prefix tightening of BIBLE.md (-6,319 bytes, inlined in
# every body packet) and docs/architecture/: every boundary gained 25 lines on the development title. The whole design
# bible now holds through 264 (was 239), the last reviewed size is 573 (was 548), the last whole source 270 (was 245).
# Re-measured again 9 Dec 2026 on the storage step 2 branch (development title): the context fitting, compaction and
# prompt caching sections left chapter 6.1 for a chapter 6.6 of their own, text unchanged, which gives every body
# packet one more chapter row in the Body Map (title, path and opening). The whole design bible now holds through 263
# (was 264), the last reviewed size is 572 (was 573), the last whole source 269 (was 270).
# Re-measured again 9 Dec 2026 on the working-note change over af0af6411f, beside that branch: invariant 33 of chapter
# 10 (the mind's turns are only what it emitted; 699 characters, plus its line break, in every body packet). The base
# with that chapter alone swapped in gave exactly that change's boundaries, the base itself the earlier ones. Every
# boundary moved eight lines back: the whole design bible now holds through 256 (was 264), the last reviewed size is
# 565 (was 573), the last whole source 262 (was 270).
# Re-measured again 11 Dec 2026 with the target at a3f1f86e0f merged into the storage branch (development title): a
# dump of this packet against the target's documents differs, beyond DESIGN.md's Storage section (outside the design
# bible these rows carry), only in chapter 6.6's row with the opening and headings it took from 6.1 (+99 characters),
# invariant 32's refinement (+121: a review seat without a primary receipt needs a successful capture, a failed sole
# capture holds the copy, and only a receipted terminal seat's second capture is best effort) and three sentences
# whose facts the packet and the Body Map carry elsewhere: the docs/ARCHITECTURE.md introduction's ``domains.toml``
# clause (-53; chapter 10's closed roads, the Map's Reference Atlas row), chapter 6.3's vendor maintenance sentence
# (-45; its title) and chapter 10's consult-first sentence (-76; the introduction and BIBLE P6), +46 characters in all.
# The whole design bible now holds through 255 (was 256), the last whole source 261 (was 262); the last reviewed size
# stays 565. With this tree's code the target's documents give exactly its own boundaries.
# With the Windows peer documentation on d4f7a60267 the three measured limits are 254, 261 and 564 respectively.
# #5294 shortens chapter 05 after #5288: at the same 100k window the whole design section also fits at 255;
# 256 falls back to the nine principles. Check both sides, including the source under the heading.
# Re-measured 15 Dec 2026 on the development title: #5147 shortens the inlined checklist and §6.3 opening
# (381 characters saved in the 150/255 packet). The last whole design, whole source and readable diff each gain
# four fixture lines over 083a37bf: 260 → 264, 266 → 270 and 562 → 566, respectively.
# With #5483's shorter chapter 10 (151 fewer characters), the same edges are 266, 272 and 568.
# On #5540's base (#5528 shortens invariant 32 by 60 characters), 262/263 was the design edge for both titles;
# 565 fit only on release and 566 was refused on both. With #5147's shorter checklist and §6.3 opening,
# both titles gave the same edges: whole design through 267, whole file through 273, and diff through 569.
# Re-measured 18 Dec 2026 with both the release and development titles. The module directory opening
# in #5676 takes 41 fewer characters in the packet. With the former opening (5c9aa9d282), 570 was
# refused and 274 gave the diff. Now 570 fits and 274 carries the whole file. The design edge stays at 267.
# Re-measured 19 Dec 2026 at 275a31a5: #5742 rewrites the skill-gate summary in the inlined §10 and the
# books' navigation. With the same code and the pre-merge books, 150/268 carries only the principles;
# the matching 150/269 packet is 46 characters shorter with the new books. The whole design section now
# fits through 268, with 269 still carrying the nine principles. The 570/571 and 274/275 edges stay put
# on the 7.14.5-alpha.0, 7.14.5 and 7.14.6-alpha.0 titles.

# (comment-touched file lines, added test file lines or 0, window, the delivery held)
MEASURED_DELIVERY = [
    (900, 0, 131_072, "full"),
    (150, 220, 100_000, "diff"),
    (150, 253, 100_000, "diff"),     # holds all the inline share selected (that target: 305, then refused;
                                     # ca7009c149c1: 280; d94d2b0788: 281; 1e8e05a7d8: 277; 998836bfc2: 276;
                                     # 87c17e8df8: 274; 121f4a75bf before row 26's paragraph: 272; 9cb38a83a7: 264;
                                     # a7eaf8d6a1: 238; af0af6411f: 263; storage step 2: 262; a3f1f86e0f: 255)
    (150, 254, 100_000, "diff"),     # whole design section still fits
    # 7324fe6fa0 shortened the inlined chapter 10 on current facts: one more fixture line fits at each edge.
    (150, 255, 100_000, "diff"),
    (150, 256, 100_000, "diff"),
    (150, 257, 100_000, "diff"),     # the previous principles-only case now holds the whole section
    # On 2102adad9f, swapping just the shorter chapter 05 (−545 characters) gives the same 262/263 edge as #5131.
    # On 433b900226 with chapter 10 enlarged (#5364), the shorter chapter 05 moves the whole section
    # from 255 to 261 and the last whole source from 261 to 268. The last diff still omits 05 at 564.
    # The edge moves with the inlined text (the 06-1 preamble lost 3 characters; the docs/ARCHITECTURE.md title
    # loses "-alpha.0", 8 more, at the release cut). Before row 26's paragraph, 272, 273 (whole) and 274 (principles)
    # were measured on both titles, as were 582/583, 279/280 and the history windows below; the re-measures of
    # 8 and 9 Dec 2026 are on the development title only.
    (150, 261, 100_000, "diff"),
    (150, 262, 100_000, "diff"),     # the former principles-only case now holds the whole section
    (150, 263, 100_000, "diff"),
    (150, 264, 100_000, "diff"),
    (150, 266, 100_000, "diff"),
    (150, 267, 100_000, "diff"),
    (150, 268, 100_000, "diff"),     # the last size with the whole design section
    (150, 269, 100_000, "diff"),     # one line more: the design bible gives way to its principles, nothing is refused
    (150, 400, 100_000, "diff"),     # the units return in the share's own order: the protocol first, no design form after it
    (150, 564, 100_000, "diff"),     # the former edge: every reviewer's rules, the whole diff,
                                     # and the line naming the protocol as left out (its price moved this from 586
                                     # to 583; the target's shorter DESIGN.md and chapters gave one line back; 584 at
                                     # ca7009c149c1; 587 at e915c1724d; 588 at d94d2b0788; 584 at 1e8e05a7d8; 582 at
                                     # 121f4a75bf before row 26's paragraph; 574 at 9cb38a83a7; 548 at a7eaf8d6a1;
                                     # 573 at af0af6411f; 572 on storage step 2)
    (150, 565, 100_000, "diff"),
    (150, 566, 100_000, "diff"),
    (150, 568, 100_000, "diff"),
    (150, 569, 100_000, "diff"),
    (150, 570, 100_000, "diff"),     # the last reviewed size: rules and diff; the protocol is named as left out
    (150, 571, 100_000, "refused"),  # one line more: even the irreducible packet does not fit
    (150, 572, 100_000, "refused"),
    (261, 0, 100_000, "full"),
    (262, 0, 100_000, "full"),
    (268, 0, 100_000, "full"),       # former whole-source edge (that target: 311; ca7009c149c1: 286;
                                     # e915c1724d: 287; d94d2b0788: 288; 1e8e05a7d8: 284; 998836bfc2: 282;
                                     # 87c17e8df8: 280; 121f4a75bf before row 26's paragraph: 279; 9cb38a83a7: 272;
                                     # a7eaf8d6a1: 245; af0af6411f: 270; storage step 2: 269; a3f1f86e0f: 262;
                                     # 263 gave the diff on that tree)
    (269, 0, 100_000, "full"),
    (270, 0, 100_000, "full"),
    (272, 0, 100_000, "full"),
    (273, 0, 100_000, "full"),
    (274, 0, 100_000, "full"),       # the last measured size with the whole source
    (275, 0, 100_000, "diff"),       # one line more: the staged diff still fits
    (312, 0, 100_000, "diff"),
    (900, 0, 256_000, "full"),       # roomy control
]
_RULES = ["docs/CHECKLISTS.md#Shared Contract Ownership", "docs/architecture/10-key-invariants.md"]
_PROTOCOL = "docs/development/05-review-and-commit-protocol.md"
# The governance units (``## <address>`` in the packet, in its order) at the sizes where the selection gives way.
SELECTED = {
    (150, 253): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 254): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 255): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 256): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 257): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 261): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 262): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 263): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 264): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 266): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 267): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 268): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 269): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: principles 1–9 only)"],
    (150, 400): [*_RULES, _PROTOCOL],
    (150, 564): _RULES,
    (150, 565): _RULES,
    (150, 566): _RULES,
    (150, 568): _RULES,
    (150, 569): _RULES,
    (150, 570): _RULES,
}
# What a packet's seat is told of a matched unit it was not given (``governance_context.PACKET_LEFT_OUT``).
LEFT_OUT = {(150, 253): None, (150, 400): None, (150, 564): _PROTOCOL, (150, 565): _PROTOCOL,
            (150, 566): _PROTOCOL, (150, 568): _PROTOCOL, (150, 569): _PROTOCOL, (150, 570): _PROTOCOL,
            (900, 0): None}


def _unit_holds_its_source(root: pathlib.Path, text: str, address: str) -> bool:
    """Whether the packet carries, under ``address``, that unit's own source: a whole document's text, a section as
    its file holds it, or (an excerpt of principles 1–N) that section from its heading through the last line of its
    principle N, continuation lines included, under the excerpt's own heading. A richer delivery than the one named
    holds the shorter one's source too."""
    import re

    path, _, title = address.partition("#")
    if not title:
        return (root / path).read_text(encoding="utf-8").strip() in text
    if "(excerpt: " not in title:
        return _source_section(root, address) in text
    source = (root / path).read_text(encoding="utf-8")
    head = next(line for line in source.splitlines() if line.startswith("## " + title.split(" (excerpt", 1)[0]))
    section = _source_section(root, f"{path}#{head[3:]}")
    if title.endswith("(excerpt: the whole section)"):
        return section in text
    rows, number = section.splitlines(), re.search(r"\(excerpt: principles 1–(\d+) only\)$", title)[1]
    last = next(i for i, row in enumerate(rows) if row.startswith(f"{number}. "))
    end = next((i for i in range(last + 1, len(rows)) if rows[i][:1].strip()), len(rows))  # the first unindented line after it
    return "\n".join(rows[:end]).strip() in _delivered_unit(text, address)


FIXTURE_SENTINEL = "// fixture line 00007: "  # inside the source, outside the diff's hunk
RANK = {"refused": 0, "diff": 1, "full": 2}


def test_a_tool_less_packet_delivers_at_least_its_measured_delivery(tmp_path, monkeypatch):
    """The expectations in ``MEASURED_DELIVERY`` are what a packet seat is delivered for exactly these bytes ("full" =
    the touched file's whole source, "diff" = the diff with the snapshot omitted, "refused" = no packet), measured
    as the comment above the table says. The subject is frozen synthetic bytes; the books,
    their navigation, tier-1 governance, the builder and the cold sizing are the real ones, which is
    what this guards. A failure means the packet's fixed cost (navigation, tier-1 governance, the selected sections)
    grew past what was measured, so a change now loses its snapshot, a selected unit or its review. A legitimate
    re-measure follows only a deliberate change of that fixed cost, with its cause stated by source."""
    from ouroboros.tools import review as review_tool
    from ouroboros.tools.registry import ToolContext

    root = pathlib.Path(__file__).resolve().parents[1]
    for index, (touched, added, window, delivered) in enumerate(MEASURED_DELIVERY):
        _installed, subject = _installed_and_subject(tmp_path / str(index))
        (subject / "web" / "modules").mkdir(parents=True)
        (subject / "web" / "modules" / "fixture.js").write_bytes(_fixture_js(touched))
        _git(subject, "add", "-A")
        _git(subject, "commit", "-qm", "fixture source")
        with (subject / "web" / "modules" / "fixture.js").open("a", encoding="utf-8", newline="\n") as stream:
            stream.write("// Review one trailing comment.\n")
        if added:
            (subject / "web" / "tests").mkdir(parents=True)
            (subject / "web" / "tests" / "fixture.test.js").write_bytes(_fixture_js(added, "testing"))
        _git(subject, "add", "-A")
        ctx = ToolContext(repo_dir=subject, drive_root=tmp_path / "drive")
        ctx._review_iteration_count = 0
        frozen = freeze_subject(ctx, ReviewSubjectSpec("system_repo", str(subject), "index", surface="commit_gate",
                                                       governance_root=str(root), layer="body"))
        monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: window)
        where = f"packet fixed cost grew past the measured delivery: {(touched, added, window)}"
        try:
            text = build_two_part_brief(frozen, PACKET, drive_root=tmp_path / "drive",
                                        goal="Review these edits")["system"]
        except ValueError as refusal:
            assert delivered == "refused" and "REVIEW_BLOCKED" in str(refusal), where
            continue
        # The irreducible control is refused, not merely "no better than refused": a rendering that delivers it has
        # either passed the seat's bound or moved the boundary, and a moved boundary is re-measured one line past it.
        assert delivered != "refused", where
        omitted = "Full post-change snapshots were omitted" in text
        got = "diff" if omitted else "full"
        assert RANK[got] >= RANK[delivered], where  # strictly better than measured is not a failure
        if (touched, added) in SELECTED:
            import re

            assert re.findall(r"(?m)^## (docs/[^\n]*)$", text) == SELECTED[touched, added], where
            for address in SELECTED[touched, added]:  # the unit's own source under its heading, not the heading alone
                assert _unit_holds_its_source(root, text, address), (where, address)
        if (touched, added) in LEFT_OUT:
            from ouroboros.tools.governance_context import PACKET_LEFT_OUT

            told = [line for line in text.splitlines() if line.startswith(PACKET_LEFT_OUT)]
            withheld = LEFT_OUT[touched, added]
            assert len(told) == bool(withheld) and (not withheld or f"`{withheld}`" in told[0]), (where, told)
        staged = text.split("## Staged diff\n\n", 1)[1].split("\n\n## Changed files", 1)[0].strip()
        # the delivered diff section is exactly the frozen full or -U0 rendering: headers, order and context included
        assert staged in (frozen.diff_text.strip(), frozen.render_prompt_diff(0).strip()), where
        assert (FIXTURE_SENTINEL in text) == (not omitted), where  # the whole source is really there, or not
        if not omitted:  # a full-source rung carries every promised file body whole
            bodies = [(subject / "web" / "modules" / "fixture.js").read_text(encoding="utf-8")]
            bodies += [(subject / "web" / "tests" / "fixture.test.js").read_text(encoding="utf-8")] if added else []
            assert all(body.rstrip("\n") in text for body in bodies), where


def test_every_gate_variant_reads_one_structured_path_set_for_file_bodies(tmp_path, monkeypatch):
    """Default Git quotes a UTF-8 name in its display output; the gate's touched-file pack reads the NUL-decoded path
    set, so a pure rename to ``web/café.js`` arrives with its body on the synchronous, the read-only and the frozen
    gate, as it does through the public builder."""
    import contextlib

    from ouroboros.tools import git_review_cycle, review as review_tool
    from ouroboros.tools.registry import ToolContext
    from tests.review_pool_rosters import set_review_pool

    set_review_pool(monkeypatch, ["openai/packet-fixture"])
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: 1_000_000)
    _installed, repo = _installed_and_subject(tmp_path)
    for path, text in (("web/change-me.js", "// Only the renamed file holds THIS_RENAME_BODY.\n"),
                       ("web/gone.js", "// deleted\n")):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "installed web surface")
    _git(repo, "config", "core.quotePath", "true")
    _git(repo, "mv", "web/change-me.js", "web/café.js")
    _git(repo, "rm", "-q", "web/gone.js")
    (repo / "web" / "new.js").write_text("// brand new\n", encoding="utf-8")
    _git(repo, "add", "-A")
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "drive")
    frozen = freeze_subject(ctx, ReviewSubjectSpec("system_repo", str(repo), "index", surface="commit_gate",
                                                   governance_root=str(repo), layer="body"))

    def gate(subject, review_only):
        ctx._review_iteration_count = 0
        with contextlib.ExitStack() as wave:
            assert git_review_cycle._receptive_wave(ctx, wave, review_only=review_only) == (None, "")
            prepared, reason, exited = review_tool._prepare_unified_review(
                ctx, "review changed files", scope="paths", goal="Read the exact change", subject=subject)
        assert not exited and prepared, reason
        return prepared["prompt"]

    for label, prompt in (("synchronous", gate(None, False)), ("read-only", gate(None, True)),
                          ("frozen gate", gate(frozen, True))):
        assert "THIS_RENAME_BODY" in prompt and "web/café.js" in prompt, label



TARGET_ROWS = [  # (touched path, its row in the target's chapter-1 tree, verbatim) — reviewers' samples, rev-pr2h
    ('supervisor/workers.py', 'workers.py — pool: forkserver Linux, spawn elsewhere, never fork (why: its comment)'),
    ('supervisor/worker_owner_wait.py', 'worker_owner_wait.py — required owner wait lends active slot; task stays RUNNING, custodied (§5)'),
    ('supervisor/schedule_notes.py', 'schedule_notes.py — due `notify` → signed `reminder` System row (no model/retry)'),
    ('supervisor/task_reaper.py', 'task_reaper.py — off-loop reaper (timeout never retries, crash, idle, unready; unconfirmed death keeps reaping; mints no cancel intents) (§5)'),
    ('supervisor/steering.py', 'steering.py — host-minted `issuer` mailbox steering (refused during pending cancel; §6)'),
    ('ouroboros/owner_hurry.py', 'owner_hurry.py — task-local `kind=hurry` latch, one line for running work, never a chat message (§5)'),
    ('ouroboros/outcome_receipt_store.py', 'outcome_receipt_store.py — verification-receipt store; zero-run writes `incomplete`/`unknown` only (zero-run "complete" is unverifiable self-report)'),
    ('ouroboros/cost_projection.py', 'cost_projection.py — sole task-cost projection (`accounted_upper_bound_usd`, null ≠ $0.00; §6.2)'),
    ('ouroboros/delegate_start_claims.py', 'delegate_start_claims.py — serializes custody recheck/`START_REQUESTED`, releasing root/store locks before waits (§6.3)'),
    ('ouroboros/workspace_admission.py', 'workspace_admission.py — disjoint roots, Project binding, never system-repo fallback (§6 Owner routing verbs; CLI / Headless Boundary)'),
    ('ouroboros/review_slot_cancel.py', 'review_slot_cancel.py — typed cancel outcomes reporting only proof (`ReviewSessionSucceededResultUnavailable`, never "may still be live")'),
    ('web/modules/settings_language.js', 'i18n.js, settings_language.js — chrome-only translation overlay; chat prose, logs, code and owner names never walked (§3 Settings)'),
    ('web/modules/project_reference.js', 'project_reference.js, task_reference.js — sole Project and Main task doors (DESIGN)'),
    ('web/modules/model_chooser.js', 'model_roles.js, model_role_values.js, model_chooser.js — Settings/setup/wait role editor, saved-value maps and route chooser; catalogs never assign (§3 Navigation)'),
    ('supervisor/task_admission.py', 'task_admission.py — duplicate-ingress reservation fences before effects (§5)'),
    ('supervisor/schedule_occurrence.py', 'schedule_time.py, schedule_occurrence.py — cron/tz; at most one root per occurrence'),
    ('supervisor/direct_roots.py', 'direct_roots.py — retired: old file folded/removed at boot (§5)'),
    ('ouroboros/agent_startup_checks.py', 'agent_startup_checks.py — boot health (warning-only) and self-restart host adoption (§2)'),
    ('ouroboros/evolution_checkpoints.py', 'evolution_checkpoints.py, evolution_fingerprint.py — append-only campaign checkpoints; canonical objective repeat fingerprint'),
    ('ouroboros/cancel_intents.py', 'cancel_intents.py, cancel_retry_lineage.py — ingress, fenced claims and reciprocal retry proof (§5; §10.14–15)'),
    ('ouroboros/local_custody_repair.py', 'local_custody_repair.py, custody_owed.py — ended claims retire on proof; unwritten facts stay owed (§6 Owner Continue)'),
    ('ouroboros/custody_owed.py', 'local_custody_repair.py, custody_owed.py — ended claims retire on proof; unwritten facts stay owed (§6 Owner Continue)'),
    ('ouroboros/_usage_settlement.py', '_usage_settlement.py, video_order_receipts.py — settlement evidence outside the ledger transaction (§6.2)'),
    ('ouroboros/argv_budget.py', 'argv_budget.py — ARG_MAX byte admission (argv + env; checked by `skill_exec`)'),
    ('ouroboros/tools/media.py', 'media.py — `extract_pdf_text` (`ocr_pdf`; text layer, not OCR), `youtube_transcript`, `extract_video_frames`, `read_archive` (`archive_reader.py`; nothing extracted)'),
    ('ouroboros/tools/subagent_integration.py', 'subagent_integration.py — `integrate_subagent_patch` (protected-path gated, genesis refused), `compare_subagent_patches`'),
    ('ouroboros/desktop_media.py', 'desktop_media.py — GTK display probe, own-loopback audio grant (other shells keep native prompts; §8)'),
    ('ouroboros/tools/commit_gate.py', 'commit_gate.py — block classification, paid cycle cap, contract fingerprint'),
    ('ouroboros/force_remove.py', 'force_remove.py, unindexed.py — permission-granting `force_rmtree`; `.noindex` names'),
]


def _single_file_subject(tmp_path, path: str, source: bytes):
    """One repository whose index changes ``path`` by a trailing comment line; no installed tree is built."""
    from ouroboros.tools.registry import ToolContext

    repo = tmp_path / "subject"
    (repo / path).parent.mkdir(parents=True)
    _git(tmp_path, "init", "-q", str(repo))
    for key, value in (("user.email", "t@example.com"), ("user.name", "t"), ("commit.gpgsign", "false")):
        _git(repo, "config", key, value)
    (repo / path).write_bytes(source)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "fixture source")
    with (repo / path).open("a", encoding="utf-8") as stream:
        stream.write("// Review one trailing comment.\n")
    _git(repo, "add", "-A")
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "drive")
    ctx._review_iteration_count = 0
    return ctx, repo


@pytest.mark.parametrize("path, row", TARGET_ROWS)
def test_a_tool_less_reviewer_without_the_snapshot_gets_the_target_row_of_the_touched_file(tmp_path, monkeypatch,
                                                                                         path, row):
    """The target's chapter-1 tree row for a touched file (frozen here, verbatim) reaches a tool-less packet seat whose
    snapshot was omitted, as on the pre-PR target: the selector excerpts the directory's lines naming a touched file.
    A rule edited away in the directory turns this red."""
    from ouroboros.tools import review as review_tool

    root = pathlib.Path(__file__).resolve().parents[1]
    ctx, repo = _single_file_subject(tmp_path, path, _fixture_js(3000))
    frozen = freeze_subject(ctx, ReviewSubjectSpec("system_repo", str(repo), "index", surface="commit_gate",
                                                   governance_root=str(root), layer="body"))
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: 131_072)
    text = build_two_part_brief(frozen, PACKET, drive_root=tmp_path / "drive", goal="Review these edits")["system"]
    assert "Full post-change snapshots were omitted" in text, path
    assert row in text, (path, row)


def test_the_frozen_builder_reviews_a_conflict_anchor_outside_the_delta(tmp_path, monkeypatch):
    """A managed resolution that keeps a conflict file at its mechanical-merge bytes leaves it out of the Git delta;
    the reviewed set is the delta and the anchors (``ManagedReviewSubject.touched_paths``), as at the gate, so the
    packet's changed-files list names the anchor."""
    from ouroboros.tools.registry import ToolContext
    from tests import test_managed_review_subject as managed_fixture

    repo, simple, tx = managed_fixture._managed_resolution_repo(tmp_path, monkeypatch)
    _git(repo, "checkout", tx["m0_tree"], "--", "conflict.txt")  # the anchor back at its M0 bytes
    _git(repo, "add", "-A")
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "data", task_id=simple.task_id,
                      task_metadata=simple.task_metadata)
    frozen = freeze_subject(ctx, ReviewSubjectSpec("system_repo", str(repo), "index", surface="commit_gate",
                                                   layer="body"))
    assert frozen.managed is not None and "conflict.txt" not in {path for _s, path in frozen.name_status}
    system = build_two_part_brief(frozen, PACKET, goal="g", commit_message="m")["system"]
    for path in ("conflict.txt", "resolver_note.txt"):  # a reviewed path: a file heading, or a changed-files row
        assert f"\n### {path}\n" in system or path in system[system.index("## Changed files"):], path


def test_a_chapter_opening_naming_a_touched_file_is_sent_once(tmp_path, monkeypatch):
    """Chapter 12's first paragraph names ``ouroboros/place_arrivals.py``: the selector picks that paragraph for a
    change to it, and the packet navigation (which carries every introduction) then skips it, so the reviewer reads
    it once and its bytes are not paid twice (the gate assembles through the same governance selector)."""
    from ouroboros.reference_books import _preamble, load_reference_book
    from ouroboros.tools import review as review_tool

    root = pathlib.Path(__file__).resolve().parents[1]
    chapter = next(c for c in load_reference_book(root, "architecture").chapters
                   if c.source_path.endswith("12-host-service-companions-and-chat-ids.md"))
    opening = chapter.text_at(_preamble(chapter)).strip()
    assert "place_arrivals.py" in opening
    ctx, repo = _single_file_subject(tmp_path, "ouroboros/place_arrivals.py", b'"""Fixture."""\n')
    frozen = freeze_subject(ctx, ReviewSubjectSpec("system_repo", str(repo), "index", surface="commit_gate",
                                                   governance_root=str(root), layer="body"))
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: 1_000_000)
    built = build_two_part_brief(frozen, PACKET, drive_root=tmp_path / "drive", goal="Review these edits")["system"]
    assert built.count(opening) == 1


# Real history replayed by a reviewer (rev-pr2j), frozen as synthetic files of the same names and sizes and the same
# numbers of changed lines: (paths with (added, deleted, bytes before), window, the target's rung, the governance units
# it selected, by the address the packet heads each with). The window is the smallest 50-token step at which this
# packet carries both units (``MEASURED_DELIVERY``'s comment; that target: 100,000 for both), one step less leaves the
# directory's rows out and names them as left out. Re-measured 3 Dec 2026 at 1e8e05a7d8: razzant/ouroboros#4789
# lengthened chapter 10, which every body packet inlines whole (d94d2b0788: 100,250 and 101,350; the same grid with
# only that chapter reverted gives them back). Re-measured 4 Dec 2026 at 037e3d70fa: razzant/ouroboros#4818's longer
# CHECKLISTS row 13 (1e8e05a7d8: 100,400 and 101,450). Re-measured 5 Dec 2026 at 992a11329f: razzant/ouroboros#4896's
# sentence in the review protocol chapter (998836bfc2: 100,450 and 101,550). Re-measured 7 Dec 2026 at 1587089a58:
# razzant/ouroboros#5034's sentence in principle 2 of the design bible, whose section both packets inline whole
# (87c17e8df8: 100,550 and 101,650; the rows and the contracts section they carry are as they were). The first change
# also leaves the rows out again from 100,700 to 100,850 (87c17e8df8: 100,650 to 100,800; 998836bfc2: 100,550 to
# 100,600; 1e8e05a7d8: 100,500 to 100,600; d94d2b0788: 100,300 to 100,450), a band the settle step had before these
# re-measures; it is named as left out. Re-measured 8 Dec 2026 with the target at 121f4a75bf merged in: the
# owner-approved paragraph of row 26 of docs/CHECKLISTS.md (628 characters more in every body packet; 121f4a75bf
# before it: 100,600 and 101,700). The first change carries its contracts without the directory rows from 100,750 to
# 100,900, both from 100,950, and leaves the rows out once more at 101,050 (both again from 101,100); the second
# carries both from 102,050. Re-measured 9 Dec 2026 at a7eaf8d6a1 (8cd6445aab: 101,050 and 102,100):
# razzant/ouroboros#5160's invariant 32 and razzant/ouroboros#5172's standing disclosure in docs/CHECKLISTS_ARCHIVE.md
# and Closed roads line in chapter 10 (``MEASURED_DELIVERY``'s comment). Scanned in 50-token steps from 101,000 and
# 102,000: the first change carries the rows alone up to 101,650 and from 101,850 to 102,050, neither unit from
# 101,700 to 101,800, its contracts without the rows from 102,100 to 102,200, and both from 102,250 (through 103,500);
# the second carries the rows alone up to 103,150, its contracts without them from 103,200 to 103,300, and both from
# 103,350 (through 104,500). Re-measured 9 Dec 2026 on the storage step 2 branch: chapter 6.6, split out of 6.1
# (``MEASURED_DELIVERY``'s comment). Scanned in 50-token steps: the first change carries the rows alone up to 101,700
# and from 101,950 to 102,150, neither unit from 101,750 to 101,900, its contracts without the rows from 102,200 to
# 102,250, and both from 102,300; the second carries the rows alone up to 103,200, its contracts without them from
# 103,250 to 103,350, and both from 103,400; at 100,000 its rows still ride (the settle step leaves them out from
# 99,850 to 99,950). Re-scanned 11 Dec 2026 with the target at a3f1f86e0f merged in (``MEASURED_DELIVERY``'s comment):
# neither these windows nor the thirteen-module step below had been scanned on a tree with BIBLE.md's static-prefix
# tightening (8e9e5917f5 re-measured only ``MEASURED_DELIVERY``; the storage branch's scan, a419855ac5, does not descend
# from it), which left both parents' windows above the smallest step. The first change carries the rows alone at
# 100,900, from 101,150 to 101,300 and at 101,450, neither unit from 100,950 to 101,100, its contracts without the rows
# at 101,350 and 101,400, and both from 101,500 (through 103,400); the second carries the rows alone at 102,000 and from
# 102,200 to 102,400, neither unit from 102,050 to 102,150, its contracts without them from 102,450 to 102,550, and both
# from 102,600 (through 104,500). With this tree's code the target's documents give both from 101,500 and 102,550.
UI_CONTRACTS = "docs/architecture/03-web-ui-pages-and-buttons.md#Navigation and shared UI contracts"
DIRECTORY_ROWS = "docs/architecture/01-module-directory.md#opening block 2 (excerpt: its lines naming a touched file)"
CI_TOPOLOGY = "docs/architecture/08-git-branching-ci-and-build.md#CI topology"
# The change 0bd22b704587 (eleven files, ``scripts/context_gate.py`` among them), whose reviewer needs the CI trust
# rules. The inline share alone left that section out over a band of route windows although the packet had room
# (razzant/ouroboros#4419): 340,892-341,068 on the target at ca7009c149c1, 340,892-344,811 with this change's
# governance text. The replayed windows are the two ends of that band; the packet's own room carries the section there.
CI_CHANGE = {"docs/architecture/06-agent-core.md": (1, 1, 183_469), "ouroboros/context.py": (4, 4, 79_955),
             "ouroboros/context_start_bound.py": (1, 2, 10_795), "ouroboros/loop_tool_execution.py": (5, 5, 83_684),
             "ouroboros/tool_connections.py": (9, 49, 14_396), "ouroboros/tools/compact_context.py": (1, 5, 58_797),
             "ouroboros/tools/tool_discovery.py": (12, 158, 42_584), "scripts/context_gate.py": (0, 1, 5_598),
             "tests/test_context_start_bound.py": (1, 1, 32_393), "tests/test_nano_connections.py": (0, 383, 24_504),
             "tests/test_tool_connections.py": (4, 6, 42_846)}
HISTORY = [
    ({"docs/DESIGN.md": (1, 1, 321_047), "web/ui.css": (0, 2, 120_198)}, 101_500, "diff", (UI_CONTRACTS, DIRECTORY_ROWS)),
    ({"docs/DESIGN.md": (1, 1, 317_362), "tests/test_phone_keyboard_recovery_browser.py": (5, 5, 81_942),
      "tests/test_ui_coherence_browser.py": (1, 1, 89_734), "web/ui.css": (1, 1, 113_592)}, 102_600, "diff",
     (UI_CONTRACTS, DIRECTORY_ROWS)),
    # the same change at 100,000, where no rendering holds all the share selected: its units return in its order, each
    # against the packet's measured size, so the directory's rows (108 tokens) ride; a sum of standalone prices had
    # left them out. The contracts (1,538, never the share's own here) do not fit beside them and are named as left out.
    ({"docs/DESIGN.md": (1, 1, 317_362), "tests/test_phone_keyboard_recovery_browser.py": (5, 5, 81_942),
      "tests/test_ui_coherence_browser.py": (1, 1, 89_734), "web/ui.css": (1, 1, 113_592)}, 100_000, "diff",
     (DIRECTORY_ROWS,)),
    (CI_CHANGE, 340_892, "diff", (CI_TOPOLOGY,)),
    (CI_CHANGE, 344_811, "diff", (CI_TOPOLOGY,)),
]


def _delivered_unit(text: str, address: str) -> str:
    """What a packet carries under one governance address (``## <source>#<title>``), up to its next unit."""
    head = f"## {address}\n\n"
    assert text.count(head) == 1, address
    return text.split(head, 1)[1].split("\n\n## ", 1)[0].strip()


def _source_section(root: pathlib.Path, address: str) -> str:
    """That section as its chapter's file holds it: its heading through the line before the next heading of its
    level or above."""
    import re

    chapter, title = address.split("#", 1)
    source = (root / chapter).read_text(encoding="utf-8")
    head = re.search(rf"(?m)^(#+) {re.escape(title)}$", source)
    following = re.search(rf"(?m)^#{{1,{len(head[1])}}} ", source[head.end():])
    return source[head.start():head.end() + following.start() if following else len(source)].strip()


def _directory_rows(root: pathlib.Path, touched) -> list[str]:
    """The module directory's own lines that name a touched file as a whole token (its path or its file name)."""
    import re

    names = {name for path in touched for name in (path, path.rsplit("/", 1)[-1])}
    listing = (root / DIRECTORY_ROWS.split("#", 1)[0]).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in listing
            if any(re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", line) for name in names)]


def _lines(count: int, word: str) -> str:
    return "".join(f"/* {word} line {index:05d}: " + "x" * 60 + " */\n" for index in range(count))


def _whole_file_marker(path: str) -> str:
    """A line only ``path``'s whole file holds: its first, unchanged, so outside every hunk of the diff."""
    return f"/* {path}: the whole file */\n"


def _replayed_subject(tmp_path, files: dict, edits=(), marked=()) -> pathlib.Path:
    """A repository whose index changes each of ``files`` (path: added lines, deleted lines, bytes before) by synthetic
    lines of those sizes and each of ``edits`` (path, before, after) whole, written with LF on every system (Windows
    would write CRLF, and the packet's sizes with it). Each of ``marked`` opens with its ``_whole_file_marker``."""
    repo = tmp_path / "subject"
    repo.mkdir()
    _git(repo, "init", "-q")
    for key, value in (("user.email", "t@example.com"), ("user.name", "t"), ("commit.gpgsign", "false")):
        _git(repo, "config", key, value)
    for path, (added, deleted, size) in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text((_whole_file_marker(path) if path in marked else "")
                                 + _lines(max(size // 80, deleted + 1), "base"), encoding="utf-8", newline="\n")
    for path, before, _after in edits:
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(before, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    for path, (added, deleted, _size) in files.items():
        body = (repo / path).read_text(encoding="utf-8").split("\n")
        body = body[:len(body) - 1 - deleted] + [line for line in _lines(added, "new").split("\n") if line] + [""]
        (repo / path).write_text("\n".join(body), encoding="utf-8", newline="\n")
    for path, _before, after in edits:
        (repo / path).write_text(after, encoding="utf-8", newline="\n")
    _git(repo, "add", "-A")
    return repo


def _frozen_index(repo: pathlib.Path, drive: pathlib.Path):
    """The gate's context and frozen subject for ``repo``'s index, governed by this checkout's own documents."""
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=repo, drive_root=drive)
    ctx._review_iteration_count = 0
    root = pathlib.Path(__file__).resolve().parents[1]
    return ctx, freeze_subject(ctx, ReviewSubjectSpec("system_repo", str(repo), "index", surface="commit_gate",
                                                      governance_root=str(root), layer="body"))


def _whole_file_under_its_heading(text: str, repo: pathlib.Path, path: str) -> bool:
    """Whether the packet carries ``path``'s whole post-change file right under its own heading, as the pack renders
    it: the body itself is the proof, not the heading."""
    from ouroboros.tools.review_prompt_text import format_prompt_code_block

    head, body = f"\n### {path}\n", (repo / path).read_text(encoding="utf-8")
    return head in text and text.split(head, 1)[1].startswith(
        format_prompt_code_block(body, pathlib.PurePath(path).suffix.lstrip(".")))


@pytest.mark.parametrize("files, window, rung, sections", HISTORY)
def test_replayed_history_keeps_the_target_sections_and_directory_rows(tmp_path, monkeypatch, files, window, rung,
                                                                      sections):
    """A chapter opening already carried by the packet navigation is not selected again, so the change-specific share
    goes to the sections and directory rows the pre-PR target selected for the same paths (measured 27 Nov 2026 at
    7981018bb40e with the target's governance code and documents), at the window ``HISTORY`` holds each to. Each
    unit is read where the packet heads it and compared with its source: a section's whole text as its chapter's
    file holds it, the directory's own rows that name a touched file, all of them and no other."""
    from ouroboros.tools import review as review_tool

    root = pathlib.Path(__file__).resolve().parents[1]
    _ctx, frozen = _frozen_index(_replayed_subject(tmp_path, files), tmp_path / "drive")
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: window)
    text = build_two_part_brief(frozen, PACKET, drive_root=tmp_path / "drive", goal="Review")["system"]
    got = "diff" if "Full post-change snapshots were omitted" in text else "full"
    assert RANK[got] >= RANK[rung]
    for address in sections:
        unit = _delivered_unit(text, address)
        if address == DIRECTORY_ROWS:
            assert [row.strip() for row in unit.splitlines()] == _directory_rows(root, files) != [], address
        else:
            assert unit == _source_section(root, address), address
    if CI_TOPOLOGY in sections:  # the rules this change is reviewed by: who runs keyless, what may hold credentials
        trust = [row for row in _delivered_unit(text, CI_TOPOLOGY).splitlines()
                 if row.startswith(("| Context PRs", "| Read-only checks", "| Trusted skill matrix"))]
        assert len(trust) == 3, trust
    if window == 100_000:
        from ouroboros.tools.governance_context import PACKET_LEFT_OUT

        [told] = [line for line in text.splitlines() if line.startswith(PACKET_LEFT_OUT)]
        assert f"`{UI_CONTRACTS}`" in told and DIRECTORY_ROWS not in told


MODULE_SIZE = "docs/development/03-module-size-and-complexity.md"
SHUTDOWN = "docs/architecture/09-shutdown-and-process-cleanup.md"
PANIC_PATH = f"{SHUTDOWN}#Panic path"  # the section that names ``panic_source.py``
SMALL_CHANGE = {"web/ui.css": (1, 1, 2_000), "docs/DESIGN.md": (1, 1, 2_000)}
ORIGINAL_CHANGE = {**HISTORY[0][0], MODULE_SIZE: (1, 1, 15_916)}  # HISTORY's first, touching that chapter too


def _ladder(monkeypatch) -> dict:
    """The fit ladder measured. The governance share is taken against ``state["window"]`` and the input limit is
    ``state["limit"]`` (``calibrated_input_token_limit``); every rendering the ladder assembles is recorded as (with
    full files, with the -U3 diff ``state["staged"]``, words, evidence, history, estimated tokens) and every settle as
    (no rendering fit, the settled packet's size). A probe at a limit nothing fits walks the whole ladder, so a test
    derives its limits from the sizes measured, never from fixed windows that any edit of the books moves."""
    from ouroboros.tools import governance_context, review_admission
    from ouroboros.tools import review as review_tool

    state = {"window": 1, "limit": 1, "staged": "", "steps": [], "settles": []}
    assemble, settle = review_admission.assemble_packet_prompt, governance_context.settled_by_fit

    def record(**parts):
        prompt, stable = assemble(**parts)
        state["steps"].append((parts["files_section"] != review_admission.triad_fit_note(),
                               parts["diff_text"].strip() == state["staged"].strip(), parts["words_section"],
                               parts["task_evidence_section"], parts["review_history_section"],
                               review_tool.estimate_tokens(prompt)))
        return prompt, stable

    def settled(selection, tokens, limit, measure):
        chosen = settle(selection, tokens, limit, measure)
        state["settles"].append((tokens > limit, measure(chosen)))  # measuring it settles it, as the ladder does next
        return chosen

    monkeypatch.setattr(review_admission, "assemble_packet_prompt", record)
    monkeypatch.setattr(governance_context, "settled_by_fit", settled)
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: state["window"])
    monkeypatch.setattr(review_tool, "calibrated_input_token_limit", lambda *a, **k: state["limit"])
    monkeypatch.setattr(review_admission, "density_probe_before_size_refusal", lambda *a, **k: "no_sample")
    return state


def _renderings(state) -> dict:
    """The probed ladder's renderings, each at its first measured size, in the ladder's order (a later pass that
    renders one again, the governance fallback's, does not replace it)."""
    first: dict = {}
    for *rendering, tokens in state["steps"]:
        first.setdefault(tuple(rendering), tokens)
    return first


def _limits(state) -> dict:
    """The limits a probe gives a packet with no optional sections: its full files and no room ("full"), the fit
    note's -U3 rendering and no room ("note"), and no rendering fit with the share's selection taken out ("bare")."""
    sizes = {rendering[:2]: tokens for rendering, tokens in reversed(_renderings(state).items())}
    return {"full": sizes[True, True], "note": sizes[False, True], "bare": state["settles"][-1][1]}


def _brief(state, frozen, drive, limit: int):
    """The packet seat's brief at ``limit``, or None where the irreducible packet is refused."""
    state.update(limit=limit, staged=frozen.diff_text, steps=[], settles=[])
    try:
        return build_two_part_brief(frozen, PACKET, drive_root=drive, goal="Review")["system"]
    except ValueError:
        return None


# A touched governance chapter that matches the change (razzant/ouroboros#4922), at limits derived from the packet's
# own measured renderings (``_ladder``, ``_limits``): (the candidate's chapter, the share's window, the limit, the
# places carrying the installed chapter). The candidate rewrote the chapter or holds the installed text word for word.
# A window of 1 gives the share no room, so the packet's own room decides; 10**7 lets it select every matched unit.
# "roomy" is room for every unit. Before the correction the rewritten chapter rode in the candidate's file at "full",
# the installed rule in neither place.
TOUCHED_CHAPTER = [
    ("rewritten", 1, "full", {"pack", "named"}),
    ("rewritten", 1, "roomy", {"pack", "inline"}),
    ("rewritten", 1, "note", {"named"}),
    ("installed", 1, "full", {"pack"}),
    ("installed", 1, "roomy", {"pack"}),
    ("installed", 1, "note", {"named"}),
    ("rewritten", 10**7, "bare", {"named"}),
]


def test_a_touched_chapter_rides_in_its_full_file_only_while_it_holds_the_installed_text(tmp_path, monkeypatch):
    """A touched governance chapter's installed text rides in the packet's full file only while that file holds it
    word for word: then it is neither named as left out nor inlined a second time. A candidate that rewrote it carries
    none of the installed rule, a matched unit like any other: inline where the packet holds it, else named on the
    packet's left-out line, never in neither place; once the fit ladder drops the full files, the word-for-word one is
    such a unit too. Each place is read by its text: the full file by its body under its own heading, the governing
    chapter by its whole text under its own heading, the name on the left-out line."""
    from ouroboros.tools.governance_context import PACKET_LEFT_OUT

    installed = (pathlib.Path(__file__).resolve().parents[1] / MODULE_SIZE).read_text(encoding="utf-8")
    edits = {"rewritten": (installed, _whole_file_marker(MODULE_SIZE) + _lines(200, "proposed")),
             "installed": (installed + "An older closing line.\n", installed)}
    state = _ladder(monkeypatch)
    for candidate, window in dict.fromkeys((row[0], row[1]) for row in TOUCHED_CHAPTER):
        (tmp_path / f"{candidate}-{window}").mkdir()
        repo = _replayed_subject(tmp_path / f"{candidate}-{window}", SMALL_CHANGE, [(MODULE_SIZE, *edits[candidate])])
        _ctx, frozen = _frozen_index(repo, tmp_path / "drive")
        state["window"] = window
        assert _brief(state, frozen, tmp_path / "drive", 1) is None  # the probe: no rendering fits a limit of 1
        limits = {**_limits(state), "roomy": 10**9}
        for mode, carried in [(row[2], row[3]) for row in TOUCHED_CHAPTER if row[:2] == (candidate, window)]:
            text = _brief(state, frozen, tmp_path / "drive", limits[mode])
            told = "".join(line for line in text.splitlines() if line.startswith(PACKET_LEFT_OUT))
            places = {place for place, held in (("pack", _whole_file_under_its_heading(text, repo, MODULE_SIZE)),
                                                ("inline", f"## {MODULE_SIZE}\n\n{installed.strip()}" in text),
                                                ("named", f"`{MODULE_SIZE}`" in told)) if held}
            where = (candidate, window, mode, places)
            assert places == carried, where
            assert ("Full post-change snapshots were omitted" in text) == (mode in ("note", "bare")), where
            assert state["settles"][-1][0] == (mode == "bare"), where


def test_a_section_of_a_touched_architecture_chapter_rides_with_its_file_only_while_it_holds_the_installed_text(
        tmp_path, monkeypatch):
    """A change to ``ouroboros/panic_source.py`` matches chapter 9's Panic path section, and the change touches that
    chapter too; the share has no room (window 1) and the packet none beside its rendering. While the packet's full
    file holds the installed chapter word for word, the section rides in it: not named as left out, not inlined under
    its own heading, its text in the packet once, inside that file's body. A rewritten chapter (its own closing line
    the marker) carries none of the installed section, which is then named; with the files dropped (the fit note)
    the word-for-word one is named too."""
    from ouroboros.tools.governance_context import PACKET_LEFT_OUT

    root = pathlib.Path(__file__).resolve().parents[1]
    installed, section = (root / SHUTDOWN).read_text(encoding="utf-8"), _source_section(root, PANIC_PATH)
    marker = "A closing line only the rewritten chapter holds.\n"
    edits = {"installed": (installed + "An older closing line.\n", installed), "rewritten": (installed, installed + marker)}
    state = _ladder(monkeypatch)
    for candidate, modes in (("installed", ("full", "note")), ("rewritten", ("full",))):
        (tmp_path / candidate).mkdir()
        repo = _replayed_subject(tmp_path / candidate, {"ouroboros/panic_source.py": (1, 1, 2_000)},
                                 [(SHUTDOWN, *edits[candidate])])
        _ctx, frozen = _frozen_index(repo, tmp_path / "drive")
        assert _brief(state, frozen, tmp_path / "drive", 1) is None
        limits = _limits(state)
        for mode in modes:
            text = _brief(state, frozen, tmp_path / "drive", limits[mode])
            told = "".join(line for line in text.splitlines() if line.startswith(PACKET_LEFT_OUT))
            rides, where = candidate == "installed" and mode == "full", (candidate, mode)
            assert (f"`{PANIC_PATH}`" not in told) == rides and f"\n## {PANIC_PATH}\n" not in text, where
            assert _whole_file_under_its_heading(text, repo, SHUTDOWN) == (mode == "full"), where
            if rides:  # once, and inside the chapter's own body
                assert text.count(section) == 1 and section in text.split(f"\n### {SHUTDOWN}\n", 1)[1], where
            assert (marker in text) == (candidate == "rewritten"), where


def test_the_gate_settles_a_riding_chapter_again_when_its_touched_pack_fails(tmp_path, monkeypatch):
    """The gate's touched-file pack fails after the share left a touched chapter to ride in its full file (the
    candidate holds the installed text word for word; window 1 gives the share no room). That file is then not in the
    packet, which says the pack is unavailable, and the installed chapter is named on the packet's left-out line at
    its first rendering's own size, inline where the packet holds it: the exception path takes every file's carrying
    away and settles the selection again. With no room beside the rendering, the fit's own settlement adds nothing,
    so nothing else can bring the chapter back."""
    from ouroboros.tools import review as review_tool
    from ouroboros.tools.governance_context import PACKET_LEFT_OUT
    from ouroboros.tools.review_file_pack import build_touched_file_pack
    from tests.review_pool_rosters import set_review_pool

    installed = (pathlib.Path(__file__).resolve().parents[1] / MODULE_SIZE).read_text(encoding="utf-8")
    repo = _replayed_subject(tmp_path, SMALL_CHANGE, [(MODULE_SIZE, installed + "An older closing line.\n", installed)])
    ctx, frozen = _frozen_index(repo, tmp_path / "drive")
    state, shares, select = _ladder(monkeypatch), [], review_tool._triad_governance_context

    def _pack(root, paths, **kw):  # the chapter's own entry builds, the pack then fails on another touched file
        if paths == ["web/ui.css"]:
            raise OSError("web/ui.css: unreadable")
        return build_touched_file_pack(root, paths, **kw)

    monkeypatch.setattr(review_tool, "_triad_governance_context",
                        lambda *a, **k: shares.append(select(*a, **k)) or shares[-1])
    monkeypatch.setattr(review_tool, "build_touched_file_pack", _pack)
    monkeypatch.setattr(review_tool, "_preflight_check", lambda *a: None)
    set_review_pool(monkeypatch, [PACKET["model"]])

    def gate(limit: int):
        state.update(limit=limit, staged=frozen.diff_text, steps=[], settles=[])
        return review_tool._prepare_unified_review(ctx, "Review", subject=frozen)

    assert gate(1)[2]  # the probe: no rendering fits a limit of 1
    for limit, place in ((_limits(state)["full"], "named"), (10**9, "inline")):
        prepared, early, exited = gate(limit)
        assert not exited and prepared, (limit, early)
        share = shares[-1]  # the share's own selection: the chapter rides, neither inline nor left out
        assert MODULE_SIZE not in share.inline_whole_documents and not any(
            path.startswith(MODULE_SIZE) for path, _cost in share.left_out), limit
        text = prepared["prompt"]
        told = "".join(line for line in text.splitlines() if line.startswith(PACKET_LEFT_OUT))
        assert "(touched file pack unavailable: web/ui.css: unreadable)" in text, limit
        assert not _whole_file_under_its_heading(text, repo, MODULE_SIZE), limit
        got = {(True, False): "named", (False, True): "inline"}.get(
            (f"`{MODULE_SIZE}`" in told, f"## {MODULE_SIZE}\n\n{installed.strip()}" in text))
        assert got == place, (limit, got)


@functools.lru_cache(maxsize=None)
def _opening_blocks(root: pathlib.Path, path: str) -> tuple:
    """A chapter's opening blocks as the governance selector cuts them, read once per session."""
    from ouroboros.reference_books import load_reference_book
    from ouroboros.tools.governance_context import _opening_units

    chapter = next(c for c in load_reference_book(root, "architecture").chapters if c.source_path == path)
    return tuple(text.strip() for _start, text, _is_code in _opening_units(chapter))


def _unit_fragments(root: pathlib.Path, head: str, touched) -> list | None:
    """What a packet heading a governance unit must hold of its source, for the units ``_unit_holds_its_source`` does
    not read: a chapter's opening block as the selector cuts it, or the directory's own rows naming a touched file."""
    path, _, title = head.partition("#")
    if not title.startswith("opening block"):
        return None
    if "(excerpt: " in title:
        return _directory_rows(root, touched)
    return [_opening_blocks(root, path)[int(title.split()[2]) - 1]]


def _holds(root: pathlib.Path, text: str, head: str, touched) -> bool:
    fragments = _unit_fragments(root, head, touched)
    return _unit_holds_its_source(root, text, head) if fragments is None else all(part in text for part in fragments)


def _unit_path(head: str) -> str:
    """The manifest path a packet's governance heading names: a DESIGN bible excerpt is headed by its title, every
    other unit by its path."""
    from ouroboros.tools.governance_context import _DESIGN_BIBLE_PATH, _DESIGN_PRINCIPLES_PATH

    if not head.startswith(f"{_DESIGN_BIBLE_PATH} (excerpt: "):
        return head
    return _DESIGN_BIBLE_PATH if head.endswith("(excerpt: the whole section)") else _DESIGN_PRINCIPLES_PATH


def _priority(selection) -> dict:
    """Each matched unit's rank in the agreed ladder, as a packet's first selection holds it: the units its inline
    share admitted, then the rest, each in the order it was considered (its manifest's order). The packet's own
    size returns units in that order (``settled_by_fit``)."""
    share = {path for path, _cost in selection.share_admitted}
    matched = [row["path"] for row in selection.manifest if row["tier"] in (2, 3) and (
        row["disposition"] == "inline" or "share exhausted" in row["reason"] or "left out for fit" in row["reason"])]
    return {path: (path not in share, index) for index, path in enumerate(matched)}


def _exchange_faults(lost, gained, before, after, priority) -> list:
    """The governance units a larger packet gave up for nothing that outranks them. A fuller form of the change's own
    evidence (``before``, ``after``: the two packets' evidence ranks) may displace only a unit beyond the inline
    share's own selection; a unit the share admitted, the top of the agreed ladder (``_priority``), gives way only to
    a unit gained that ranks above it. A unit without a rank there ranks below every ranked one."""
    import math

    fuller = any(gain > had for had, gain in zip(before, after))
    rank = lambda head: priority.get(_unit_path(head), (True, math.inf))  # noqa: E731
    return sorted(head for head in lost
                  if not (fuller and rank(head)[0]) and not any(rank(new) < rank(head) for new in gained))


def test_a_larger_packet_may_not_trade_a_higher_rule_for_a_lower_listing():
    """The exchange rule the gate's walk holds every pair of neighbouring limits to: the review protocol given up for
    the module directory's rows, with the same evidence, is a fault; the other way round it is not; a gain the agreed
    ladder does not rank buys nothing. A fuller form of the change's evidence may take the place of a unit beyond the
    share's own selection (the rows), never of one the share admitted (the protocol)."""
    priority = {_PROTOCOL: (False, 0), MODULE_SIZE: (False, 1), DIRECTORY_ROWS: (True, 5)}
    same, fuller = (False, False, False, False, False), (False, True, False, False, False)
    assert _exchange_faults({_PROTOCOL}, {DIRECTORY_ROWS}, same, same, priority) == [_PROTOCOL]
    assert _exchange_faults({DIRECTORY_ROWS}, {_PROTOCOL}, same, same, priority) == []
    assert _exchange_faults({_PROTOCOL}, {DIRECTORY_ROWS}, same, fuller, priority) == [_PROTOCOL]
    assert _exchange_faults({DIRECTORY_ROWS}, set(), same, fuller, priority) == []
    assert _exchange_faults({DIRECTORY_ROWS}, {f"{SHUTDOWN}#Unranked"}, same, same, priority) == [DIRECTORY_ROWS]
    assert _exchange_faults({MODULE_SIZE, DIRECTORY_ROWS}, {_PROTOCOL}, same, same, priority) == []


def test_the_original_change_is_covered_at_every_limit_of_the_gate(tmp_path, monkeypatch):
    """razzant/ouroboros#4922's change (``HISTORY``'s first), touching a governance chapter too and with every optional
    section a gate packet has (changed source words, recorded task evidence, a dispute history), at the gate across
    input limits that walk its whole ladder, derived from the packet's own measured renderings (``_ladder``): each
    rendering's exact size, one token below the whole reading and below the -U0 rendering, and the irreducible packet,
    with a governance share that selects every matched unit (window 10**7) and one that selects none (window 1). At
    each limit the ladder ends on the first rendering that fits it (else the -U0 one, settled by fit); the diff is the
    subject's own -U3 or -U0 rendering, every touched file is whole under its own heading (read by its body, and a
    touched document also by the line only its full file holds) or every one is omitted, each optional section is
    there once, whole or in its shorter form, and every matched governance unit is carried with its source text,
    rides in its own full file holding the installed text, or is named as left out (DESIGN's own form is said by its
    map). The touched module-size chapter, rewritten, is inline or named. At each rendering's own size every unit the
    share admitted is there. Between neighbouring limits a unit the larger packet no longer holds gives way only to a
    unit ranked above it or, beyond the share's own selection, to a fuller form of the change's own evidence
    (``_exchange_faults``). The ladder takes each step once, so a rendering it left behind is not revisited: that is
    not asserted."""
    import re

    from ouroboros.review_words import HEADING
    from ouroboros.tools import review as review_tool
    from ouroboros.tools.governance_context import PACKET_LEFT_OUT
    from tests.review_pool_rosters import set_review_pool

    old, new = "The notebook is blue.", "The notebook is green."
    caption = ("web/modules/caption.js", f'export const caption = "{old}";\n', f'export const caption = "{new}";\n')
    marked = [path for path in ORIGINAL_CHANGE if path.startswith("docs/")]  # the touched governance documents
    repo = _replayed_subject(tmp_path, ORIGINAL_CHANGE, [caption], marked)
    touched, root = [*ORIGINAL_CHANGE, caption[0]], pathlib.Path(__file__).resolve().parents[1]
    governing = (root / MODULE_SIZE).read_text(encoding="utf-8").strip()
    preview = "Browser check: the caption reads green on the settings page. " * 20
    evidence = {"task_id": "t-grid", "selected_count": 1, "unselected_count": 0, "source_complete": True,
                "gap_count": 0, "source_chars": len(preview), "source_status": "ready", "preview": preview,
                "source_ref": {"path": "evidence.txt", "sha256": "0" * 64}}
    history = {"whole": "## Fixture dispute history\n\n" + "Round: a finding and its answer, recorded whole.\n" * 400,
               "short": "## Fixture dispute history\n\nThe last round only.\n", "choice": True}
    set_review_pool(monkeypatch, [PACKET["model"]])
    monkeypatch.setattr(review_tool, "_preflight_check", lambda *a: None)
    monkeypatch.setattr(review_tool, "_review_history_brief", lambda *a, **k: history)
    state, selections, select = _ladder(monkeypatch), [], review_tool._triad_governance_context
    monkeypatch.setattr(review_tool, "_triad_governance_context",
                        lambda *a, **k: selections.append(select(*a, **k)) or selections[-1])
    ctx, frozen = _frozen_index(repo, tmp_path / "drive")
    diffs = (frozen.diff_text.strip(), frozen.render_prompt_diff(0).strip())

    def ranked(files, u3, words, task_evidence, review_history) -> tuple:  # a rendering's evidence, as the text says
        return files, u3, f'"{old}" → "{new}"' in words, preview in task_evidence, history["whole"] in review_history

    def gate(limit: int):
        state.update(limit=limit, staged=frozen.diff_text, steps=[], settles=[])
        ctx._commit_review_evidence = dict(evidence)
        return review_tool._prepare_unified_review(ctx, "Review", subject=frozen)

    for window in (10**7, 1):
        state["window"] = window
        _prepared, _early, exited = gate(1)  # the probe: no rendering fits, the irreducible packet is refused
        assert exited, window
        renderings = [(ranked(*rendering), tokens) for rendering, tokens in _renderings(state).items()]
        bare, priority = state["settles"][-1][1], _priority(selections[-1])
        sizes = {rank: tokens for rank, tokens in renderings}  # whole, short history, compact evidence, fit note, -U0
        assert len(sizes) == 5 and all(larger > smaller for (_r, larger), (_s, smaller) in zip(renderings, renderings[1:]))
        whole, u0 = renderings[0][1], renderings[-1][1]
        limits = sorted([*sizes.values(), u0 - 1, bare] if window > 1 else [u0, sizes[False, True, False, False,
                                                                                     False], whole - 1, whole])
        share = {path for path, _cost in selections[-1].share_admitted}  # the share's own selection, its ladder top
        chapter_inline = MODULE_SIZE in share
        seen = []
        for limit in limits:
            prepared, early, exited = gate(limit)
            assert not exited and prepared, (window, limit, early)
            text, where = prepared["prompt"], (window, limit)
            full = "Full post-change snapshots were omitted" not in text
            # every touched file whole right under its own heading, or none: its body and its own line, not the heading
            assert [_whole_file_under_its_heading(text, repo, path) for path in touched] == [full] * len(touched), where
            assert [text.count(_whole_file_marker(path)) for path in marked] == [int(full)] * len(marked), where
            staged = text.split("## Staged diff\n\n", 1)[1].split("\n\n## Changed files", 1)[0].strip()
            assert staged in diffs, where
            words = text.split(HEADING, 1)[1].split("\n## ", 1)[0]
            rank = (full, staged == diffs[0], f'"{old}" → "{new}"' in words, preview in text, history["whole"] in text)
            assert text.count(HEADING) == 1 and rank[2] != ("OMISSION NOTE" in words), where
            assert rank[3] != ("excerpt omitted to fit" in text) and rank[4] != (history["short"] in text), where
            # the ladder ends on the first rendering that fits, else the -U0 one, settled by fit
            assert rank == next((got for got, tokens in renderings if tokens <= limit), renderings[-1][0]), where
            assert state["settles"][-1][0] == (limit < u0), where
            heads = re.findall(r"(?m)^## (docs/[^\n]*)$", text)
            assert len(heads) == len(set(heads)) and all(_holds(root, text, head, touched) for head in heads), where
            told = "".join(line for line in text.splitlines() if line.startswith(PACKET_LEFT_OUT))
            for row in prepared["governance_manifest"]:
                if row["disposition"] == "navigation" and ("share exhausted" in row["reason"] or "left out for fit" in
                                                             row["reason"]):  # a matched unit the packet does not inline
                    document = row["path"].split("#", 1)[0]
                    rides = full and document in touched and _whole_file_under_its_heading(text, repo, document) and (
                        repo / document).read_text(encoding="utf-8") == (root / document).read_text(encoding="utf-8")
                    assert (document == "docs/DESIGN.md" or document in heads or f"`{row['path']}`" in told
                            or rides), (where, row["path"])  # heads: each read by its text
            place = {(True, False): "named", (False, True): "inline"}.get((f"`{MODULE_SIZE}`" in told, governing in text))
            exact = limit in sizes.values()  # a rendering's own size: no room beside it, the share's decision stands
            if exact:  # every unit the share admitted, each read by its text under its own heading
                assert not share - {_unit_path(head) for head in heads}, (where, sorted(
                    share - {_unit_path(head) for head in heads}))
            if exact or limit == bare:  # at the irreducible packet every matched unit is taken out
                assert place == ("inline" if exact and chapter_inline else "named"), where
            assert place, where  # inline or named: never neither, never both
            seen.append((rank, set(heads), text))
        for (before, heads, smaller), (after, more, larger) in zip(seen, seen[1:]):
            lost = {head for head in heads if not _holds(root, larger, head, touched)}
            assert not _exchange_faults(lost, more - heads, before, after, priority), (window, before, after, lost)


def test_a_packet_sendable_with_the_resident_opening_selected_stays_sendable(monkeypatch):
    """The fit ladder's last step before refusing switches to the governance fallback (the selection that re-sends a
    resident opening, smaller where skipping it admitted larger sections); without one it refuses."""
    from ouroboros.tools import review as review_tool, review_admission

    monkeypatch.setattr(review_tool, "_quorum_input_token_limit", lambda *a, **k: 1_000)
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: 1_000_000)
    state = {"governance": "x" * 8_000}

    def assemble(files, diff):
        return state["governance"] + files + diff, 0

    def fallback():
        state["governance"] = "small"
    assemble.fallback = fallback
    prompt, _stable, error = review_admission.fit_triad_prompt(["openai/gpt-y"], assemble, "", "+one line", "a.py",
                                                               ".", compact_diff=lambda: "+one line")
    assert not error and prompt.startswith("small")
    state["governance"] = "x" * 8_000
    _prompt, _stable, error = review_admission.fit_triad_prompt(["openai/gpt-y"], assemble, "", "+one line", "a.py",
                                                                ".", compact_diff=lambda: "+one line")
    assert "REVIEW_BLOCKED" in error


def test_a_many_file_change_gets_every_full_body_at_its_measured_window(tmp_path, monkeypatch):
    """Thirteen synthetic web modules with one trailing comment each: at 264,500, the smallest 250-token step where
    this packet fits them (``MEASURED_DELIVERY``'s comment; the target before #4325 and at ca7009c149c1: 262,750),
    it sends all thirteen full bodies, each under its own heading, its changed-files list pointing at the file
    headings it already carries instead of repeating thirteen paths. Re-measured 6 Dec 2026 at 9a94dd9346: at the
    earlier step, 263,750 (08c9f3877c), the full-file rendering was 120,129 estimated tokens, the whole limit there;
    razzant/ouroboros#4941 then rewrote chapter 06-2's opening paragraph and added a first section to its map, which
    the books' navigation inlines (14 characters; #4942 added 1, and the release cut's title had given 8 back), and
    the rendering became 120,131. Re-measured 7 Dec 2026 at d62d66020: the owner-approved paragraph of row 26 of
    docs/CHECKLISTS.md (628 characters more in every body packet) moved the step from 264,000 to 264,250.
    Re-measured 9 Dec 2026 at a7eaf8d6a1: razzant/ouroboros#5160's invariant 32 moved it to 264,500 (2519f93897) and
    razzant/ouroboros#5172's archive disclosure and Closed roads line to 265,000 (b8685c4295). Re-measured 9 Dec 2026
    on the storage step 2 branch: chapter 6.6, split out of 6.1 (one more chapter in the Body Map and the navigation),
    moved it to 265,250; 265,000 omits the snapshots. Re-scanned 11 Dec 2026 with the target at a3f1f86e0f merged in:
    264,500, 264,250 omitting the snapshots, as the target's own documents give with this tree's code; the steps
    above were scanned without BIBLE.md's static-prefix tightening (``HISTORY``'s comment)."""
    from ouroboros.tools import review as review_tool
    from ouroboros.tools.review_admission import CHANGED_FILES_ARE_HEADINGS
    from ouroboros.tools.registry import ToolContext

    root = pathlib.Path(__file__).resolve().parents[1]
    paths = [f"web/modules/many_{index:02d}.js" for index in range(13)]
    _installed, subject = _installed_and_subject(tmp_path)
    for index, path in enumerate(paths):  # each file's bytes are its own: a body under another's heading is seen
        (subject / path).parent.mkdir(parents=True, exist_ok=True)
        (subject / path).write_text("".join(f"// many{index:02d} ln {k:05d}: " + "x" * 60 + "\n" for k in range(300)),
                                    encoding="utf-8", newline="\n")  # LF on every system: Windows would write CRLF
    _git(subject, "add", "-A")
    _git(subject, "commit", "-qm", "base")
    for path in paths:
        with (subject / path).open("a", encoding="utf-8", newline="\n") as stream:
            stream.write("// Review one trailing comment.\n")
    _git(subject, "add", "-A")
    ctx = ToolContext(repo_dir=subject, drive_root=tmp_path / "drive")
    ctx._review_iteration_count = 0
    frozen = freeze_subject(ctx, ReviewSubjectSpec("system_repo", str(subject), "index", surface="commit_gate",
                                                   governance_root=str(root), layer="body"))
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: 264_500)
    text = build_two_part_brief(frozen, PACKET, drive_root=tmp_path / "drive", goal="Review these edits")["system"]
    assert "Full post-change snapshots were omitted" not in text and CHANGED_FILES_ARE_HEADINGS in text
    bodies = {path: (subject / path).read_text(encoding="utf-8").rstrip("\n") for path in paths}
    assert len(set(bodies.values())) == len(paths)
    for path in paths:  # its own heading once, and under it its own whole bytes, up to the next file's heading
        assert text.count(f"\n### {path}\n") == 1, path
        under = text.split(f"\n### {path}\n", 1)[1].split("\n### ", 1)[0]
        assert bodies[path] in under, path


def test_the_fallback_step_buys_no_second_density_probe(monkeypatch):
    """The fallback still overflows with the full diff; it fits only after stripping unchanged context."""
    from ouroboros.tools import review as review_tool, review_admission

    cap = 1_000
    change = "+One new report title."
    full_diff = change + "\n" + " Unchanged context.\n" * 60
    monkeypatch.setattr(review_tool, "estimate_tokens", len)
    monkeypatch.setattr(review_tool, "calibrated_input_token_limit", lambda *a, **k: cap)
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: 1_000_000)
    probes = []
    monkeypatch.setattr(review_admission, "density_probe_before_size_refusal",
                        lambda *a, **k: probes.append(a[1]) or "no_sample")
    state = {"governance": "x" * 1_200}

    def assemble(files, diff):
        return state["governance"] + files + diff, 0

    def fallback():
        state["governance"] = "Fallback governance."
    assemble.fallback = fallback
    prompt, _stable, error = review_admission.fit_triad_prompt(["openai/gpt-y"], assemble, "", full_diff, "a.py",
                                                               ".", compact_diff=lambda: change)
    assert not error and prompt.startswith("Fallback governance.")
    assert len(prompt) <= cap < len(full_diff) and prompt.endswith(change) and "Unchanged context." not in prompt
    assert probes == ["openai/gpt-y"]


@pytest.mark.parametrize("entry", ["frozen-brief", "commit-gate"])
def test_both_packet_callers_restore_the_words_section_on_fallback(tmp_path, monkeypatch, entry):
    """The primary selection cannot fit even after dropping optional evidence; the fallback fits the full section."""
    from ouroboros.review_words import HEADING
    from ouroboros.tools import review as review_tool, review_admission
    from ouroboros.tools.governance_context import GovernanceContext
    from ouroboros.tools.registry import ToolContext
    from tests.review_pool_rosters import set_review_pool

    old, new = "The notebook is blue.", "The notebook is green."
    frozen, repo = _subject(tmp_path, before=f'def caption():\n    return "{old}"\n',
                           after=f'def caption():\n    return "{new}"\n')
    fallback = "Fixture governance for the fallback packet."
    governance = GovernanceContext(selected_inline="Selected fixture governance.\n" + "x" * 10_000,
                                   fallback=GovernanceContext(selected_inline=fallback))
    monkeypatch.setattr(review_tool, "_load_checklist_section", lambda *a, **k: "Fixture checklist.")
    monkeypatch.setattr(review_tool, "_triad_governance_context", lambda *a, **k: governance)
    monkeypatch.setattr(review_tool, "estimate_tokens", len)
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: 1_000_000)
    monkeypatch.setattr(review_tool, "calibrated_input_token_limit", lambda *a, **k: 8_000)
    monkeypatch.setattr(review_admission, "density_probe_before_size_refusal", lambda *a, **k: "no_sample")

    if entry == "frozen-brief":
        text = build_two_part_brief(frozen, PACKET, drive_root=tmp_path / "data")["system"]
    else:
        set_review_pool(monkeypatch, [PACKET["model"]])
        monkeypatch.setattr(review_tool, "_preflight_check", lambda *a: None)
        ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "data")
        prepared, early, exited = review_tool._prepare_unified_review(ctx, "Review this caption")
        assert not exited and prepared, early
        text = prepared["prompt"]

    assert fallback in text and "Selected fixture governance." not in text
    assert text.count(HEADING) == 1
    words = text.split(HEADING, 1)[1].split("\n## Staged diff", 1)[0]
    assert words.count(f'"{old}" → "{new}"') == 1
    assert "OMISSION NOTE" not in words


def test_the_brief_counts_the_tests_exhibit_before_it_omits_the_words(tmp_path, monkeypatch):
    """The pure builder takes the fit ladder's first step as the gate does: a packet over its seat's limit by the
    tests exhibit's full form alone counts the runs and keeps the words to the owner whole; where even the counted
    exhibit does not fit, the words are omitted too, the exhibit still counted (astra c5 B2)."""
    from ouroboros.preflight_receipts import execution_section
    from ouroboros.tools import review as review_tool, review_admission

    frozen, _repo = _subject(tmp_path, before='def caption():\n    return "The notebook is blue."\n',
                             after='def caption():\n    return "The notebook is green."\n')
    run = {"source": "host_test_run", "runner": "scripts/safe_test.py", "outcome": "exited", "exit": 0,
           "relation": "same_bytes", "command": "python scripts/run_tests.py", "evidence": "test-evidence/run-a"}
    exhibit = {"status": "not_run", "reason": "skipped by the author (skip_tests)", "observed": [run, {**run, "exit": 1}]}
    cap, packets, fit = [10**9], [], review_admission.fit_triad_prompt

    def fitted(*args, **kwargs):  # the ladder's own answer: the packet it settled on and any refusal
        packets.append(fit(*args, **kwargs))
        return packets[-1]
    monkeypatch.setattr(review_admission, "fit_triad_prompt", fitted)
    monkeypatch.setattr(review_tool, "_load_checklist_section", lambda *a, **k: "Fixture checklist.")
    monkeypatch.setattr(review_tool, "estimate_tokens", len)
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: 1_000_000)
    monkeypatch.setattr(review_tool, "calibrated_input_token_limit", lambda *a, **k: cap[0])
    monkeypatch.setattr(review_admission, "density_probe_before_size_refusal", lambda *a, **k: pytest.fail("no probe"))

    def packet():
        build_two_part_brief(frozen, PACKET, drive_root=tmp_path / "data", preflight_execution=exhibit)
        prompt, _stable, refusal = packets[-1]
        assert not refusal, refusal
        return prompt

    full = packet()
    whole, counted = execution_section(exhibit), execution_section(exhibit, compact=True)
    words, omitted = frozen.review_words.render(10**9), frozen.review_words.omission()
    assert whole in full and words in full
    expected = full.replace(whole, counted)  # over the limit by the exhibit's full form alone
    cap[0] = len(expected) + 1
    assert len(full) > cap[0] and packet() == expected  # the words whole, the runs counted
    expected = expected.replace(words, omitted)
    cap[0] = len(expected) + 1
    assert len(full.replace(whole, counted)) > cap[0] and packet() == expected


# razzant/ouroboros#4330: a packet reviewer's full files are the reviewed Git tree's, never a later edit of the folder.
# After ``git add`` (B) the working file may already hold another revision (C). The diff shows B, so the touched-file
# pack beside it, and each decision taken from that text, must hold B in every door that assembles a packet: the
# public builder, the gate over a frozen subject and the gate over the live staged index. A name keeps its line feed,
# an index restaged under the gate's live reads is refused rather than mixed, what Git cannot give is named as a gap,
# and the number of files never multiplies Git processes.
DOORS = ["brief", "gate_frozen", "gate_live_index"]
INSTALLED = (pathlib.Path(__file__).resolve().parents[1] / MODULE_SIZE).read_text(encoding="utf-8")
NAMES = ["mod[1].py", "mod1.py"]  # close literal names: as a pathspec the first also matches the second


def _repo(tmp_path, files: dict) -> pathlib.Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (("init", "-q"), ("config", "user.email", "t@example.com"), ("config", "user.name", "t"),
                 ("config", "core.autocrlf", "false"), ("config", "gc.auto", "0")):
        _git(repo, *args)
    _write(repo, files)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    return repo


def _write(repo, files: dict) -> None:
    for name, text in files.items():
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_bytes(text.encode("utf-8"))


def _stage(repo, files: dict) -> None:
    """Declare ``files`` (bytes names to bytes) in the index without the folder: a name the OS cannot create still
    reaches Git, which applies its own path rules (it ignores a refused path)."""
    def blob(data: bytes) -> bytes:
        return subprocess.run(["git", "-C", str(repo), "hash-object", "-w", "--stdin"], input=data,
                              capture_output=True, check=True).stdout.strip()
    subprocess.run(["git", "-C", str(repo), "update-index", "-z", "--add", "--index-info"], check=True,
                   input=b"".join(b"100644 %s 0\t%s\0" % (blob(data), name) for name, data in files.items()))


def _staged_names(repo) -> set:
    listed = subprocess.run(["git", "-C", str(repo), "ls-files", "-z"], capture_output=True, check=True).stdout
    return set(listed.split(b"\0")) - {b""}


def _entry(name: str, text: str) -> str:
    return f"### {name}\n{format_prompt_code_block(text, pathlib.PurePosixPath(name).suffix.lstrip('.'))}\n"


def _files_section(packet: str) -> str:
    return packet.split("## Current touched files", 1)[1].split("## Staged diff", 1)[0]


def _door(door: str, repo, drive, monkeypatch, *, limit: int = 10**9, renders=None):
    """``door``'s answer through its real assembler and fit ladder: the packet seat's text, or the gate's
    ``(prepared, early, exited)`` with the context whose warnings it wrote. ``renders`` receives the diff of every
    rendering the ladder assembles."""
    from ouroboros.tools import review as review_tool
    from ouroboros.tools import review_admission
    from tests.review_pool_rosters import set_review_pool

    ctx, frozen = _frozen_index(repo, drive)
    _ladder(monkeypatch).update(window=10**7, limit=limit, staged=frozen.diff_text)
    if renders is not None:
        def recorded(assemble=review_admission.assemble_packet_prompt, **parts):
            renders.append(parts["diff_text"])
            return assemble(**parts)
        monkeypatch.setattr(review_admission, "assemble_packet_prompt", recorded)
    if door == "brief":
        return build_two_part_brief(frozen, PACKET, drive_root=drive, goal="Review")["system"]
    monkeypatch.setattr(review_tool, "_preflight_check", lambda *a: None)
    set_review_pool(monkeypatch, [PACKET["model"]])
    return ctx, review_tool._prepare_unified_review(ctx, "Review", subject=frozen if door == "gate_frozen" else None)


def _packet(door: str, repo, drive, monkeypatch) -> str:
    """What the packet seat is sent through ``door``."""
    answer = _door(door, repo, drive, monkeypatch)
    if door == "brief":
        return answer
    _ctx, (prepared, early, exited) = answer
    assert prepared and not exited, early
    return prepared["prompt"]


@pytest.mark.parametrize("door", DOORS)
def test_every_packet_door_sends_the_reviewed_files_whole(tmp_path, monkeypatch, door):
    """Staged B beside a different C on disk: two close names, a whole handbook chapter, a file staged and then lost
    from the folder, and one the change deletes while the folder still has it."""
    names = [*NAMES, MODULE_SIZE, "lost.py"]
    reviewed = {name: "".join(f"{name} reviewed {i}\n" for i in range(60)) for name in names}
    reviewed[MODULE_SIZE] = INSTALLED + "A closing line only the reviewed chapter holds.\n"
    repo = _repo(tmp_path, {**{name: text.replace(" 30\n", " thirty\n") for name, text in reviewed.items()},
                            MODULE_SIZE: INSTALLED, "gone.py": "GONE_BASE = 1\n"})
    _write(repo, reviewed)
    _git(repo, "rm", "-q", "--cached", "gone.py")
    _git(repo, "--literal-pathspecs", "add", "--", *names)
    _write(repo, {**{name: f"UNSTAGED_C of {name}\n" for name in names}, "gone.py": "UNSTAGED_C of gone.py\n"})
    (repo / "lost.py").unlink()

    packet = _packet(door, repo, tmp_path / "drive", monkeypatch)
    section = _files_section(packet)

    assert "UNSTAGED_C" not in packet
    for name, text in reviewed.items():
        assert section.count(_entry(name, text)) == 1, name
    assert "### gone.py\n\n*(no file of this name after the change)*\n" in section
    assert "OMISSION NOTE" not in section and "-GONE_BASE = 1" in packet


@pytest.mark.parametrize("door", DOORS)
def test_a_line_feed_in_a_name_never_brings_in_the_neighbour_its_tail_names(tmp_path, monkeypatch, door):
    """``lf\\nmod1.py`` is staged new beside an untouched ``mod1.py``. Split at its line feed, the name would send the
    neighbour's text as part of the change and call the staged file absent; it stays one name with its own text.

    The name is declared in the index, which every door reads, not created in the folder: Windows cannot create such
    a file. Git for Windows also refuses the name in its index (``core.protectNTFS``); there the change holds only
    ``catalog/mod1.py``, staged beside it with the same tail, and the absent name is never read as the neighbour."""
    repo = _repo(tmp_path, {"mod1.py": "NEIGHBOUR_TEXT = 1\n"})
    _write(repo, {"catalog/mod1.py": "CATALOG_STAGED = 3\n"})
    _git(repo, "add", "-A")
    _stage(repo, {b"lf\nmod1.py": b"LF_STAGED = 2\n"})
    section = _files_section(_packet(door, repo, tmp_path / "drive", monkeypatch))
    assert "NEIGHBOUR_TEXT" not in section and "### lf\n\n" not in section
    assert section.count(_entry("catalog/mod1.py", "CATALOG_STAGED = 3\n")) == 1
    if b"lf\nmod1.py" in _staged_names(repo):
        assert section.count(_entry("lf\nmod1.py", "LF_STAGED = 2\n")) == 1
    else:
        assert "### lf\nmod1.py" not in section and "LF_STAGED" not in section


@pytest.mark.parametrize("door", ["gate_frozen", "gate_live_index"])
def test_an_index_restaged_under_the_gates_reads_is_refused_never_mixed(tmp_path, monkeypatch, door):
    """B is frozen; C is staged before the gate's own reads (the frozen door: ``review_change``'s synchronous gate
    subject) or between its diff and its file list (the live door: the commit gate of a synchronous author). One
    candidate's diff beside another's files is never assembled: the wave stops and names both trees."""
    from ouroboros.tools import review as review_tool

    repo = _repo(tmp_path, {"a.py": "BASE = 0\n"})
    _write(repo, {"a.py": "STAGED_B = 1\n"})
    _git(repo, "add", "-A")
    reviewed = _git(repo, "write-tree").stdout.strip()

    def restage(*_a):
        _write(repo, {"a.py": "RESTAGED_C = 2\n"})
        _git(repo, "add", "-A")
    if door == "gate_frozen":
        monkeypatch.setattr(review_tool, "_capture_triad_staged_diff", lambda *a, _capture=review_tool.
                            _capture_triad_staged_diff, **k: (restage(), _capture(*a, **k))[1])
    else:
        monkeypatch.setattr(review_tool, "_subject_changed_paths", lambda *a, _paths=review_tool.
                            _subject_changed_paths: (restage(), _paths(*a))[1])
    ctx, (prepared, early, exited) = _door(door, repo, tmp_path / "drive", monkeypatch)
    mixed = prepared and ("RESTAGED_C" in prepared["prompt"], "STAGED_B" in prepared["prompt"])
    assert (prepared, early, exited) == (None, None, True), f"assembled (C in packet, B in packet) = {mixed}"
    now = _git(repo, "write-tree").stdout.strip()
    [told] = [line for line in ctx._review_advisory if "staged index changed" in str(line)]
    assert reviewed in told and now in told and ctx._last_review_block_reason == "infra_failure"


@pytest.mark.parametrize("drift", ["none", "restaged", "HEAD-moved"])
@pytest.mark.parametrize("door", DOORS)
def test_the_zero_context_rung_of_a_staged_index_is_the_reviewed_trees(tmp_path, monkeypatch, door, drift):
    """After the full packet is read, restage C or move HEAD without changing the index. Both pinned doors keep B's
    compact diff. A live read must not substitute C or, after HEAD moves, show a new delta in place of B's."""
    from ouroboros.tools import review as review_tool

    lines = [f"LINE_{i} = {i}\n" for i in range(1, 6)]
    repo = _repo(tmp_path, {"a.py": "".join(lines)})
    _write(repo, {"a.py": "".join([*lines[:2], "STAGED_B = 3\n", *lines[3:]])})
    _git(repo, "add", "-A")
    diffs, governance = [], review_tool._triad_governance_context

    def restage_then_select(*a, **k):
        if drift == "restaged":
            _write(repo, {"a.py": "".join([*lines[:2], "RESTAGED_C = 3\n", *lines[3:]])})
            _git(repo, "add", "-A")
        elif drift == "HEAD-moved":
            _git(repo, "commit", "-qm", "index unchanged, but HEAD now holds B")
        return governance(*a, **k)
    monkeypatch.setattr(review_tool, "_triad_governance_context", restage_then_select)
    try:  # nothing fits a limit of one token: every rung is tried, then the packet is refused
        _door(door, repo, tmp_path / "drive", monkeypatch, limit=1, renders=diffs)
    except ValueError:
        pass
    zero = [diff for diff in diffs if "@@ -3 +3 @@" in diff]
    assert diffs and not any("RESTAGED_C" in diff for diff in diffs)
    assert bool(zero) == (door != "gate_live_index" or drift == "none")
    assert all("+STAGED_B = 3" in diff for diff in zero)


def test_a_frozen_packet_keeps_its_changed_names_when_live_head_advances(tmp_path, monkeypatch):
    from ouroboros.tools import review as review_tool, review_admission

    repo = _repo(tmp_path, {"a.py": "BASE = 1\n"})
    _write(repo, {"a.py": "PINNED = 2\n"})
    _git(repo, "add", "-A")
    capture, assemble = review_tool._capture_triad_staged_diff, review_admission.assemble_packet_prompt
    assembled_names = []

    def after_freeze(*args, **kwargs):
        _git(repo, "commit", "-qm", "HEAD advances, index stays at the reviewed tree")
        return capture(*args, **kwargs)

    def observe_names(**parts):
        assembled_names.append(parts["changed_files"].splitlines())
        return assemble(**parts)

    monkeypatch.setattr(review_tool, "_capture_triad_staged_diff", after_freeze)
    monkeypatch.setattr(review_admission, "assemble_packet_prompt", observe_names)
    packet = _packet("gate_frozen", repo, tmp_path / "drive", monkeypatch)
    assert assembled_names and all(names == ["a.py"] for names in assembled_names)
    assert _files_section(packet).count(_entry("a.py", "PINNED = 2\n")) == 1
    assert "## Changed files\n\nEvery touched path is a `###` heading under \"Current touched files\" above.\n" in packet
    assert "-BASE = 1\n+PINNED = 2\n" in packet


def test_a_live_gate_rechecks_the_index_after_assembling_retrieving_seats(tmp_path, monkeypatch):
    from dataclasses import replace

    from ouroboros.tools import review as review_tool, review_admission
    from ouroboros.tools.git_review_cycle import _fingerprint_staged_diff
    from ouroboros.tools.review_subject import StagedReviewBindingMismatch
    from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool

    repo = _repo(tmp_path, {"a.py": "BASE = 1\n"})
    _write(repo, {"a.py": "PINNED = 2\n"})
    _git(repo, "add", "-A")
    ctx, frozen = _frozen_index(repo, tmp_path / "drive")
    bound = freeze_subject(ctx, replace(frozen.spec, base=""), staged_binding=_fingerprint_staged_diff(repo)["binding"])
    assert not bound.checkout, "a synchronous reader will use this live folder"
    set_review_pool(monkeypatch, pool_roster(pool_seat("native", "test/m1", delivery="native")))
    monkeypatch.setattr(review_tool, "_preflight_check", lambda *a: None)
    real = review_admission.prepare_retrieving_seats
    def interleave(*args, **kwargs):
        _write(repo, {"extra.py": "OTHER = 3\n"})
        _git(repo, "add", "-A")
        plan, manifests, briefs, error = real(*args, **kwargs)
        assert error is None and briefs
        assert all("- extra.py (added," not in text for text in briefs.values())
        return plan, manifests, briefs, error
    monkeypatch.setattr(review_admission, "prepare_retrieving_seats", interleave)
    with pytest.raises(StagedReviewBindingMismatch, match="staged index changed"):
        review_tool._prepare_unified_review(ctx, "Review", subject=bound)


@pytest.mark.parametrize("door", DOORS)
def test_a_chapter_is_called_a_duplicate_of_the_rule_by_its_reviewed_text(tmp_path, monkeypatch, door):
    """The folder holds the installed chapter word for word while the reviewed one was cut short: the reviewer gets
    the cut chapter, not a note that its text equals the installed rule."""
    cut = INSTALLED[:INSTALLED.index("### Pragmatic SOLID")]
    repo = _repo(tmp_path, {MODULE_SIZE: INSTALLED})
    _write(repo, {MODULE_SIZE: cut})
    _git(repo, "add", "-A")
    _write(repo, {MODULE_SIZE: INSTALLED})
    section = _files_section(_packet(door, repo, tmp_path / "drive", monkeypatch))
    assert _entry(MODULE_SIZE, cut) in section and "PACK EXCLUSION NOTE" not in section


def test_the_duplicate_rule_reads_the_files_the_pack_reads(tmp_path):
    repo = _repo(tmp_path, {MODULE_SIZE: "base\n"})
    _write(repo, {MODULE_SIZE: "staged\n"})
    _git(repo, "add", "-A")
    _write(repo, {MODULE_SIZE: "folder\n"})
    files = file_pack.read_reviewed_files(repo, "", [MODULE_SIZE])
    assert file_pack.triad_pack_exclusions(
        repo, [MODULE_SIZE], prefix_texts={MODULE_SIZE: "folder\n"}, files=files) == (set(), "")
    excluded, note = file_pack.triad_pack_exclusions(
        repo, [MODULE_SIZE], prefix_texts={MODULE_SIZE: "staged\n"}, files=files)
    assert excluded == {MODULE_SIZE} and "whose reviewed text is byte-identical" in note


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_an_unavailable_object_is_a_named_gap_and_its_neighbours_stay_whole(tmp_path, monkeypatch, damage):
    """The object of the middle file is gone or damaged after the subject froze: its place says so, the folder's text
    never fills it, and the files before and after it keep their reviewed bodies."""
    names = ["a.py", "b.py", "c.py"]
    repo = _repo(tmp_path, {name: "base\n" for name in names})
    _write(repo, {name: f"reviewed {name}\n" * 200 for name in names})
    _git(repo, "add", "-A")
    _ctx, frozen = _frozen_index(repo, tmp_path / "drive")
    oid = _git(repo, "rev-parse", ":b.py").stdout.strip()
    stored = repo / ".git" / "objects" / oid[:2] / oid[2:]
    stored.chmod(0o644)
    if damage == "missing":
        stored.unlink()
    else:
        raw = stored.read_bytes()
        stored.write_bytes(raw[:-8] + bytes(8))
    _write(repo, {name: "UNSTAGED_C\n" for name in names})
    _ladder(monkeypatch).update(window=10**7, limit=10**9, staged=frozen.diff_text)
    section = _files_section(build_two_part_brief(frozen, PACKET, drive_root=tmp_path / "drive", goal="Review")["system"])
    assert "### b.py\n\n*(omitted — its reviewed Git object is missing or damaged)*\n" in section
    assert "OMISSION NOTE: 1 file(s) omitted from direct context: b.py" in section and "UNSTAGED_C" not in section
    assert all(_entry(name, f"reviewed {name}\n" * 200) in section for name in ("a.py", "c.py"))


def test_an_unreadable_tree_is_a_gap_for_every_file(tmp_path):
    repo = _repo(tmp_path, {"a.py": "base\n"})
    files = file_pack.read_reviewed_files(repo, "0" * 40, ["a.py", "new.py"])
    pack, omitted = file_pack.build_touched_file_pack(repo, ["a.py", "new.py"], files=files)
    assert omitted == ["a.py", "new.py"] and "base" not in pack
    assert pack.count("*(omitted — the reviewed Git tree could not be read (CalledProcessError))*") == 2


def test_names_and_kinds_the_tree_holds_keep_their_own_answer(tmp_path):
    """Binary, oversized, credential-shaped, empty, linked, unmerged and alike-decoding entries, set straight into the
    index: a name is compared as the diff's own listing decodes it."""
    repo = _repo(tmp_path, {"base.txt": "base\n"})

    def blob(data: bytes) -> str:
        return subprocess.run(["git", "-C", str(repo), "hash-object", "-w", "--stdin"], input=data,
                              capture_output=True, check=True).stdout.decode().strip()

    rows = [(b"100644", b"hi\r\nyou\r\n", 0, b"crlf.txt"), (b"100755", b"", 0, b"empty.sh"), (b"100644", b"\0\1", 0, b"raw"),
            (b"100644", b"x" * (file_pack._FILE_SIZE_LIMIT + 1), 0, b"big.txt"), (b"100644", b"SECRET", 0, b".env"),
            (b"120000", b"base.txt", 0, b"link"), (b"100644", b"ours", 2, b"unmerged"), (b"100644", b"theirs", 3, b"unmerged"),
            (b"100644", b"one", 0, b"\xff.txt"), (b"100644", b"two", 0, b"\xfe.txt"), (b"100644", b"spaced", 0, b"base.txt ")]
    subprocess.run(["git", "-C", str(repo), "update-index", "-z", "--index-info"], check=True, input=b"".join(
        b"%s %s %d\t%s\0" % (mode, blob(data).encode(), stage, name) for mode, data, stage, name in rows))
    paths = ["crlf.txt", "empty.sh", "raw", "big.txt", ".env", "link", "unmerged", "�.txt", "base.txt ", "base.txt"]
    pack, omitted = file_pack.build_touched_file_pack(repo, paths, files=file_pack.read_reviewed_files(repo, "", paths))
    assert omitted == ["raw", "big.txt", ".env", "link", "unmerged", "�.txt"]
    for name, text in (("crlf.txt", "hi\nyou\n"), ("empty.sh", ""), ("base.txt", "base\n")):
        assert _entry(name, text) in pack, name
    if b"base.txt " in _staged_names(repo):
        assert _entry("base.txt ", "spaced") in pack
    else:  # Git for Windows refuses a trailing space (``core.protectNTFS``): the name is absent, never its neighbour
        assert "### base.txt \n\n*(no file of this name after the change)*\n" in pack
    pack.encode("utf-8")  # what a seat is sent and the record stores: no surrogate from an undecodable name
    assert "SECRET" not in pack and "byte limit" in pack and pack.count("no single version under this name") == 1
    assert pack.count(file_pack.UNADDRESSABLE_NAME) == 1


@pytest.mark.parametrize("door", DOORS)
def test_an_assignment_with_undecodable_names_stays_serializable(tmp_path, monkeypatch, door):
    """Two names that decode alike, set straight into the index: the whole assignment is plain UTF-8 and JSON, their
    shared name is one gap for both, and the neighbour keeps its text."""
    repo = _repo(tmp_path, {"a.py": "base\n"})
    _write(repo, {"a.py": "reviewed\n"})
    _git(repo, "add", "-A")
    oid = _git(repo, "rev-parse", ":a.py").stdout.strip().encode()
    subprocess.run(["git", "-C", str(repo), "update-index", "-z", "--index-info"], check=True, input=b"".join(
        b"100644 %s 0\t%s\0" % (oid, name) for name in (b"\xff.txt", b"\xfe.txt")))
    packet = _packet(door, repo, tmp_path / "drive", monkeypatch)
    assert json.loads(json.dumps({"system": packet}, ensure_ascii=False).encode("utf-8"))["system"] == packet
    section = _files_section(packet)
    assert _entry("a.py", "reviewed\n") in section and f"### �.txt\n\n*(omitted — {file_pack.UNADDRESSABLE_NAME})*" in section


def test_an_oversized_binary_without_an_extension_keeps_its_metadata_in_a_managed_packet(tmp_path):
    repo = _repo(tmp_path, {"base.txt": "base\n"})
    (repo / "image").write_bytes(b"\0" * (file_pack._FILE_SIZE_LIMIT + 1))
    _git(repo, "add", "-A")
    (repo / "image").write_text("UNSTAGED_C\n", encoding="utf-8")
    pack, omitted = file_pack.build_touched_file_pack(
        repo, ["image"], represent_binary=True, files=file_pack.read_reviewed_files(repo, "", ["image"]))
    assert omitted == [] and f"staged object size: `{file_pack._FILE_SIZE_LIMIT + 1}` bytes" in pack


def test_release_carriers_are_cut_by_the_reviewed_files(tmp_path):
    carrier = '[project]\nname = "ouroboros"\nversion = "%s"\n'
    repo = _repo(tmp_path, {"VERSION": "1.0.0\n", "pyproject.toml": carrier % "1.0.0"})
    _write(repo, {"VERSION": "1.0.1\n", "pyproject.toml": carrier % "1.0.1"})
    _git(repo, "add", "-A")
    _write(repo, {"pyproject.toml": carrier % "1.0.1" + 'dependencies = ["later"]\n'})
    paths = ["VERSION", "pyproject.toml"]
    files = file_pack.read_reviewed_files(repo, "", paths)
    assert file_pack.triad_pack_exclusions(repo, paths, prefix_texts={}, files=files)[0] == set(paths)
    assert file_pack.triad_pack_exclusions(repo, paths, prefix_texts={}, files={})[0] == set()  # nothing read, nothing cut


def test_eighty_five_files_cost_the_git_processes_of_two(tmp_path, monkeypatch):
    """Counted at the process boundary while the real assembler builds the whole packet."""
    counts, popen = {}, subprocess.Popen

    class Counted(popen):
        def __init__(self, args, *rest, **kw):
            commands.append([str(part) for part in args] if isinstance(args, (list, tuple)) else [str(args)])
            super().__init__(args, *rest, **kw)

    for number in (2, 85):
        (tmp_path / str(number)).mkdir()
        names = [f"pkg/m{i}.py" for i in range(number)]
        repo = _repo(tmp_path / str(number), {name: "X = 1\n" for name in names})
        _write(repo, {name: f"X = 2  # {name}\n" for name in names})
        _git(repo, "add", "-A")
        _write(repo, {name: "UNSTAGED_C\n" for name in names})
        _ctx, frozen = _frozen_index(repo, tmp_path / "drive")
        _ladder(monkeypatch).update(window=10**7, limit=10**9, staged=frozen.diff_text)
        commands = []
        with monkeypatch.context() as patch:
            patch.setattr(subprocess, "Popen", Counted)
            packet = build_two_part_brief(frozen, PACKET, drive_root=tmp_path / "drive", goal="Review")["system"]
        assert all(_entry(name, f"X = 2  # {name}\n") in packet for name in names)
        # ``review_words`` reads each preimage the diff names for its own section; everything else is counted.
        counts[number] = [args[:3] for args in commands if args[:3] != ["git", "cat-file", "blob"]]
    assert counts[2] == counts[85]
    assert [row for row in counts[85] if row[1] in ("ls-tree", "ls-files", "cat-file")] == [
        ["git", "ls-tree", "-r"], ["git", "cat-file", "--batch-check"], ["git", "cat-file", "--batch"]]


def test_the_reader_uses_the_folders_own_git_domain(tmp_path, monkeypatch):
    """A refusal of the work domain is a gap; nothing falls back to Git of the service or to the folder."""
    repo = _repo(tmp_path, {"a.py": "base\n"})

    def refuse(*_a, **_k):
        raise ValueError("the work domain refused")
    monkeypatch.setattr(work_domain, "run", refuse)
    assert {f.gap for f in file_pack.read_reviewed_files(repo, "", ["a.py"]).values()} == {
        "the reviewed Git tree could not be read (ValueError)"}


# Beside the pack, a retrieving seat is owed whole sources (``scope_required_sources``): a row names the reviewed tree's
# text only while the folder the seat opens gives that text, so a later revision is neither folded nor credited inline.
BIBLE_B = "# Bible\n\nSTAGED_B principle.\n"
BIBLE_C = "# Bible\n\nUNSTAGED_C principle, written after git add.\n"


def _required(door: str, repo, drive, monkeypatch) -> tuple:
    """The retrieving seat's required-source rows as its policy is handed them, and the brief text listing them (the
    complete brief the seat is pointed to where its landing pages it)."""
    from ouroboros.tools import review_brief_coupling as coupling

    briefs: dict = {}
    store = coupling._store_review_source
    monkeypatch.setattr(coupling, "_store_review_source", lambda repo_dir, brief, raw, source_id, **k: (
        briefs.__setitem__(source_id, raw.decode("utf-8")), store(repo_dir, brief, raw, source_id, **k))[1])
    if door == "brief":
        _ctx, frozen = _frozen_index(repo, drive)
        brief = build_two_part_brief(frozen, RETRIEVING, drive_root=drive, task_id="t-4330", goal="Review")
        rows, text = brief["manifest"]["native_required_sources"], brief["system"]
    else:
        import ouroboros.reviewer_slot_config as slot_cfg
        from ouroboros.review_execution import ReviewRouteKind
        from ouroboros.tools import review as review_tool
        from ouroboros.tools.registry import ToolContext

        monkeypatch.setattr(slot_cfg, "commit_triad_delivery", lambda: {
            "models": [RETRIEVING["model"]], "routes": [ReviewRouteKind.API_CHAT], "efforts": [""],
            "session_targets": [RETRIEVING["model"]], "session_profiles": [""], "subagent_ids": [""],
            "use_local": [None], "slot_ids": [RETRIEVING["slot_id"]], "retrieves": [True],
            "parts": [(PART_CHANGE, PART_COUPLING)]})
        monkeypatch.setattr(review_tool, "_preflight_check", lambda *a: None)
        drive.mkdir(exist_ok=True)
        ctx = ToolContext(repo_dir=repo, drive_root=drive)  # governs itself: the BIBLE it inlines is the folder's C
        ctx.task_id, ctx._review_iteration_count = "t-4330", 0
        ctx._review_history, ctx._review_advisory, ctx._coupling_review_history = [], [], {}
        prepared, early, exited = review_tool._prepare_unified_review(ctx, "Review")
        assert prepared and not exited, early
        plan = prepared["row_plan"]
        rows, text = plan["session_policies"][0]["native_required_sources"], plan["session_tasks"][0]
    return rows, briefs.get(coupling.COMPLETE_BRIEF_SOURCE, text)


@pytest.mark.parametrize("paged", [False, True], ids=["inline", "paged"])
@pytest.mark.parametrize("door", ["brief", "gate_live_index"])
def test_a_retrieving_seat_is_owed_the_reviewed_text_of_a_required_source(tmp_path, monkeypatch, door, paged):
    """BIBLE.md is staged as B and rewritten in the folder as C before the wave. The path the seat would open gives C,
    so its row names B's tree and says the source is unavailable, with no identity a read of C or the BIBLE the live
    gate inlines could be credited to. Paged, the ladder moves the diff and then the whole brief to stored sources, and
    the row stays so; no copy of B is stored for it. The same call with the folder back at B names B again."""
    repo = _repo(tmp_path, {"BIBLE.md": "# Bible\n\nBASE principle.\n"})
    _write(repo, {"BIBLE.md": BIBLE_B})
    _git(repo, "add", "-A")
    tree = _git(repo, "write-tree").stdout.strip()
    _write(repo, {"BIBLE.md": BIBLE_C})
    if paged:
        from ouroboros import review_native_episode

        monkeypatch.setattr(review_native_episode, "native_landing_at", lambda bound: 1)
    rows, text = _required(door, repo, tmp_path / "drive", monkeypatch)

    [bible] = [row for row in rows if row["path"] == "BIBLE.md"]
    assert (bible["candidate_tree"], bible["coverage_basis"]) == (tree, "source_unavailable")
    assert "holds other bytes at this path" in bible["reason"]
    assert not {"source_revision", "complete_sha256", "complete_chars"} & set(bible)
    assert [row["disposition"] for row in rows if row is not bible] == ["review_subject"] * (2 if paged else 0)
    assert f"- BIBLE.md (modified, source_unavailable); {bible['reason']}\n" in f"{text}\n"

    _write(repo, {"BIBLE.md": BIBLE_B})
    rows, text = _required(door, repo, tmp_path / "drive", monkeypatch)
    [bible] = [row for row in rows if row["path"] == "BIBLE.md"]
    digest = hashlib.sha256(BIBLE_B.encode("utf-8")).hexdigest()
    assert (bible["candidate_tree"], bible["source_revision"], bible["complete_sha256"], bible["complete_chars"]) == (
        tree, digest, digest, len(BIBLE_B)) and "reason" not in bible
    # Only the live gate inlines this repository's own BIBLE: now it is B, so B was delivered (a paged brief moves it out).
    inlined = door == "gate_live_index" and not paged
    assert bible["coverage_basis"] == ("delivered_inline" if inlined else "candidate_blob")


@pytest.mark.parametrize("folder", ["absent", "directory", "outside_link", "link_loop", "not_utf8", "unreadable",
                                    "crlf"])
def test_a_required_source_is_available_only_while_its_folder_gives_the_reviewed_text(tmp_path, folder):
    """What a reviewer opening the path would get is measured like its reader: confined to the root, a regular file,
    text. Anything else than B's bytes is named and carries no identity, a link loop included. CRLF where Git holds LF
    is other bytes, so another source for a read receipt, even though its universal-newline text is B's."""
    import os

    from ouroboros.tools.scope_required_sources import scope_required_sources

    repo = _repo(tmp_path, {"prompts/SYSTEM.md": "BASE\n", "prompts/OTHER.md": "BASE\n"})
    _write(repo, {"prompts/SYSTEM.md": "STAGED_B\n", "prompts/OTHER.md": "OTHER_B\n"})
    _git(repo, "add", "-A")
    tree, path = _git(repo, "write-tree").stdout.strip(), repo / "prompts" / "SYSTEM.md"
    path.unlink()
    if folder == "directory":
        path.mkdir()
    elif folder in ("outside_link", "link_loop"):
        (tmp_path / "outside.md").write_bytes(b"STAGED_B\n")  # the same text, but not this repository's file
        try:
            path.symlink_to(tmp_path / "outside.md" if folder == "outside_link" else path)
        except OSError:
            pytest.skip("this host makes no symbolic link")
    elif folder != "absent":
        path.write_bytes({"not_utf8": b"STAGED_B \xff\n", "unreadable": b"STAGED_B\n", "crlf": b"STAGED_B\r\n"}[folder])
        if folder == "unreadable":
            path.chmod(0)
            if os.access(path, os.R_OK):
                pytest.skip("this host reads a file without read permission")
    other, system = scope_required_sources(repo, [("M", "prompts/SYSTEM.md"), ("M", "prompts/OTHER.md")],
                                           staged_tree_sha=tree)
    assert other["coverage_basis"] == "candidate_blob" and other["candidate_tree"] == system["candidate_tree"] == tree
    assert other["source_revision"] == hashlib.sha256(b"OTHER_B\n").hexdigest()  # equal bytes: the file's own revision
    assert system["coverage_basis"] == "source_unavailable" and "complete_sha256" not in system
    assert "source_revision" not in system
    assert {"absent": "holds no file", "directory": "holds no file", "outside_link": "path escapes repository root",
            "link_loop": "path resolution error", "not_utf8": "gives no readable text",
            "unreadable": "unreadable file", "crlf": "holds other bytes"}[folder] in system["reason"]


def test_a_required_name_with_a_trailing_space_is_owed_as_git_names_it_never_as_its_neighbour(tmp_path, monkeypatch):
    """Git's ``prompts/answer.md `` is another file than the live ``prompts/answer.md`` beside it, but a reviewer's
    ``read_file`` of that name opens the neighbour: dispatch trims the argument. The row keeps the literal name and says
    its text is not delivered; neither file's identity stands for it, and the plain neighbour stays readable."""
    from ouroboros.review_native_episode import inspection_registry

    repo, drive = _repo(tmp_path, {"prompts/answer.md": "NEIGHBOUR text\n"}), tmp_path / "drive"
    spaced = b"SPACED file, its own text\n"
    (repo / "prompts" / "answer.md ").write_bytes(spaced)
    if (repo / "prompts" / "answer.md").read_bytes() != b"NEIGHBOUR text\n":
        pytest.skip("this filesystem keeps no name with a trailing space apart from its neighbour")
    _git(repo, "add", "-A")
    rows, _text = _required("brief", repo, drive, monkeypatch)
    assert "prompts/answer.md" not in {row["path"] for row in rows}
    [row] = [row for row in rows if row["path"] == "prompts/answer.md "]
    assert row["coverage_basis"] == "source_unavailable" and "'prompts/answer.md'" in row["reason"]
    assert not {"source_revision", "complete_sha256", "complete_chars"} & set(row)
    registry, _ctx, _schemas = inspection_registry(str(repo), drive)  # the native seat's own door, dispatch included
    opened = registry.execute("read_file", {"path": row["path"], "root": row["root"]})
    assert "NEIGHBOUR text" in opened and "SPACED" not in opened
    _write(repo, {"prompts/answer.md": "NEIGHBOUR edited\n"})
    _git(repo, "add", "-A")
    rows, _text = _required("brief", repo, drive, monkeypatch)
    plain = {row["path"]: row for row in rows}["prompts/answer.md"]
    assert (plain["coverage_basis"], plain["source_revision"]) == (
        "candidate_blob", hashlib.sha256(b"NEIGHBOUR edited\n").hexdigest())


def test_a_seat_in_the_isolated_checkout_reads_the_reviewed_text_its_row_names(tmp_path, monkeypatch):
    """The folder holds C; the wave's isolated checkout holds B. The row of the seat reading there names B, the real
    ``read_file`` of that path gives B's bytes, and the host folds that read as complete coverage of the row."""
    from ouroboros.review_native_episode import NativeToolRoundReviewExecutor
    from ouroboros.tools.core_file_tools import _read_file
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_subject import isolated_checkout

    repo, drive = _repo(tmp_path, {"prompts/SYSTEM.md": "BASE prompt\n"}), tmp_path / "drive"
    _write(repo, {"prompts/SYSTEM.md": "STAGED_B prompt\n"})
    _git(repo, "add", "-A")
    _write(repo, {"prompts/SYSTEM.md": "UNSTAGED_C prompt\n"})
    ctx, frozen = _frozen_index(repo, drive)
    with isolated_checkout(ctx, frozen.spec) as isolated:
        brief = build_two_part_brief(isolated, RETRIEVING, drive_root=drive, task_id="t-4330", goal="Review")
        [row] = [row for row in brief["manifest"]["native_required_sources"] if row["path"] == "prompts/SYSTEM.md"]
        opened = (pathlib.Path(isolated.checkout) / "prompts" / "SYSTEM.md").read_bytes()
        assert opened == b"STAGED_B prompt\n"
        assert (row["candidate_tree"], row["source_revision"], row["coverage_basis"]) == (
            frozen.tree_sha, hashlib.sha256(opened).hexdigest(), "candidate_blob")
        executor = object.__new__(NativeToolRoundReviewExecutor)
        executor.assignment = SimpleNamespace(request=SimpleNamespace(policy={"native_required_sources": [row]}))
        executor._inspection_ctx = ToolContext(repo_dir=pathlib.Path(isolated.checkout), drive_root=drive)
        body = _read_file(executor._inspection_ctx, row["path"], root=row["root"])
        receipt = executor._read_extent(body, len(body))
        executor._tool_receipts = [{"tool": "read_file", "outcome": "executed", "delivered": True,
                                    "opened_root": row["root"], "opened_path": row["path"], **receipt}]
        assert "STAGED_B prompt" in body and receipt["source_revision"] == row["source_revision"]
        assert executor._read_coverage()["status"] == "complete"


def _deleted_beside_its_lookalike(tmp_path) -> pathlib.Path:
    """The change deletes a prompt named with raw 0xff while another file, literally named U+FFFD, stays; a Cyrillic
    name with spaces changes beside them. The raw name lives in Git alone: not every file system can hold it."""
    repo = _repo(tmp_path, {"prompts/�.md": "SURVIVING_NEIGHBOUR\n", "prompts/Имя с пробелом.md": "BASE\n"})
    oid = subprocess.run(["git", "-C", str(repo), "hash-object", "-w", "--stdin"], input=b"DELETED_TEXT\n",
                         capture_output=True, check=True).stdout.strip()
    subprocess.run(["git", "-C", str(repo), "update-index", "-z", "--index-info"], check=True,
                   input=b"100644 %s 0\tprompts/\xff.md\0" % oid)
    _git(repo, "commit", "-qm", "both names")
    subprocess.run(["git", "-C", str(repo), "update-index", "-z", "--index-info"], check=True,
                   input=b"0 " + b"0" * 40 + b"\tprompts/\xff.md\0")
    _write(repo, {"prompts/Имя с пробелом.md": "ПРАВКА\n"})
    _git(repo, "add", "--", "prompts/Имя с пробелом.md")
    return repo


@pytest.mark.parametrize("door", DOORS)
def test_a_deleted_name_never_brings_its_surviving_lookalike_into_a_packet(tmp_path, monkeypatch, door):
    repo = _deleted_beside_its_lookalike(tmp_path)
    packet = _packet(door, repo, tmp_path / "drive", monkeypatch)
    section = _files_section(packet)
    assert "SURVIVING_NEIGHBOUR" not in packet and "-DELETED_TEXT" in packet
    assert f"### prompts/�.md\n\n*(omitted — {file_pack.UNADDRESSABLE_NAME})*\n" in section
    assert "OMISSION NOTE: 1 file(s) omitted from direct context: prompts/�.md" in section
    assert _entry("prompts/Имя с пробелом.md", "ПРАВКА\n") in section


@pytest.mark.parametrize("door", ["brief", "gate_live_index"])
def test_a_deleted_name_never_brings_its_surviving_lookalike_as_a_preimage(tmp_path, monkeypatch, door):
    """``git show HEAD:prompts/�.md`` would succeed, with the neighbour's text. The row says why no preimage is read,
    names no address for one, and nothing of the neighbour is stored or sent."""
    from ouroboros.tools import review_brief_coupling as coupling

    repo, stored, store = _deleted_beside_its_lookalike(tmp_path), [], coupling._store_review_source
    monkeypatch.setattr(coupling, "_store_review_source", lambda repo_dir, brief, raw, source_id, **k: (
        stored.append(raw), store(repo_dir, brief, raw, source_id, **k))[1])
    rows, text = _required(door, repo, tmp_path / "drive", monkeypatch)
    owed = {row["path"]: row for row in rows if row["disposition"] != "review_subject"}
    assert set(owed) == {"prompts/�.md", "prompts/Имя с пробелом.md"}
    gone, named = owed["prompts/�.md"], owed["prompts/Имя с пробелом.md"]
    assert (gone["disposition"], gone["coverage_basis"], gone["reason"]) == (
        "deleted", "preimage_unavailable", file_pack.UNADDRESSABLE_NAME)
    assert not {"preimage", "preimage_of", "complete_sha256"} & set(gone)
    assert (named["coverage_basis"], named["source_revision"]) == (
        "candidate_blob", hashlib.sha256("ПРАВКА\n".encode("utf-8")).hexdigest())
    assert "SURVIVING_NEIGHBOUR" not in text and not any(b"SURVIVING_NEIGHBOUR" in raw for raw in stored)
    assert f"- prompts/�.md (deleted, {file_pack.UNADDRESSABLE_NAME})" in text  # the touched list sizes no neighbour


def test_a_pack_read_from_the_folder_opens_no_lookalike_either(tmp_path):
    repo = _deleted_beside_its_lookalike(tmp_path)
    pack, omitted = file_pack.build_touched_file_pack(repo, ["prompts/�.md", "prompts/Имя с пробелом.md"])
    assert omitted == ["prompts/�.md"] and "SURVIVING_NEIGHBOUR" not in pack
    assert _entry("prompts/Имя с пробелом.md", "ПРАВКА\n") in pack


def test_a_required_name_the_tree_holds_ambiguously_is_a_gap_never_the_folders_file(tmp_path):
    """Two prompt names that decode alike, set straight into the index, beside a folder file named as both decode:
    that row is a gap, the folder's text never stands in, and the neighbour in the same read keeps its own answer."""
    from ouroboros.tools.scope_required_sources import scope_required_sources

    repo = _repo(tmp_path, {"prompts/SYSTEM.md": "BASE prompt\n"})
    _write(repo, {"prompts/SYSTEM.md": "STAGED_B prompt\n"})
    _git(repo, "add", "-A")
    oid = _git(repo, "rev-parse", ":prompts/SYSTEM.md").stdout.strip().encode()
    subprocess.run(["git", "-C", str(repo), "update-index", "-z", "--index-info"], check=True, input=b"".join(
        b"100644 %s 0\t%s\0" % (oid, name) for name in (b"prompts/\xff.md", b"prompts/\xfe.md")))
    tree = _git(repo, "write-tree").stdout.strip()
    _write(repo, {"prompts/�.md": "UNSTAGED_C neighbour\n"})

    system, alike = scope_required_sources(repo, [("M", "prompts/SYSTEM.md"), ("A", "prompts/�.md")],
                                           staged_tree_sha=tree)
    assert (alike["path"], alike["coverage_basis"], alike.get("reason")) == (
        "prompts/�.md", "source_unavailable", file_pack.UNADDRESSABLE_NAME)
    assert "complete_sha256" not in alike
    assert (system["complete_sha256"], system["coverage_basis"]) == (
        hashlib.sha256(b"STAGED_B prompt\n").hexdigest(), "candidate_blob")


@pytest.mark.parametrize("case", ["plain", "unavailable_frame", "backend", "web_excerpt", "web_book",
                                  "book_snapshot", "book_altered", "snapshot_dropped", "tight", "missing_book", "core"])
def test_a_framed_packet_fits_the_installed_screen_rules_at_the_actual_chat_boundary(tmp_path, monkeypatch, case):
    """#5132: the gate's fitted text and the send's evidence are different facts. Observe both at chat, including
    fallback, a text-only seat, and the complete bytes after the author changes the original image."""
    import base64
    import io
    from dataclasses import replace

    import httpx
    import openai
    from PIL import Image

    from ouroboros import review_frames
    from ouroboros.review_execution import ApiChatReviewExecutor, ReviewAssignment
    from ouroboros.review_records import ReviewRequest, ReviewSlot
    from ouroboros.tools import review as review_tool
    from ouroboros.tools.review_multi_model import triad_api_messages
    from tests.review_pool_rosters import set_review_pool

    address = "docs/DESIGN.md#How to build a screen"
    image_model, text_model = "openai/vision-fixture", "openai/text-fixture"
    path = "web/fixture.js" if case.startswith("web_") else "notices.py"
    root = pathlib.Path(__file__).resolve().parents[1]
    installed = (root / "docs/DESIGN.md").read_text(encoding="utf-8")
    edits = [(path, '"loading"\n', '"ready"\n')]
    if case in {"book_snapshot", "book_altered", "snapshot_dropped"}:
        after = installed.replace("Each quantity is one record", "Each quantity is a copy", 1) if case == (
            "book_altered") else installed
        edits.append(("docs/DESIGN.md", installed + "\nRemoved tail outside the reviewed section.\n", after))
    repo = _replayed_subject(tmp_path, {}, edits)
    data = tmp_path / "drive"
    ctx, frozen = _frozen_index(repo, data)
    screen = _source_section(root, address)
    book = installed.strip()
    assert "### Quantities" in screen
    if case == "missing_book":
        frozen = replace(frozen, spec=replace(frozen.spec, governance_root=str(tmp_path / "missing")))
    if case == "core":
        frozen = replace(frozen, spec=replace(frozen.spec, layer="core"))

    with io.BytesIO() as png:
        Image.new("RGB", (6, 4), "red").save(png, format="PNG")
        raw = png.getvalue()
    image = tmp_path / "after.png"
    if case not in {"plain", "unavailable_frame"}:
        image.write_bytes(raw)
    manifest = tmp_path / "frames.json"
    manifest.write_text(json.dumps({"frames": [{"id": "after", "path": image.name}]}), encoding="utf-8")
    frames = (review_frames.freeze_frames_manifest(manifest, data_root=data, task_id="t-screen")
              if case != "plain" else {})
    image.write_bytes(b"changed after freeze")
    ctx._commit_review_frames = frames

    set_review_pool(monkeypatch, [image_model, text_model])
    monkeypatch.setattr(review_tool, "_preflight_check", lambda *a: None)
    monkeypatch.setattr("ouroboros.review_native_images.route_image_gap", lambda slot:
                        "fixture route has no image input" if slot.model == text_model else "")
    state = _ladder(monkeypatch)
    state.update(window=10**7 if case == "web_book" else 100_000, limit=10**9, staged=frozen.diff_text)
    if case in {"web_excerpt", "snapshot_dropped"}:
        state["limit"] = review_tool.estimate_tokens(book) - 1  # even the whole book alone is too large

    def prepare():
        return review_tool._prepare_unified_review(ctx, "Review", subject=frozen)

    if case == "tight":
        state["limit"] = 1
        assert prepare()[2]  # measure this packet's floor after every fitting step
        state["limit"] = state["settles"][-1][1] - 1
        assert prepare()[2]
        state["limit"] += 1  # the same complete diff still fits without the optional section
    prepared, early, exited = prepare()
    assert not exited and prepared, early
    prompt, stable = prepared["prompt"], prepared["stable_prefix_len"]
    wanted = case in {"backend", "web_excerpt", "web_book", "book_snapshot", "book_altered", "snapshot_dropped"}
    assert prompt.count(screen) == int(wanted)
    assert (book in prompt) == (case in {"web_book", "book_snapshot"})
    assert screen not in prompt[:stable]
    rows = [row for row in prepared["governance_manifest"] if row["path"] == address]
    if case in {"backend", "web_excerpt", "book_snapshot", "book_altered", "snapshot_dropped"}:
        assert [(row["disposition"], row["chars"]) for row in rows] == [("inline", len(screen))]
        assert ("full touched file" in rows[0]["reason"]) == (case == "book_snapshot")
    elif case in {"tight", "missing_book"}:
        assert len(rows) == 1 and rows[0]["disposition"] == "navigation"
        assert f"`{address}`" in prompt
        assert ("left out of this packet for fit" if case == "tight" else "is unavailable") in prompt
    else:
        assert not rows
    if case == "unavailable_frame":
        assert "Unavailable: no such file." in prompt
    staged = prompt.split("## Staged diff\n\n", 1)[1].split("\n\n## Changed files", 1)[0].strip()
    assert staged in (frozen.diff_text.strip(), frozen.render_prompt_diff(0).strip())
    assert review_tool.estimate_tokens(prompt) <= state["limit"]

    messages, _ = triad_api_messages(prompt, stable, TRIAD_USER_TURN, layer=prepared["layer"])
    request = ReviewRequest(surface="multi_model_review", goal="Review", messages=messages,
                            evidence={review_frames.FRAMES_KEY: prepared["authored_frames"]})
    for model in (image_model, text_model):
        calls = []

        def chat(messages, **_):
            calls.append(messages)
            if case == "backend" and model == image_model and len(calls) == 1:
                error = openai.BadRequestError("image input unsupported", body={"code": "unsupported_image"},
                    response=httpx.Response(400, request=httpx.Request("POST", "https://provider.invalid/chat")))
                error.physical_attempt_capture = SimpleNamespace(state="settled", attempt_id="refusal",
                    provider_status_code=400, provider_code="unsupported_image", provider_error="image input unsupported")
                raise error
            return {"content": "[]"}, {}

        slot = ReviewSlot(slot_id=model, model=model, use_local=False)
        executor = ApiChatReviewExecutor(ReviewAssignment(request=request, slot=slot), llm=SimpleNamespace(chat=chat))
        assert executor.execute().raw_text == "[]"
        has_frame = case not in {"plain", "unavailable_frame"}
        retry = case == "backend" and model == image_model
        assert len(calls) == (2 if retry else 1)
        for index, sent in enumerate(calls):
            assert "".join(block["text"] for block in sent[0]["content"]).count(screen) == int(wanted)
            user = sent[-1]["content"]
            if not has_frame:
                assert user == TRIAD_USER_TURN
                continue
            pixels = [base64.b64decode(block["image_url"]["url"].split(",", 1)[1])
                      for block in user if block["type"] == "image_url"]
            went = model == image_model and index == 0
            assert pixels == ([raw] if went else [])
            notes = "\n".join(block["text"] for block in user if block["type"] == "text")
            assert f"{int(went)} of 1 frozen frames are attached" in notes
            if not went:
                assert '"not seen"' in notes
                assert ("fixture route has no image input" if model == text_model else "unsupported_image") in notes
