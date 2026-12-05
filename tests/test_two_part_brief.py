"""One brief, two parts (PR-3 B): ``review_admission.build_two_part_brief``.

The pure builder renders the brief ONE seat would receive for a frozen subject,
callable outside the gate (step R). A retrieving seat is asked both questions —
Part 1 the change, Part 2 the coupling — and answers contract B; a packet seat
is asked the change alone and answers contract A; a coupling-only seat answers
the coupling alone. Every brief carries exactly one anti pattern-lock guard and
the author's questions ride the goal section.
"""

from __future__ import annotations

import hashlib
import pathlib
import subprocess
from types import SimpleNamespace

import pytest

from ouroboros.review_ledger import PART_CHANGE, PART_COUPLING, seat_parts
from ouroboros.tools.review_admission import build_two_part_brief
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

# (comment-touched file lines, added test file lines or 0, window, the delivery held)
MEASURED_DELIVERY = [
    (900, 0, 131_072, "full"),
    (150, 220, 100_000, "diff"),
    (150, 273, 100_000, "diff"),     # holds all the inline share selected (that target: 305, then refused;
                                     # ca7009c149c1: 280; d94d2b0788: 281; 1e8e05a7d8: 277; 998836bfc2: 276)
    (150, 274, 100_000, "diff"),     # the last size that does: one line more than 273, still the whole design section
    (150, 275, 100_000, "diff"),     # one line more: the design bible gives way to its principles, nothing is refused.
                                     # The pair 274/275 moves with any inlined text (the 06-1 preamble lost 3
                                     # characters; the docs/ARCHITECTURE.md title loses "-alpha.0", 8 more, at the
                                     # release cut). 273, 274 (whole) and 275 (principles) were measured on both the
                                     # development and the release title, as were 582/583, 280/281 and the history
                                     # windows below.
    (150, 400, 100_000, "diff"),     # the units return in the share's own order: the protocol first, no design form after it
    (150, 582, 100_000, "diff"),     # the last size this window reviews at all: every reviewer's rules, the whole diff,
                                     # and the line naming the protocol as left out (its price moved this from 586
                                     # to 583; the target's shorter DESIGN.md and chapters gave one line back; 584 at
                                     # ca7009c149c1; 587 at e915c1724d; 588 at d94d2b0788; 584 at 1e8e05a7d8)
    (150, 583, 100_000, "refused"),  # the irreducible packet: the control that keeps the boundary honest
    (280, 0, 100_000, "full"),       # the last whole-source size at this window (that target: 311; ca7009c149c1: 286;
                                     # e915c1724d: 287; d94d2b0788: 288; 1e8e05a7d8: 284; 998836bfc2: 282; 281 gives
                                     # the diff)
    (312, 0, 100_000, "diff"),
    (900, 0, 256_000, "full"),       # roomy control
]
_RULES = ["docs/CHECKLISTS.md#Shared Contract Ownership", "docs/architecture/10-key-invariants.md"]
_PROTOCOL = "docs/development/05-review-and-commit-protocol.md"
# The governance units (``## <address>`` in the packet, in its order) at the sizes where the selection gives way.
SELECTED = {
    (150, 273): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 274): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: the whole section)"],
    (150, 275): [*_RULES, _PROTOCOL, "docs/DESIGN.md#Design bible (excerpt: principles 1–9 only)"],
    (150, 400): [*_RULES, _PROTOCOL],
    (150, 582): _RULES,
}
# What a packet's seat is told of a matched unit it was not given (``governance_context.PACKET_LEFT_OUT``).
LEFT_OUT = {(150, 273): None, (150, 400): None, (150, 582): _PROTOCOL, (900, 0): None}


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
        with (subject / "web" / "modules" / "fixture.js").open("a", encoding="utf-8") as stream:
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
    ('supervisor/schedule_notes.py', 'schedule_notes.py — due `kind:"notify"` → signed `reminder` System row (no model, no retry)'),
    ('supervisor/task_reaper.py', 'task_reaper.py — off-loop reaper (timeout never retries, crash, idle, unready; unconfirmed death keeps reaping; mints no cancel intents) (§5)'),
    ('supervisor/steering.py', 'steering.py — host-minted `issuer` mailbox steering (refused during pending cancel; §6)'),
    ('ouroboros/owner_hurry.py', 'owner_hurry.py — task-local `kind=hurry` latch, one line for running work, never a chat message (§5)'),
    ('ouroboros/outcome_receipt_store.py', 'outcome_receipt_store.py — verification-receipt store; zero-run writes `incomplete`/`unknown` only (zero-run "complete" is unverifiable self-report)'),
    ('ouroboros/cost_projection.py', 'cost_projection.py — sole task-cost projection (`accounted_upper_bound_usd`, null ≠ $0.00) (§6 Budget tracking)'),
    ('ouroboros/delegate_start_claims.py', 'delegate_start_claims.py — serializes custody recheck/`START_REQUESTED` outside waits (retries never hold root/store locks)'),
    ('ouroboros/workspace_admission.py', 'workspace_admission.py — disjoint roots, Project binding, never system-repo fallback (§6 Owner routing verbs; CLI / Headless Boundary)'),
    ('ouroboros/review_slot_cancel.py', 'review_slot_cancel.py — typed cancel outcomes reporting only proof (`ReviewSessionSucceededResultUnavailable`, never "may still be live")'),
    ('web/modules/settings_language.js', 'i18n.js, settings_language.js — chrome-only translation overlay; chat prose, logs, code and owner names never walked (§3 Settings)'),
    ('web/modules/project_reference.js', 'project_reference.js, task_reference.js — sole Project and Main task doors (DESIGN)'),
    ('web/modules/model_chooser.js', 'model_roles.js, model_role_values.js, model_chooser.js — Settings/setup/wait role editor, saved-value maps and route chooser; catalogs never assign (§3 Navigation)'),
    ('supervisor/task_admission.py', 'task_admission.py — duplicate-ingress reservation fences before effects (§5)'),
    ('supervisor/schedule_occurrence.py', 'schedule_time.py, schedule_occurrence.py — cron/tz parsing; at most one root per occurrence'),
    ('supervisor/direct_roots.py', 'direct_roots.py — retired: old file folded/removed at boot (§5)'),
    ('ouroboros/agent_startup_checks.py', 'agent_startup_checks.py — boot health (warning-only) and self-restart host adoption (§2)'),
    ('ouroboros/evolution_checkpoints.py', 'evolution_checkpoints.py, evolution_fingerprint.py — append-only campaign checkpoints; canonical objective repeat fingerprint'),
    ('ouroboros/cancel_intents.py', 'cancel_intents.py — sole ingress `request_cancel`, durable projection, claim fencing, fail-closed reads (§5; §10.14–15)'),
    ('ouroboros/local_custody_repair.py', 'local_custody_repair.py, custody_owed.py — ended claims retire on proof; unwritten facts stay owed (§6 Owner Continue)'),
    ('ouroboros/custody_owed.py', 'local_custody_repair.py, custody_owed.py — ended claims retire on proof; unwritten facts stay owed (§6 Owner Continue)'),
    ('ouroboros/_usage_settlement.py', '_usage_settlement.py — usage/price evidence projected outside ledger tx (§6 Budget tracking)'),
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
# sentence in the review protocol chapter (998836bfc2: 100,450 and 101,550). The first change also leaves the rows out
# again from 100,650 to 100,800 (998836bfc2: 100,550 to 100,600; 1e8e05a7d8: 100,500 to 100,600; d94d2b0788: 100,300
# to 100,450), a band the settle step had before these re-measures; it is named as left out.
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
    ({"docs/DESIGN.md": (1, 1, 321_047), "web/ui.css": (0, 2, 120_198)}, 100_550, "diff", (UI_CONTRACTS, DIRECTORY_ROWS)),
    ({"docs/DESIGN.md": (1, 1, 317_362), "tests/test_phone_keyboard_recovery_browser.py": (5, 5, 81_942),
      "tests/test_ui_coherence_browser.py": (1, 1, 89_734), "web/ui.css": (1, 1, 113_592)}, 101_650, "diff",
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


@pytest.mark.parametrize("files, window, rung, sections", HISTORY)
def test_replayed_history_keeps_the_target_sections_and_directory_rows(tmp_path, monkeypatch, files, window, rung,
                                                                      sections):
    """A chapter opening already carried by the packet navigation is not selected again, so the change-specific share
    goes to the sections and directory rows the pre-PR target selected for the same paths (measured 27 Nov 2026 at
    7981018bb40e with the target's governance code and documents), at the window ``HISTORY`` holds each to. Each
    unit is read where the packet heads it and compared with its source: a section's whole text as its chapter's
    file holds it, the directory's own rows that name a touched file, all of them and no other."""
    from ouroboros.tools import review as review_tool
    from ouroboros.tools.registry import ToolContext

    def lines(count, word):
        return "".join(f"/* {word} line {index:05d}: " + "x" * 60 + " */\n" for index in range(count))

    root = pathlib.Path(__file__).resolve().parents[1]
    repo = tmp_path / "subject"
    repo.mkdir()
    _git(repo, "init", "-q")
    for key, value in (("user.email", "t@example.com"), ("user.name", "t"), ("commit.gpgsign", "false")):
        _git(repo, "config", key, value)
    for path, (added, deleted, size) in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(lines(max(size // 80, deleted + 1), "base"), encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    for path, (added, deleted, _size) in files.items():
        body = (repo / path).read_text(encoding="utf-8").split("\n")
        body = body[:len(body) - 1 - deleted] + [line for line in lines(added, "new").split("\n") if line] + [""]
        (repo / path).write_text("\n".join(body), encoding="utf-8")
    _git(repo, "add", "-A")
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "drive")
    ctx._review_iteration_count = 0
    frozen = freeze_subject(ctx, ReviewSubjectSpec("system_repo", str(repo), "index", surface="commit_gate",
                                                   governance_root=str(root), layer="body"))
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


def test_review_packet_delivery_is_monotone_across_window_grid(tmp_path, monkeypatch):
    """A larger context window must never drop units (such as directory rows) delivered at a smaller one (#4800)."""
    from ouroboros.tools import review as review_tool
    from ouroboros.tools.registry import ToolContext

    files, _w, _rung, sections = HISTORY[0]

    def lines(count, word):
        return "".join(f"/* {word} line {index:05d}: " + "x" * 60 + " */\n" for index in range(count))

    root = pathlib.Path(__file__).resolve().parents[1]
    repo = tmp_path / "subject"
    repo.mkdir()
    _git(repo, "init", "-q")
    for key, value in (("user.email", "t@example.com"), ("user.name", "t"), ("commit.gpgsign", "false")):
        _git(repo, "config", key, value)
    for path, (added, deleted, size) in files.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(lines(max(size // 80, deleted + 1), "base"), encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    for path, (added, deleted, _size) in files.items():
        body = (repo / path).read_text(encoding="utf-8").split("\n")
        body = body[:len(body) - 1 - deleted] + [line for line in lines(added, "new").split("\n") if line] + [""]
        (repo / path).write_text("\n".join(body), encoding="utf-8")
    _git(repo, "add", "-A")
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "drive")
    ctx._review_iteration_count = 0
    frozen = freeze_subject(ctx, ReviewSubjectSpec("system_repo", str(repo), "index", surface="commit_gate",
                                                   governance_root=str(root), layer="body"))
    for w in (100_450, 100_500, 100_550, 100_600, 100_650):
        monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *_a, _w=w, **_k: _w)
        text = build_two_part_brief(frozen, PACKET, drive_root=tmp_path / "drive", goal="Review")["system"]
        for address in sections:
            if address == DIRECTORY_ROWS:
                full_doc = DIRECTORY_ROWS.split("#", 1)[0]
                if f"## {full_doc}\n\n" in text:
                    unit = _delivered_unit(text, full_doc)
                    assert all(row in unit for row in _directory_rows(root, files)), f"window {w} missed rows in {full_doc}"
                else:
                    assert _delivered_unit(text, address), f"window {w} dropped {address}"
            else:
                assert _delivered_unit(text, address), f"window {w} dropped {address}"


def test_fit_triad_prompt_compact_diff_does_not_regress_governance_at_u3_boundary(monkeypatch):
    """Crossing the -U0 -> -U3 diff threshold must never evict governance units delivered under -U0 (#4800)."""
    from types import SimpleNamespace
    from ouroboros.tools import review as review_tool, review_admission

    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: 1_000_000)
    units = [("sec1", "A" * 160), ("sec2", "B" * 160)]  # 40 tokens each (4 chars/token)
    state = {"admitted": set()}

    def _gov():
        left_out = [(name, len(txt) // 4) for name, txt in units if name not in state["admitted"]]

        def resettle(decisions):
            for k, v in decisions.items():
                if v:
                    state["admitted"].add(k)
                else:
                    state["admitted"].discard(k)
            return _gov()

        return SimpleNamespace(share_admitted=[], left_out=left_out, resettle=resettle)

    def assemble(files, diff):
        gov_txt = "".join(txt for name, txt in units if name in state["admitted"])
        return files + diff + gov_txt, 0

    def _settle(gov):
        state["admitted"] = {n for n, _ in units} - {n for n, _ in gov.left_out}

    assemble.governance = _gov
    assemble.settle = _settle

    diff_u3 = "D3" * 400   # 200 tokens
    diff_u0 = "D0" * 50    # 25 tokens
    seen = []
    for limit in (210, 290, 400):
        state["admitted"] = set()
        monkeypatch.setattr(review_tool, "_quorum_input_token_limit", lambda *a, _l=limit, **k: _l)
        prompt, _prefix, refused = review_admission.fit_triad_prompt(
            ["m1"], assemble, "F" * 1600, diff_u3, [], pathlib.Path("."),
            compact_diff=lambda: diff_u0,
        )
        assert not refused
        seen.append((limit, frozenset(state["admitted"]), diff_u3 in prompt))
    # At 210 and 290, both governance sections stay admitted (via -U0); at 400, -U3 joins without dropping either.
    assert seen[0][1] == frozenset({"sec1", "sec2"})
    assert seen[1][1] == frozenset({"sec1", "sec2"})
    assert seen[2] == (400, frozenset({"sec1", "sec2"}), True)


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
    """Thirteen synthetic web modules with one trailing comment each: at 263,750, the smallest 250-token step where
    this packet fits them (``MEASURED_DELIVERY``'s comment; the target before #4325 and at ca7009c149c1: 262,750),
    it sends all thirteen full bodies, each under its own heading, its changed-files list pointing at the file
    headings it already carries instead of repeating thirteen paths."""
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
    monkeypatch.setattr(review_tool, "reviewer_context_window", lambda *a, **k: 263_750)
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
