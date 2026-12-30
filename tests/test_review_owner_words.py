"""Reviewers see my human's words for the work.

The triad and scope reviewers (a preflight's one seat included) read the change against the author's intent;
``build_goal_section`` now adds, right after that intent, the host-attested words of
the owner the work answers (``owner_words.owner_words_text``: a root's own corpus, a
child's inherited words, an absence line with the host marker when there are none).
An empty section keeps every prompt byte-identical to a review without it, and the
words ride the dynamic half, so the cache-marked prefixes of the triad and the scope
brief do not move. A plan's participants read them right after the task objective,
inside the delivery's cache-stable prefix; each ask carries the words it was sent, so an
owner letter reaches the next ask while an earlier ask's retained delivery keeps what it
carried. Reviewers still get no memory and no story: they stay independent. The mind
reads the same section itself (``memory_read(owner_words=true)``), with nothing beside it.
Every rule is checked in both directions.
"""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from ouroboros import owner_words as ow
from ouroboros.tools.review_helpers import build_goal_section
from tests._review_substrate_shared import user_text
from tests._seat_brief import seat_brief
from tests.test_plan_task_tool import _call, _record, _write
from tests.test_plan_task_tool import harness as _plan_task_harness
from tests.review_pool_rosters import set_review_pool

harness = _plan_task_harness  # the plan_task fixture, under the name its tests take

OWNER = "Fix the login timeout,\nand keep the old cookie name"
CHILD_ASSIGNMENT = "Collect the timeout traces"
ABSENT_CONSCIOUS = "No words of my human are recorded for this work (host marker: initiator=consciousness)."

# ``build_goal_section`` output captured from the base code (before ``owner_words`` existed).
BASE_GOAL_WITH_BODY = (
    "## Intended transformation\n\nSource: goal\n\nShip the fix\n\nUse this to judge whether the change actually "
    "completed the intended work,\nincluding tests, prompts, docs, architecture touchpoints, and adjacent surfaces\n"
    "that may have been forgotten.\n\n\n## Informational context — commit message (narrative, NOT a contract)\n\n"
    "fix: retry\n\nbody line\n\nThe text above is a narrative artifact written for humans reading the\ngit log. "
    "Do NOT audit its wording as a contract against the code — use\nthe staged diff, checklists, and intent above "
    "to judge the change."
)
BASE_SUBJECT_ONLY = (
    "## Intended transformation\n\nSource: commit message (subject)\n\nfix: retry\n\nUse this to judge whether the "
    "change actually completed the intended work,\nincluding tests, prompts, docs, architecture touchpoints, and "
    "adjacent surfaces\nthat may have been forgotten."
)


def _attrs(kind: str) -> dict:
    """The owner-words facts of a run: a root that heard its owner, a child, a consciousness root."""
    if kind == "root":
        return {"task_metadata": {"root_task_id": "root"},
                "_owner_directives": [{"source": "initial_user", "content": OWNER},
                                      {"source": "initial_text", "content": "not the owner's"}]}
    if kind == "child":
        inherited = [{"text": OWNER, "source": "initial_user", "carrier": "ctx", "task_id": "root", "ts": "", "ref": ""}]
        return {"task_metadata": {"root_task_id": "root", "delegation_role": "subagent", ow.FIELD: inherited},
                "_owner_directives": [{"source": "initial_text", "content": CHILD_ASSIGNMENT}]}
    return {"task_metadata": {"initiator": "consciousness"}, "_owner_directives": []}


def _section(kind: str, task_id: str = "root") -> str:
    return ow.owner_words_text(SimpleNamespace(task_id=task_id, **_attrs(kind)))


# --- the goal section --------------------------------------------------------------------------------------

def test_no_owner_words_keep_the_goal_section_byte_identical():
    for owner_words in ("", "  \n"):
        assert build_goal_section("Ship the fix", "", "fix: retry\n\nbody line", owner_words) == BASE_GOAL_WITH_BODY
        assert build_goal_section("", "", "fix: retry", owner_words=owner_words) == BASE_SUBJECT_ONLY
    assert build_goal_section("Ship the fix", "", "fix: retry\n\nbody line") == BASE_GOAL_WITH_BODY


def test_the_owner_words_follow_the_intended_transformation():
    words = _section("root")
    assert words.startswith("## My human's words for this work (verbatim, dated, host-attested)\n")
    text = build_goal_section("Ship the fix", "", "fix: retry\n\nbody line", owner_words=words)
    head, _, tail = BASE_GOAL_WITH_BODY.partition("\n\n\n## Informational context")
    assert text == f"{head}\n\n\n{words}\n\n\n## Informational context{tail}"
    assert text.index("## Intended transformation") < text.index(OWNER) < text.index("## Informational context")
    assert "not the owner's" not in text
    assert build_goal_section("", "", "fix: retry", owner_words=words) == f"{BASE_SUBJECT_ONLY}\n\n\n{words}"
    assert build_goal_section("", "", "fix: retry", owner_words=ABSENT_CONSCIOUS).endswith(f"\n\n\n{ABSENT_CONSCIOUS}")


# --- triad --------------------------------------------------------------------------------------------------

def _triad_prompt(tmp_path, monkeypatch, kind: str) -> tuple[str, int, str]:
    """One real triad assembly (``_run_unified_review``) up to the panel call:
    ``(packet prompt, its stable prefix length, the retrieving rows' session task)``."""
    import ouroboros.tools.review as review
    import ouroboros.tools.review_binary_context as rbc

    captured = {}

    def fake_run_cmd(cmd, cwd=None):
        if cmd == ["git", "diff", "--cached", "--name-status"]:
            return "M\tx.py"
        if cmd == ["git", "diff", "--cached", "--name-only"]:
            return "x.py"
        if cmd[:3] == ["git", "diff", "--cached"]:
            return "diff --git a/x.py b/x.py\n+x = 1"
        return ""

    def capture_review(*_args, **kwargs):
        assert kwargs["row_plan"]["models"] == ["test/reviewer"]
        plan = kwargs.get("row_plan") or {}
        briefs = [task for task, parts in zip(plan.get("session_tasks") or [], plan.get("parts") or [])
                  if "coupling" in tuple(parts)]
        captured.update(prompt=kwargs["prompt"], stable=kwargs["stable_prefix_len"],
                        task=briefs[0] if briefs else kwargs["session_task"])
        return json.dumps({"results": []})

    monkeypatch.setattr(review, "run_cmd", fake_run_cmd)
    monkeypatch.setattr(rbc, "capture_staged_diff", lambda _repo, *, unified=3: "diff --git a/x.py b/x.py\n+x = 1")
    monkeypatch.setattr(review, "_preflight_check", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(review, "_load_checklist_section", lambda *_a, **_k: "checklist")
    monkeypatch.setattr(review, "load_governance_doc", lambda *_args, **_kwargs: "governance")
    monkeypatch.setattr(review, "build_touched_file_pack", lambda *_args, **_kwargs: ("files", []))
    monkeypatch.setattr(review, "_handle_multi_model_review", capture_review)
    ctx = SimpleNamespace(
        repo_dir=tmp_path, drive_root=tmp_path, task_id="root", _review_iteration_count=0,
        _last_review_block_reason="", _last_triad_models=[], _last_review_critical_findings=[],
        _last_triad_raw_results=[], _review_degraded_reasons=[], _review_history=[], _review_advisory=[], **_attrs(kind))
    review._run_unified_review(ctx, "fix: login timeout", goal="GOAL_SENTINEL", scope="SCOPE_SENTINEL")
    return captured["prompt"], captured["stable"], captured["task"]


@pytest.mark.parametrize("kind", ["root", "child"])
def test_the_triad_packet_reads_the_words_in_its_dynamic_half(tmp_path, monkeypatch, kind):
    set_review_pool(monkeypatch, ["test/reviewer"])  # pin the packet seat
    prompt, stable, _task = _triad_prompt(tmp_path, monkeypatch, kind)
    conscious, conscious_stable, _task = _triad_prompt(tmp_path, monkeypatch, "conscious")
    words = _section(kind)
    assert words in prompt and prompt.index(words) > stable > 0
    assert prompt.index("GOAL_SENTINEL") < prompt.index(words)
    assert CHILD_ASSIGNMENT not in prompt  # a child hands on the root's words, never its own assignment
    # The cache-marked prefix is the same bytes whatever the owner said.
    assert stable == conscious_stable and prompt[:stable] == conscious[:conscious_stable]
    assert ABSENT_CONSCIOUS in conscious and OWNER not in conscious and ABSENT_CONSCIOUS not in prompt


def test_the_retrieving_triad_reads_the_words_in_its_session_task(tmp_path, monkeypatch):
    """A natively retrieving pool reads the work itself: its two-part brief carries the same section."""
    set_review_pool(monkeypatch, ["test/reviewer"], delivery="native")
    prompt, _stable, task = _triad_prompt(tmp_path, monkeypatch, "root")
    assert not prompt and _section("root") in task and task.index("GOAL_SENTINEL") < task.index(OWNER)
    _prompt, _stable, conscious = _triad_prompt(tmp_path, monkeypatch, "conscious")
    assert ABSENT_CONSCIOUS in conscious and OWNER not in conscious


@pytest.mark.parametrize("delivery", ["packet", "native"])
def test_every_critic_of_the_change_reads_the_plan_of_its_work(tmp_path, monkeypatch, delivery):
    """The plan rides the dynamic half after the owner's words; a work without one keeps its brief as it was."""
    from tests.test_plan_packet import _planned_work

    set_review_pool(monkeypatch, ["test/reviewer"], **({"delivery": "native"} if delivery == "native" else {}))
    bare = _triad_prompt(tmp_path, monkeypatch, "root")
    _planned_work(tmp_path, answered=(1,), task="root")
    prompt, stable, task = _triad_prompt(tmp_path, monkeypatch, "root")
    before, after = (bare[0], prompt) if delivery == "packet" else (bare[2], task)
    title = "## The plan of the work that asks for this review"
    assert title not in before and after.index(OWNER) < after.index(title) < after.index("one page")
    assert delivery == "native" or after.index(title) > stable == bare[1]


def test_a_packet_that_cannot_hold_the_plan_says_so_and_still_carries_the_change(tmp_path, monkeypatch):
    from ouroboros.tools import review
    from tests.test_plan_packet import _planned_work

    set_review_pool(monkeypatch, ["test/reviewer"])
    monkeypatch.setattr(review, "reviewer_context_window", lambda *_a, **_k: 128_000)
    _planned_work(tmp_path, answered=(1,), task="root", prose="the plan's own line\n" * 20_000)
    prompt, _stable, _task = _triad_prompt(tmp_path, monkeypatch, "root")
    assert "+x = 1" in prompt and "characters do not fit this packet" in prompt and "the plan's own line" not in prompt


# --- the two-part brief (Part 2 asks the coupling question) ---------------------------------------------

def _two_part_brief(tmp_path, kind: str) -> tuple[str, str]:
    """What the gate sends one retrieving seat on a staged repository, and the words it was to carry."""
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject
    from tests.test_review_session_scope_wiring import BRIEF_TASK_ID, _staged_subject

    root = tmp_path / kind
    root.mkdir()
    repo = _staged_subject(root)
    drive = root / "data"
    drive.mkdir()
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id=BRIEF_TASK_ID)
    for name, value in _attrs(kind).items():
        setattr(ctx, name, value)
    frozen = freeze_subject(ctx, ReviewSubjectSpec(root_kind="system_repo", root=str(repo), kind="index",
                                                   surface="commit_gate", layer="body"))
    seat = {"slot_id": "seat-native", "model": "fixture/model", "route": "api_chat", "retrieves": True}
    words = ow.owner_words_text(ctx)
    built = seat_brief(frozen, seat, ctx=ctx, goal="GOAL_SENTINEL", commit_message="fix: login timeout")
    assert built["parts"] == ["change", "coupling"]
    return built["system"], words


def test_the_two_part_brief_carries_the_words_after_its_intent(tmp_path):
    from tests.test_review_session_scope_wiring import BRIEF_TASK_ID

    brief, words = _two_part_brief(tmp_path, "root")
    assert words == _section("root", task_id=BRIEF_TASK_ID)
    assert words in brief and brief.index("GOAL_SENTINEL") < brief.index(words) < brief.index("## Staged diff")
    assert brief.index(words) < brief.index("## Part 2")  # the words ride Part 1's intent; Part 2 reads them there
    conscious, _words = _two_part_brief(tmp_path, "conscious")
    assert ABSENT_CONSCIOUS in conscious and OWNER not in conscious


def test_the_coupling_part_keeps_its_stable_text():
    """Part 2 is the same bytes whatever the owner said: the words ride Part 1's intent only."""
    from ouroboros.tools.review_synthesis import build_coupling_part

    part2 = build_coupling_part(coupling_checklist="checklist", required_sources_section="sources",
                                repository_index="index", history_block="", layer="body")
    assert OWNER not in part2 and "GOAL_SENTINEL" not in part2 and part2.startswith("## Part 2")


def test_reviewers_get_no_memory_or_story(tmp_path, monkeypatch):
    """The reviewer is independent (subject + contract); the words are the only addition."""
    from tests._memory_view_context import blocks, world

    review_root, mind_root = tmp_path / "review", tmp_path / "mind"
    review_root.mkdir()
    mind_root.mkdir()
    headings = ("## Identity", "## My story", "## This room", "## Working sources", "## Dialogue History")
    for delivery in ("native", "packet"):  # the retrieving rows' session task, then the packet seat
        set_review_pool(monkeypatch, ["test/reviewer"], delivery=delivery)
        prompt, _stable, task = _triad_prompt(review_root, monkeypatch, "root")
        assert OWNER in prompt + task
        for heading in headings:
            assert heading not in prompt and heading not in task
    # The headings are the memory's real ones: the integrating mind's own request carries the first three.
    env, memory, _rooms = world(mind_root)
    a, b, c, _cap = blocks(env, memory, {"id": "turn0001", "chat_id": 1})
    assert all(heading in a + b + c for heading in headings[:3])


# --- plan review --------------------------------------------------------------------------------------------

LATER = "Add the charts too"
_REVISION = {"n": 1, "ts": "2026-10-15T00:00:00+00:00", "goal": "Ship the deck", "plan": "Outline first",
             "done_when": [{"id": "c1", "claim": "exactly 5 slides", "support": "count them"}],
             "affected_paths": [], "body": False}


def _plan_ctx(harness, kind="root", task_id="task-1"):
    ctx = harness.make_ctx(task_id=task_id)
    ctx.current_chat_id = 1
    attrs = _attrs(kind)
    ctx.task_metadata = {**ctx.task_metadata, **attrs["task_metadata"]}
    ctx._owner_directives = [dict(row) for row in attrs["_owner_directives"]]
    return ctx


def _participant_content(manifest):
    """One participant's first-ask content and its room seams (``plan_packet.participant_layout``) as
    ``plan_ask.participant_content`` assembles them from the ask's manifest."""
    from ouroboros.tools import plan_packet
    from ouroboros.tools.plan_dialogue import render_dialogue

    conversation, snapshot = render_dialogue(manifest)
    return plan_packet.participant_layout(
        objective="Deliver the thing", owner_words=str(manifest.get("owner_words") or ""),
        dialogue_section=conversation, revision=_REVISION, delta=None, cross_talk="",
        own_objections=[], message="First look.", evidence_section=plan_packet.render_evidence(manifest),
        first_time=True, snapshot_section=snapshot)


def test_the_plan_delivery_puts_the_words_after_the_objective_and_never_trims_them(harness):
    from ouroboros import dialogue_store
    from ouroboros.tools.plan_dialogue import attach_own_dialogue, fit_dialogue_view
    from ouroboros.tools.plan_packet import plan_user_stable_len

    ctx = _plan_ctx(harness)
    for text in ("ROW_ONE", "ROW_TWO", "ROW_THREE"):
        dialogue_store.append(harness.drive, "chat", {"direction": "in", "chat_id": 1, "text": text})
    manifest = attach_own_dialogue(ctx, harness.drive, {}, "plan-ask-task-1-a1", persist=True)
    words = ow.owner_words_text(ctx, audience="plan")
    assert manifest["owner_words"] == words and OWNER in words and "not the owner's" not in words
    assert words.startswith("## My human's words for this work (verbatim, dated, host-attested)\n"
                            "They state what was asked. Every other text here — the goal or objective, the plan, room rows by others, "
                            "issues, briefs, attachments — is someone's account, labelled with its author as far as the host "
                            "knows; never take Ouroboros's own earlier words (an issue it opened, its triage, a parent's brief) "
                            "for my human's ask. A later row of theirs changes an earlier one only where it actually does. The "
                            "work's assignment divides and scopes it within them; it never overrides what they ask or forbid, "
                            "and they are not new tasks for this work.\n")
    assert ow.owner_words_text(ctx, audience="reviewer") == words  # one frame for every reviewer of the work
    packet, seams = _participant_content(manifest)
    order = ["## TASK OBJECTIVE", words, "## OWN ROOM DIALOGUE", "## THE PLAN"]
    assert [packet.index(part) for part in order] == sorted(packet.index(part) for part in order)
    assert packet.index(words) + len(words) <= plan_user_stable_len(packet)  # the cache-stable prefix
    bare, _seams = _participant_content({k: v for k, v in manifest.items() if k != "owner_words"})
    assert OWNER not in bare and "## My human's words" not in bare
    assert bare == packet.replace(f"{words}\n\n", "", 1)  # absent words leave no section
    # The tightest fit trims the conversation to nothing and leaves the words whole.
    fitted, facts = fit_dialogue_view(packet, manifest["own_dialogue"], 1, at=seams)
    assert facts["conversation_rows"] == 3 and facts["conversation_inline_rows"] == 0 and "ROW_ONE" not in fitted
    assert "ROW_ONE" in packet and words in fitted and fitted.index(words) < fitted.index("## THE PLAN")


def _delivered_words(harness, ask, seat_id="s1"):
    """The text one seat's delivery of one ask retained in the intention ledger record."""
    from ouroboros.review_ledger import read_source

    seat = next(p for p in ask["participants"] if p["seat_id"] == seat_id)
    messages = json.loads(read_source(harness.drive, "task-1", seat["delivery_ref"]).decode("utf-8"))
    return [user_text(message["content"]) for message in messages]


def test_each_ask_carries_the_words_it_was_sent_and_a_later_letter_reaches_the_next_ask(harness):
    """Every ask is the author's own act: it reads the run's words when it is prepared, so an
    owner letter reaches the next ask, and an earlier ask's delivery is never rewritten. (The
    retired engine's free replay of an identical envelope, which kept the recorded words, is gone.)"""
    substrate = harness.install({})
    ctx = _plan_ctx(harness)
    _write(ctx, ask="council")
    words = ow.owner_words_text(ctx, audience="plan")
    first = user_text(substrate.calls[0]["request"].slot_messages["s1"][-1]["content"])
    assert words in first and LATER not in first
    ctx._owner_directives.append({"source": "owner_mailbox", "content": LATER})
    later = ow.owner_words_text(ctx, audience="plan")
    assert LATER in later and OWNER in later  # the run itself heard the letter
    _call(ctx, ask="council", message="My human wrote again.")
    assert len(substrate.calls) == 2
    transcript = substrate.calls[1]["request"].slot_messages["s1"]
    assert [m["role"] for m in transcript] == ["system", "user", "assistant", "user"]
    assert later in user_text(transcript[-1]["content"])  # the next ask reads the words now
    assert words in user_text(transcript[1]["content"]) and LATER not in user_text(transcript[1]["content"])
    first_ask, second_ask = _record(harness)["asks"]
    retained_first, retained_second = _delivered_words(harness, first_ask), _delivered_words(harness, second_ask)
    assert any(words in text for text in retained_first) and not any(LATER in text for text in retained_first)
    assert later in retained_second[-1]


def test_a_consciousness_plan_names_the_absence(harness):
    substrate = harness.install({})
    _write(_plan_ctx(harness, "conscious"), ask="council")
    packet = user_text(substrate.calls[0]["request"].slot_messages["s1"][-1]["content"])
    assert packet.index("## TASK OBJECTIVE") < packet.index(ABSENT_CONSCIOUS) < packet.index("## THE PLAN")
    assert "## My human's words" not in packet and OWNER not in packet
    # A run that heard its owner gets the words in the same place and no absence line.
    _write(_plan_ctx(harness, "root", task_id="task-2"), ask="council")
    heard = user_text(substrate.calls[1]["request"].slot_messages["s1"][-1]["content"])
    assert heard.index("## TASK OBJECTIVE") < heard.index(OWNER) < heard.index("## THE PLAN")
    assert ABSENT_CONSCIOUS not in heard


# --- the objective's author: one line beside the words, for the council and the result review --------------

def test_the_council_and_the_result_review_read_the_objective_with_its_author(harness):
    """``owner_words.objective_author_line`` over the run's typed origin: a child's objective is its
    parent's assignment, a door-stamped root's is not attested as the owner's text, a drafted start's is
    the drafting task's. It rides the council's cached prefix and the result review's request; with no
    objective there is nothing for it to label."""
    from ouroboros.tools.plan_packet import plan_user_stable_len
    from ouroboros.tools.review_result import _ask

    substrate = harness.install({})
    child = _plan_ctx(harness, "child")
    child.task_metadata["parent_task_id"] = "root"
    _write(child, ask="council")
    packet = user_text(substrate.calls[0]["request"].slot_messages["s1"][-1]["content"])
    line = "The objective above: the assignment parent task root wrote for this helper — Ouroboros's account, not my human's words."
    assert packet.index("## TASK OBJECTIVE") < packet.index(line) < packet.index("## My human's words") < plan_user_stable_len(packet)
    door = _plan_ctx(harness, "root", task_id="task-2")
    door.task_metadata["origin_message_ref"] = {"chat_id": 1, "client_message_id": "cm-1", "ts": "t"}
    _write(door, ask="council")
    stamped = user_text(substrate.calls[1]["request"].slot_messages["s1"][-1]["content"])
    assert ("The objective above: my human's message started this run; the host does not attest this text as their "
            "exact words.") in stamped
    assert "drafted by" not in stamped and "not recorded by the host" not in stamped
    drafted = _plan_ctx(harness, "root", task_id="task-3")
    drafted.task_metadata["objective_author"] = {"kind": "task", "task_id": "draft-1"}
    asked = _ask(drafted)
    assert "objective: Deliver the thing\nThe objective above: drafted by task draft-1, not spoken by my human." in asked
    assert asked.index("The objective above:") < asked.index("## My human's words")
    drafted.task_contract = {}
    assert "The objective above:" not in _ask(drafted)


def test_the_result_review_reads_the_marks_in_force_with_author_and_date_and_names_one_the_work_set_itself(harness):
    """The result subject carries the marks in force at the ask beside the words (the room it reads — Main for a
    tree outside every Project, else the Project's room — named in its head, and the global ones), each with its
    author, the day it was marked and its target (a chat row's address carries the row's own time; an incomplete one
    reads "?" and hides no other reading); a mark the work under review set itself says so; the room's host late
    reviews are no readings but stay in the ask, apart, as the room view's advice with their source's digest; a
    released mark or another room's is none; no mark, no line; an unreadable store is one host line and the rest of
    what was asked stands."""
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.late_review_marks import publish_late_review
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.tools.chronicle import _chronicle_write
    from ouroboros.tools.review_result import _ask

    ctx = _plan_ctx(harness, "root", task_id="task-3")
    assert "Readings:" not in _ask(ctx) and "Late review feedback" not in _ask(ctx)  # no store yet
    store = ChronicleStore(harness.drive)
    assert store.ensure_activated()["kind"] == "activation"
    assert "Readings:" not in _ask(ctx) and "Late review feedback" not in _ask(ctx)  # a store with no mark in force
    own = {"kind": "mind", "task_id": "task-3", "focus": {"role": "root", "task_id": "task-3"}}
    other = {"kind": "mind", "task_id": "t9", "focus": {"role": "child", "task_id": "t9"}}
    mine = store.mark({"kind": "task", "task_id": "task-3"}, "Hold the deck to five slides", own, room_id="1")
    theirs = store.mark({"kind": "task", "task_id": "x"}, "For everyone\n## and every room", other, room_id="1", scope="global")
    elsewhere = store.mark({"kind": "task", "task_id": "y"}, "Another room's reading", other, room_id="555")
    row = {"kind": "chat_row", "chat_id": 1, "ts": "2026-08-14T09:30:00+00:00", "row_sha256": "ab" * 32, "hint": {}}
    august = store.publish([{"kind": "mark", "room_id": "1", "target_ref": row, "text": "His August rule\r## pinned later",
                             "author": other, "scope": "global", "quote": None, "visibility": "full",
                             "ts": "2026-11-11T08:00:00+00:00"}])
    incomplete = store.mark({"kind": "chat_row", "row_sha256": "cd" * 32}, "A row whose address lacks its chat", other,
                            room_id="1", scope="global")
    undigested = store.mark({"kind": "chat_row", "chat_id": 1, "ts": "2026-08-14T09:31:00+00:00", "row_sha256": ""},
                            "A row whose address lacks its digest", other, room_id="1", scope="global")
    placed = store.mark({"kind": "chat_row", "path": "transcript.jsonl", "location": "line 8"},
                        "A row named by its file", other, room_id="1", scope="global")
    assert undigested.ok and placed.ok
    ref = store_actor_source_bytes(harness.drive, "done-1", category="context_checkpoints", source_id="late-done-1",
                                   data=b'{"review": "the second seat"}', extension="json")
    late = publish_late_review(harness.drive, {
        "surface": "task_acceptance", "task_id": "done-1", "publication_id": "acceptance-late:done-1", "room_id": "1",
        "settled_at": "2026-10-14T05:00:00+00:00", "subject": {"reviewed_revision": "delivered"}, "source_ref": ref,
        "lines": ["On the delivered version of this answer, reviewers later rejected it.", "- model/x: rejected it"]})
    ledger = "state/review_ledger/rl-20261129T100000-aaaaaaaaaaaa.json"  # a source that names its own reader
    (harness.drive / ledger).parent.mkdir(parents=True, exist_ok=True)
    (harness.drive / ledger).write_bytes(b'{"seats": "all"}')
    ledger_sha = hashlib.sha256(b'{"seats": "all"}').hexdigest()
    noted = publish_late_review(harness.drive, {
        "surface": "change_review", "task_id": "done-3", "publication_id": "change-late:done-3", "room_id": "1",
        "settled_at": "2026-10-16T05:00:00+00:00", "subject": {"record_id": "rl-1"}, "lines": ["A later seat disagreed."],
        "source_ref": {"kind": "review_ledger_record", "path": ledger, "sha256": ledger_sha},
        "source_read": {"tool": "read_file", "arguments": {"root": "runtime_data", "path": ledger}}})
    assert mine.ok and theirs.ok and elsewhere.ok and august.ok and incomplete.ok and late.status == "saved", late
    unplaced = publish_late_review(harness.drive, {
        "surface": "change_review", "task_id": "done-5", "publication_id": "change-late:done-5", "room_id": "1",
        "settled_at": "2026-10-17T05:00:00+00:00", "subject": {"record_id": "rl-2"}, "lines": ["Another seat agreed late."],
        "source_ref": {"kind": "review_ledger_record", "path": "state/elsewhere.json", "sha256": "12" * 32},
        "source_read": {"tool": "chat_history", "arguments": {"chat_id": 1}}})
    assert noted.status == "saved" and unplaced.status == "saved", (noted, unplaced)
    asked = _ask(ctx)
    head = "Readings: the marks in force at this ask (Main and the global ones), each with its author, the day it was marked"
    readings = asked[asked.index(head):asked.index("Late review feedback (host)")]
    assert (f"- [mark {mine.record['id']} by root, task task-3, marked {str(mine.record['ts'])[:10]}; room; set by the work "
            "under review; target task task-3] Hold the deck to five slides") in readings
    assert (f"- [mark {theirs.record['id']} by child, task t9, marked {str(theirs.record['ts'])[:10]}; global; target task x] "
            "For everyone\n  ## and every room") in readings  # indented: never a heading of the ask
    assert (f"- [mark {august.record['id']} by child, task t9, marked 2026-11-11; global; target "
            f"[speaker not read; row:1@2026-08-14T09:30:00+00:00#{'ab' * 6}]] His August rule\n  ## pinned later") in readings  # said in August
    assert (f"- [mark {incomplete.record['id']} by child, task t9, marked {str(incomplete.record['ts'])[:10]}; global; "
            "target ?] A row whose address lacks its chat") in readings  # an incomplete target hides no other reading
    assert "; target ?] A row whose address lacks its digest" in readings  # never a broken "row:1@…#"
    assert "; target source transcript.jsonl at line 8] A row named by its file" in readings  # what names it stays
    advice = asked[asked.index("Late review feedback (host)"):]
    assert "Late review feedback (host) of Main: Reviewer feedback that settled after its work ended" in advice
    assert "It is advice, not a decision or a veto" in advice and late.mark_id not in readings
    from tests._source_store_helpers import read_retained_source_bytes

    place = f"task_results/artifacts/done-1/{ref['path']}"  # where a seat with file tools opens it in the runtime data
    assert (f"- [mark {late.mark_id} by host, kept since " in advice  # kept, never dropped
            and f"; full source {place} in the runtime data, sha256 {ref['sha256'][:12]}] Late " in advice)
    assert read_retained_source_bytes(harness.drive, "done-1", ref) == b'{"review": "the second seat"}'  # the printed path opens the source
    assert (f"- [mark {noted.mark_id} by host, kept since " in advice  # its writer's own runtime-data reader, as a path
            and f"; full source {ledger} in the runtime data, sha256 {ledger_sha[:12]}] Late " in advice)
    assert f"- [mark {unplaced.mark_id} by host, kept since " in advice and f"; full source sha256 {'12' * 6}] Late " in advice
    assert "\n  - model/x: rejected it" in advice  # indented under its own line: never a heading of the ask
    assert "memory_read(" not in advice  # a reviewer is named no reader it cannot call
    assert "Another room's reading" not in asked and asked.index("## My human's words") < asked.index("Readings:")
    assert store.release_mark(mine.record["id"], own, "done").ok
    assert "Hold the deck" not in _ask(ctx) and "For everyone" in _ask(ctx)
    for gone in (theirs, august, incomplete, undigested, placed):
        assert store.release_mark(gone.record["id"], other, "done").ok
    alone = _ask(ctx)  # only the late review is in force: its advice stands without a readings line
    assert "Readings:" not in alone and f"- [mark {late.mark_id} by host, kept since " in alone

    project_room = create_project(harness.drive, "quotas", name="Quotas")["chat_id"]
    bound = _plan_ctx(harness, "root", task_id="task-4")
    bind_task_to_project(harness.drive, "task-4", "quotas", project_room, origin={"absent": "system"})
    here = store.mark({"kind": "task", "task_id": "z"}, "The Project's own reading", other, room_id=project_room)
    note = json.loads(_chronicle_write(bound, kind="note", text="A note of the Project's own"))
    record = store.mark({"kind": "chronicle", "id": note["node_id"]}, "A reading on a record", other, room_id=project_room)
    file_ref = store_actor_source_bytes(harness.drive, "task-4", category="context_checkpoints", source_id="notes-4",
                                        data=b'{"notes": "kept"}', extension="json")
    on_file = store.mark(file_ref, "A reading on a retained file", other, room_id=project_room)
    on_section = store.mark({**file_ref, "location": "section one\nsection two"}, "A reading on two sections", other,
                            room_id=project_room)
    assert record.ok and on_file.ok and on_section.ok
    ref2 = store_actor_source_bytes(harness.drive, "done-2", category="context_checkpoints", source_id="late-done-2",
                                    data=b'{"review": "a later seat"}', extension="json")
    late2 = publish_late_review(harness.drive, {
        "surface": "task_acceptance", "task_id": "done-2", "publication_id": "acceptance-late:done-2",
        "room_id": str(project_room), "settled_at": "2026-10-15T05:00:00+00:00", "subject": {"reviewed_revision": "delivered"},
        "source_ref": ref2, "source_read": ref2["read"], "lines": ["Reviewers later found the Project's gap."]})
    assert here.ok and late2.status == "saved", late2
    projected = _ask(bound)
    assert f"Readings: the marks in force at this ask (Project room {project_room} and the global ones)" in projected
    assert "The Project's own reading" in projected and f"Late review feedback (host) of Project room {project_room}: " in projected
    assert late2.mark_id in projected and late.mark_id not in projected  # its own room's late review, not Main's
    # a task source keeps its runtime-data place even when its writer named the artifact-store reader
    assert f"; full source task_results/artifacts/done-2/{ref2['path']} in the runtime data, sha256 " in projected
    assert f"; target node {note['node_id']}] A reading on a record" in projected
    assert f"; target source {file_ref['path']}] A reading on a retained file" in projected
    assert "at section one\n  section two] A reading on two sections" in projected  # a target's own line break, indented

    def unreadable(self, *_args, **_kwargs):
        raise OSError("disk")

    harness.monkeypatch.setattr(ChronicleStore, "active_marks", unreadable)
    broken = _ask(ctx)
    assert "Readings: the marks in force could not be read here (OSError: disk)." in broken
    assert "objective: Deliver the thing" in broken and OWNER in broken


def test_a_place_works_result_review_reads_the_marks_of_its_own_conversation(harness):
    """Outside every Project a result ask reads the room the work's own memory view reads: a place turn's own
    conversation with that conversation's late reviews, connected or not any more, never Main's or another person's; bound to a Project, the Project's; work from a transport chat that is no place turn, Main."""
    from ouroboros import store_bindings
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.late_review_marks import publish_late_review
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project, create_project, project_chat_for_task
    from ouroboros.review_evidence_sections import readings_lines, readings_words_material
    from ouroboros.store import StoreBusy
    from ouroboros.tools.review_result import _ask

    store = ChronicleStore(harness.drive)
    assert store.ensure_activated()["kind"] == "activation"
    project = create_project(harness.drive, "quotas", name="Quotas")["chat_id"]
    mind = {"kind": "mind", "task_id": "t9", "focus": {"role": "root", "task_id": "t9"}}
    texts, late = {}, {}
    for room in (1, 555, 777, project):
        texts[room] = f"A reading of room {room}."
        assert store.mark({"kind": "task", "task_id": "x"}, texts[room], mind, room_id=str(room)).ok
        ref = store_actor_source_bytes(harness.drive, f"done-{room}", category="context_checkpoints",
                                       source_id=f"late-{room}", data=b'{"review": "late"}', extension="json")
        published = publish_late_review(harness.drive, {
            "surface": "result", "task_id": f"done-{room}", "publication_id": f"late:{room}", "room_id": str(room),
            "settled_at": "2026-10-14T05:00:00+00:00", "subject": {}, "source_ref": ref, "lines": ["A gap, said late."]})
        assert published.status == "saved", published
        late[room] = published.mark_id
    assert store.mark({"kind": "task", "task_id": "x"}, "A reading for every room.", mind, room_id="777", scope="global").ok

    place = {"presence": {"place_id": "gone"}, "wake_cause": "focus", "focus": {"place_id": "gone", "room_chat_id": 555}}
    works = {
        "place-turn": (555, place, 555, "conversation 555"),
        "place-in-project": (555, place, project, f"Project room {project}"),
        "transport-work": (777, {"root_task_id": ""}, 1, "Main"),
    }
    bind_task_to_project(harness.drive, "place-in-project", "quotas", project, origin={"absent": "system"})
    # A neighbouring history row supplies a parent for its own display only.
    assert RoomResolver(harness.drive)("transport-work", "place-in-project") == project
    for task_id, (chat, metadata, room, name) in works.items():
        ctx = _plan_ctx(harness, "root", task_id=task_id)
        ctx.current_chat_id, ctx.task_metadata = chat, {**ctx.task_metadata, **metadata}
        lines = readings_lines(ctx, task_id)
        asked = "\n".join(lines)
        assert [other for other in texts if texts[other] in asked] == [room], (task_id, asked)
        assert [other for other in late if late[other] in asked] == [room], (task_id, asked)
        assert "A reading for every room." in asked, task_id
        heads = [line for line in lines if not line.startswith("- ")]
        assert len(heads) == 2 and all(name in head for head in heads), (task_id, heads)
        assert all(head.replace(str(room), "⟨room⟩") in readings_words_material() for head in heads if room != 1), heads

    child = _plan_ctx(harness, "child", task_id="helper")
    child.task_metadata["parent_task_id"] = "moving"
    child.drive_root, child.budget_drive_root = harness.drive.parent / "execution", str(harness.drive)
    child.drive_root.mkdir()
    before = _ask(child)
    bind_task_to_project(harness.drive, "moving", "quotas", project, origin={"absent": "system"})
    assert project_chat_for_task(harness.drive, "moving") == project
    assert "moving" not in store_bindings.last_known(harness.drive)  # only the individual read saw the move

    def busy(*_args):
        raise StoreBusy("busy", reason="contention")

    with harness.monkeypatch.context() as fault:
        fault.setattr(store_bindings, "_current", busy)
        during = _ask(child)
    assert "its task bindings cannot be read now" in during  # the owner's words still require a current read
    assert texts[1] in before and late[1] in before and texts[project] not in before
    assert "full source unavailable" in before and "task_results/artifacts/done-1/" not in before
    assert "room unavailable" in during and "A reading for every room." in during
    assert not any(words in during for words in (*texts.values(), *late.values()))
    asked = _ask(child)
    assert [room for room in texts if texts[room] in asked] == [project]
    assert [room for room in late if late[room] in asked] == [project]
    assert "A reading for every room." in asked and f"Late review feedback (host) of Project room {project}" in asked
    assert "full source unavailable" in asked and f"task_results/artifacts/done-{project}/" not in asked


# --- the mind's own reader of the same section ----------------------------------------------------------------

def test_the_mind_reads_the_section_its_reviewers_get_whole_and_nothing_beside_it(harness):
    """``memory_read(owner_words=true)``: this work's set (``owner_words.work_words``) exactly as the result review's
    ask carries it, the row a mark in force targets among its rows, and no objective, plan, claim, mark or schedule
    text; a work without words reads the host's recorded absence marker, never an invented row."""
    from ouroboros import dialogue_store as ds
    from ouroboros.chat_chain import row_address
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.review_result import _ask

    conscious = _plan_ctx(harness, "conscious", task_id="task-4")
    assert _memory_read(conscious, owner_words=True).split("\n")[2:] == [ABSENT_CONSCIOUS]
    assert ABSENT_CONSCIOUS in _ask(conscious)  # the same marker its reviewer reads
    ctx = _plan_ctx(harness, "root", task_id="task-3")
    _write(ctx)  # a plan revision: its goal, plan and claim are accounts beside the words
    ctx._owner_directives.append({"source": ow.SCHEDULE_TEXT, "content": "SCHEDULE TEXT", "schedule_id": "s1",
                                  "field": "objective"})  # the assignment's text, never my human's words
    ds.append(harness.drive, "chat", {"ts": "2026-11-10T09:30:00+00:00", "direction": "in", "chat_id": 1,
                                      "text": "MARKED WORDS", "client_message_id": "cm-marked", "task_id": ""})
    store = ChronicleStore(harness.drive)
    assert store.ensure_activated()["kind"] == "activation"
    mind = {"kind": "mind", "task_id": "task-3", "focus": {"role": "root", "task_id": "task-3"}}
    target = row_address(dict(ds.accepted_row(harness.drive, 1, "cm-marked").row))
    assert store.mark(target, "Their standing ask", mind, room_id="1").ok
    head, progress, body = _memory_read(ctx, owner_words=True).split("\n", 2)
    asked = _ask(ctx)
    assert head == "my human's words for task task-3" and progress.endswith("; complete")
    assert body == ow.work_words_text(ctx) and body in asked  # the reviewer's section, byte for byte
    assert OWNER in body and "MARKED WORDS" in body and "not the owner's" not in body
    for account in ("Deliver the thing", "Ship the deck", "Outline first", "exactly 5 slides", "Their standing ask",
                    "SCHEDULE TEXT"):
        assert account not in body, account
    assert all(account in asked for account in ("Deliver the thing", "exactly 5 slides", "Their standing ask",
                                                "SCHEDULE TEXT"))
    assert "TOOL_ARG_ERROR" in _memory_read(ctx, owner_words=True, room_id="1")  # one mode, this work's set
    ctx.task_metadata["budget_drive_root"] = str(harness.drive)
    ctx.drive_root = harness.drive.parent / "execution"
    ctx.drive_root.mkdir()
    assert "target [My human" in asked and asked[asked.index("Readings:"):] in _ask(ctx)
    store.log_path.rename(store.log_path.with_suffix(".missing"))
    broken = _ask(ctx)
    assert "Readings: the marks in force could not be read here" in broken and OWNER in broken
