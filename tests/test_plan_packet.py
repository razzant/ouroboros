"""The delivery builder of a plan ask (``ouroboros/tools/plan_packet.py``): what one
participant receives, in the stated order, and what it is never given."""
from __future__ import annotations

import pytest

from ouroboros.tools import plan_packet

REVISION = {"n": 2, "ts": "2026-10-15T02:00:00+00:00", "goal": "Ship the deck", "plan": "outline\nthen the story",
            "done_when": [{"id": "c1", "claim": "a five-slide story", "support": "read it"}], "affected_paths": [], "body": False}
PREVIOUS = {"n": 1, "ts": "2026-10-15T01:00:00+00:00", "goal": "Ship the deck", "plan": "outline",
            "done_when": [{"id": "c1", "claim": "five slides", "support": "count"}], "affected_paths": ["deck.md"], "body": False}


def test_stable_prompt_carries_the_delivered_checklist_and_contract_and_no_pack_for_a_non_body_plan():
    prompt = plan_packet.build_stable_prompt(checklist_section="## Plan Review Checklist\n\nROW ONE", body=False)
    assert "ROW ONE" in prompt and "## Reply contract" in prompt and '"withdrawn"' in prompt
    assert "weighs an INTENTION" in prompt and "nobody votes" in prompt
    assert "BIBLE" not in prompt and "navigation map" not in prompt and "ARCHITECTURE" not in prompt
    missing = plan_packet.build_stable_prompt(checklist_section="", body=False)
    assert "OMISSION NOTE: Plan Review Checklist section not supplied" in missing


def test_the_stable_prompt_scopes_standing_objections_to_plan_revisions_and_tells_a_reading_how_to_answer():
    """One text for every ask of a task (the cached part): an objection stands only as a reply to a stored
    revision, and a reading answers in prose; the reading's own words ride after the plan marker. No mode line:
    an objection never holds the author's final answer."""
    prompt = plan_packet.build_stable_prompt(checklist_section="x", body=False)
    assert "You are one independent participant of the council that weighs an INTENTION before the work starts" in prompt
    assert "Before any plan exists, Ouroboros may ask how you read the request." in prompt
    assert "holds the author's final answer" not in prompt and "Review enforcement" not in prompt
    assert ("Only replies to a stored plan revision update standing objections. A reading before any plan neither\n"
            "raises nor withdraws them: put that reading in the JSON object's prose field") in prompt
    assert "No plan yet" not in prompt and plan_packet.PLAN_REPLY_CONTRACT.startswith("Return ONE JSON object")


def test_a_body_plan_carries_the_pack_inline_or_as_mandatory_reads_and_refuses_without_it():
    inline = plan_packet.build_stable_prompt(checklist_section="x", body=True,
                                             bible_text="BIBLE BODY", architecture_text="ARCH BODY", design_nav_map="## DESIGN map")
    assert "## BIBLE.md (constitution" in inline and "BIBLE BODY" in inline and "ARCH BODY" in inline and "## DESIGN map" in inline
    assert "has no repository tools" in inline
    retrieving = plan_packet.build_stable_prompt(checklist_section="x", body=True,
                                                 bible_text="BIBLE BODY", architecture_text="ARCH BODY",
                                                 bible_locator="/repo/BIBLE.md", architecture_locator="/repo/docs/ARCHITECTURE.md",
                                                 governance_by_retrieval=True, design_nav_map="## DESIGN map")
    assert "MANDATORY FULL READS" in retrieving and "/repo/BIBLE.md" in retrieving and "BIBLE BODY" not in retrieving
    assert "Architecture chapters" not in retrieving  # a single-file book has no chapter list to name
    chaptered = plan_packet.build_stable_prompt(checklist_section="x", body=True, bible_text="B", architecture_text="A",
                                                architecture_chapter_locators=("/repo/docs/architecture/01-a.md",
                                                                               "/repo/docs/architecture/02-b.md"),
                                                governance_by_retrieval=True)
    assert "whose text is its entrypoint plus every chapter listed below" in chaptered
    assert "- `/repo/docs/architecture/01-a.md`\n- `/repo/docs/architecture/02-b.md`\n" in chaptered
    assert "Read relevant original DESIGN sections" in retrieving
    with pytest.raises(plan_packet.PlanPacketError):
        plan_packet.build_stable_prompt(checklist_section="x", body=True, bible_text="", architecture_text="ARCH")
    with pytest.raises(plan_packet.PlanPacketError):
        plan_packet.build_stable_prompt(checklist_section="x", body=True, bible_text="B", architecture_text=None)


def _content(**over):
    fields = dict(objective="Deliver the thing", owner_words="## OWNER WORDS\n\nmake it good", dialogue_section="## OWN ROOM DIALOGUE\n\nrows\n",
                  revision=REVISION, delta=None, cross_talk="", own_objections=[], message="First look.", evidence_section="(nothing attached)\n",
                  first_time=True, snapshot_section="## OWN ROOM SNAPSHOT (this ask)\n\nlocator `chat:1@aaa` · captured T1\n")
    fields.update(over)
    return plan_packet.participant_layout(**fields)[0]


def test_the_cache_stable_prefix_is_byte_identical_across_asks_while_the_plan_and_council_change():
    """The cache boundary must be real: the objective, the owner's words and the room's conversation are
    byte-identical between a first ask and a later one even though the revision, its delta, the
    council's talk, the participant's own objections and the room's snapshot facts (a new capture's
    locator and time) all differ (they do on every later ask)."""
    first = _content()
    later = _content(revision={**REVISION, "n": 2, "plan": "a different approach"}, first_time=False,
                     delta={"first": False, "from": 1, "to": 2, "plan_changed": True, "plan_diff": ["-old", "+new"]},
                     cross_talk="### Ask a1\nOuroboros asked: look\n- s2 answered:\n  fine\n",
                     own_objections=[{"id": "o1", "text": "the bar", "raised_in": "a1", "revision": 1}], message="Second look.",
                     snapshot_section="## OWN ROOM SNAPSHOT (this ask)\n\nlocator `chat:1@bbb` · captured T2\n")
    a, b = plan_packet.plan_user_stable_len(first), plan_packet.plan_user_stable_len(later)
    assert a > 0 and first[:a] == later[:b], "the cached prefix must not depend on the plan or the council's talk"
    assert "make it good" in first[:a] and "rows" in first[:a]
    assert first != later and "a different approach" in later[b:] and "a different approach" not in first
    assert "chat:1@aaa" in first[a:] and "chat:1@bbb" in later[b:] and "chat:1@" not in first[:a]


def test_first_time_content_is_whole_and_ordered():
    content = _content()
    order = ["## TASK OBJECTIVE", "## OWNER WORDS", "## OWN ROOM DIALOGUE", "## THE PLAN", "### Goal", "### done_when",
             "### affected_paths", "### Plan", "## OWN ROOM SNAPSHOT", "## THE COUNCIL SO FAR", "## YOUR OPEN OBJECTIONS",
             "## WHAT OUROBOROS ASKS YOU NOW", "## ATTACHED EVIDENCE"]
    positions = [content.index(marker) for marker in order]
    assert positions == sorted(positions)
    assert "You see this plan for the first time" in content and "a five-slide story" in content and "then the story" in content
    assert "You have no open objection" in content and "First look." in content
    assert plan_packet.plan_user_stable_len(content) == content.index("## THE PLAN")


def _council(content):
    return content[content.index("## THE COUNCIL SO FAR"):content.index("## YOUR OPEN OBJECTIONS")]


def test_a_first_ask_shows_no_answer_and_a_later_one_shows_peers_earlier_answers_never_ones_own():
    """What a participant is told about the council, exercised rather than pinned by wording: on a first ask no
    answer is in front of it; on a later one its peers' answers to the earlier ask are, and its own words never."""
    later = {"first_time": False, "delta": {"first": False, "from": 1, "to": 2}}
    asks = [{"ask_id": "a1", "revision": 1, "ts": "t", "message": "look", "participants": [
        {"seat_id": "s1", "model": "m/a", "status": "answered", "reply": {"prose": "S1 WORDS", "objections": [], "withdrawn": []}},
        {"seat_id": "s2", "model": "m/b", "status": "answered", "reply": {"prose": "S2 WORDS", "objections": [], "withdrawn": []}}]}]
    first = _council(_content(cross_talk=plan_packet.render_cross_talk([], seat_id="s1")))
    one = _council(_content(cross_talk=plan_packet.render_cross_talk(asks, seat_id="s1"), **later))
    two = _council(_content(cross_talk=plan_packet.render_cross_talk(asks, seat_id="s2"), **later))
    assert "WORDS" not in first and "### Ask" not in first
    assert "### Ask a1" in one and "S2 WORDS" in one and "S1 WORDS" not in one
    assert "### Ask a1" in two and "S1 WORDS" in two and "S2 WORDS" not in two


def test_the_layout_names_where_it_put_the_room_even_when_the_objective_and_plan_quote_it():
    """``participant_layout``'s seams are the offsets this assembly gave the room's conversation and the section
    after the plan; an objective and a plan quoting those very sections leave both seams where the room is."""
    dialogue = "## OWN ROOM DIALOGUE\n\nrows\n"
    snapshot = "## OWN ROOM SNAPSHOT (this ask)\n\nlocator `chat:1@aaa` · captured T1\n"
    fields = dict(objective="OBJ:" + dialogue + snapshot, owner_words="", dialogue_section=dialogue,
                  revision={**REVISION, "plan": "PLAN:" + dialogue + snapshot + "PLAN-END"}, delta=None, cross_talk="",
                  own_objections=[], message="look", evidence_section="(nothing attached)\n", first_time=True,
                  snapshot_section=snapshot)
    text, (start, end) = plan_packet.participant_layout(**fields)
    assert text.count(dialogue) == 3
    assert text.index("OBJ:") < start < text.index("## THE PLAN") < text.index("PLAN-END") < end
    assert text.startswith(dialogue + "\n## THE PLAN\n\n", start) and text.startswith(snapshot + "\n## THE COUNCIL SO FAR", end)


def test_later_content_carries_the_delta_cross_talk_and_own_objections_first():
    from ouroboros.plan_record import revision_delta

    asks = [{"ask_id": "a1", "revision": 1, "ts": "t", "message": "look", "participants": [
        {"seat_id": "s1", "model": "m/a", "status": "answered", "reply": {"prose": "mine", "objections": [{"id": "o1", "text": "low bar"}], "withdrawn": []}},
        {"seat_id": "s2", "model": "m/b", "status": "answered", "reply": {"prose": "Peer says fine.", "objections": [], "withdrawn": [{"id": "z", "why": "w"}]}},
        {"seat_id": "s3", "model": "m/c", "status": "failed", "error": "transport died"},
        {"seat_id": "s4", "model": "m/d", "status": "not_dispatched", "not_dispatched_reason": "health_skip"},
    ]}]
    cross = plan_packet.render_cross_talk(asks, seat_id="s1")
    assert "### Ask a1" in cross and "Ouroboros asked: look" in cross
    assert "s2 (model not reported; saved label m/b) answered:" in cross and "Peer says fine." in cross and "withdrew z: w" in cross
    assert "s3 (saved label m/c): failed — transport died" in cross and "s4 (saved label m/d): not_dispatched — health_skip" in cross
    assert "mine" not in cross  # a participant's own replies are not repeated to it
    assert plan_packet.render_cross_talk([], seat_id="s1") == ""
    own = [{"id": "o1", "text": "low bar", "raised_in": "a1", "revision": 1, "not_adjudicated": True}]
    content = _content(delta=revision_delta(PREVIOUS, REVISION), cross_talk=cross, own_objections=own, first_time=False,
                       message="I raised the bar; is o1 answered?")
    assert "Changes since revision 1" in content and "done_when reworded: c1: «five slides» → «a five-slide story»" in content
    assert "affected path removed: deck.md" in content and "```diff" in content and "+then the story" in content
    assert "The current text follows whole." in content and "a five-slide story" in content
    assert "- o1 (raised in ask a1 about revision 1) (flagged: not adjudicated in your last reply): low bar" in content
    assert content.index("## THE COUNCIL SO FAR") < content.index("## YOUR OPEN OBJECTIONS") < content.index("I raised the bar")
    quiet = _content(delta={"first": False, "from": 1, "to": 2}, first_time=False)
    assert "nothing in the recorded fields changed" in quiet and "Nothing was said since your last answer." in quiet


def test_evidence_section_names_every_absence():
    manifest = {"declared": ["notes.md", "https://x"], "attached": [{"locator": "notes.md", "kind": "path", "sha256": "abc", "bytes": 5,
                                                                     "attached_bytes": 5, "text": "hello", "secrets_redacted": True}],
                "omissions": [{"locator": "https://x", "reason": "url_not_fetched"}]}
    rendered = plan_packet.render_evidence(manifest)
    assert "----- BEGIN notes.md -----\nhello\n----- END notes.md -----" in rendered and "secrets_redacted=true" in rendered
    assert "| https://x | url_not_fetched |" in rendered
    assert plan_packet.render_evidence({"declared": [], "attached": [], "omissions": []}) == "(nothing attached)\n"
    assert plan_packet.plan_user_stable_len("no marker here") == 0


def test_each_attachment_says_whose_words_it_carries_by_its_kind():
    manifest = {"declared": ["task:t-7::lines=1-3", "chat:1@abc", "notes.md"], "omissions": [], "attached": [
        {"locator": "task:t-7::lines=1-3", "kind": "task", "sha256": "a", "bytes": 3, "attached_bytes": 3, "text": "res"},
        {"locator": "chat:1@abc", "kind": "chat", "sha256": "b", "bytes": 3, "attached_bytes": 3, "text": "row"},
        {"locator": "notes.md", "kind": "path", "sha256": "c", "bytes": 3, "attached_bytes": 3, "text": "txt"}]}
    rendered = plan_packet.render_evidence(manifest)
    assert "Carries: the result of Ouroboros's task t-7 with host facts about it.\n----- BEGIN task:t-7::lines=1-3 -----" in rendered
    assert "Carries: room rows, each signed with its author.\n----- BEGIN chat:1@abc -----" in rendered
    assert "Carries: file content; its author is not attested by the host.\n----- BEGIN notes.md -----" in rendered
    assert "my human" not in rendered  # no attachment is labelled as the owner's words
    assert "Carries:" not in plan_packet.render_evidence({"declared": ["https://x"], "attached": [],
                                                          "omissions": [{"locator": "https://x", "reason": "url_not_fetched"}]})


def test_a_reading_carries_no_plan_and_keeps_the_cached_prefix_of_the_plan_asks():
    author = "drafted by task root-0, not spoken by my human"
    reading = _content(revision=None, objective_author=author)
    planned = _content(objective_author=author)
    a, b = plan_packet.plan_user_stable_len(reading), plan_packet.plan_user_stable_len(planned)
    assert a > 0 and reading[:a] == planned[:b] and f"The objective above: {author}." in reading[:a]
    assert reading[a:].startswith("## THE PLAN\n\nNo plan yet: Ouroboros asks how you read the request before it writes one.")
    for absent in ("### Goal", "### done_when", "Revision ", "on this plan"):
        assert absent not in reading, absent
    assert "No plan yet" not in planned and "You see this plan for the first time" in planned[b:]


def test_the_plan_surface_session_schema_is_the_reply_contract_and_can_carry_an_objection():
    """The retrieving-session route of a plan ask returns the SAME reply contract an API seat
    returns: prose plus typed objections and withdrawals — never a findings array or a
    verdict. The generic review surfaces keep their generic schema."""
    from ouroboros.plan_record import parse_reply
    from ouroboros.review_execution import review_session_output_schema

    schema = review_session_output_schema("plan_review")
    assert schema is plan_packet.PLAN_REPLY_SESSION_OUTPUT_SCHEMA
    props = schema["properties"]
    # Strict providers require every key: the optional lists are required-but-nullable, nested objects closed.
    assert set(props) == {"prose", "objections", "withdrawn"} and schema["required"] == ["prose", "objections", "withdrawn"]
    assert props["objections"]["type"] == ["array", "null"] and props["withdrawn"]["type"] == ["array", "null"]
    assert set(props["objections"]["items"]["properties"]) == {"id", "text"} and props["objections"]["items"]["additionalProperties"] is False
    assert set(props["withdrawn"]["items"]["properties"]) == {"id", "why"} and props["withdrawn"]["items"]["additionalProperties"] is False
    null_reply, null_error = parse_reply('{"prose": "Nothing to object.", "objections": null, "withdrawn": null}')
    assert null_error == "" and null_reply["objections"] == [] and null_reply["withdrawn"] == []
    assert "findings" not in props and "verdict" not in props and "class" not in str(schema)
    reply, error = parse_reply('{"prose": "No.", "objections": [{"id": "o1", "text": "the bar is too low"}], "withdrawn": []}')
    assert error == "" and reply["objections"] == [{"id": "o1", "text": "the bar is too low"}]
    assert review_session_output_schema("triad") is not schema


def test_the_shipped_checklist_speaks_the_reply_contract_and_rides_the_stable_prompt():
    """The live ``## Plan Review Checklist`` is placed whole in every participant's stable prompt,
    so it must speak the organ's own vocabulary — objections a raiser withdraws, prose for the
    rest, nobody votes — and none of the retired engine's (findings array, classes, breaks,
    GREEN, the subtraction row)."""
    from ouroboros.tools.review_checklist import load_checklist_section

    section = load_checklist_section("Plan Review Checklist")
    assert section.startswith("## Plan Review Checklist") and len(section) > 500
    lowered = section.lower()
    for word in ("objection", "withdraw", "prose", "nobody votes", "done_when", "affected_paths"):
        assert word in lowered, word
    for retired in ("no_findings", "need_evidence", "breaks", "json array", "| 6 | subtraction |", "aggregate: green",
                    "review_disposition", "acceptance_claims"):
        assert retired not in lowered, retired
    prompt = plan_packet.build_stable_prompt(checklist_section=section, body=False)
    assert section in prompt and "## Reply contract" in prompt and '"withdrawn"' in prompt



def test_the_seat_line_follows_the_cache_stable_prefix_on_every_packet_seat(monkeypatch):
    """Each packet seat's send ends with its own seat AFTER the cache-stable prefix (which stays
    byte-identical across seats), and the recorded cache split is that same boundary."""
    from types import SimpleNamespace

    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools import review_synthesis
    from ouroboros.tools.plan_dialogue import dialogue_slot_inputs
    from tests._review_substrate_shared import user_text

    packet = _content()

    def slot(name):
        return SimpleNamespace(slot_id=name, model="same/model", role_hint="plan reviewer", use_local=False,
                               session_profile=name, route=ReviewRouteKind.API_CHAT, retrieves=False, native_retrieval=False)

    monkeypatch.setattr(review_synthesis, "per_slot_input_token_limits", lambda *a, **k: {"a": 200000, "b": 200000})
    delivery = dialogue_slot_inputs([slot("a"), slot("b")], system_prompt="stable part", user_content=packet,
                                    session_task=packet, manifest={}, slot_messages={}, native_mandatory_chars=len(packet),
                                    task_id="task-1", output_contract=plan_packet.PLAN_REPLY_CONTRACT)
    sent = {sid: user_text(delivery["slot_messages"][sid][-1]["content"]) for sid in ("a", "b")}
    boundary = plan_packet.plan_user_stable_len(packet)
    assert boundary > 0 and sent["a"][:boundary] == sent["b"][:boundary] == packet[:boundary]
    assert sent["a"].endswith("\n## YOUR PANEL SEAT\n\n`a`\n") and sent["b"].endswith("\n## YOUR PANEL SEAT\n\n`b`\n")
    assert sent["a"].index("## YOUR PANEL SEAT") > sent["a"].index("## THE PLAN")
    blocks = delivery["slot_messages"]["a"][-1]["content"]
    assert isinstance(blocks, list) and blocks[0]["text"] == packet[:boundary] and blocks[-1]["text"].endswith("`a`\n")
    assert delivery["request_policy"]["output_contract"] == plan_packet.PLAN_REPLY_CONTRACT


def _planned_work(root, *, answered=(), revisions=3, task="work", prose="one page"):
    """A recorded work: ``revisions`` texts of its plan and a council seat's answer about each of ``answered``."""
    from ouroboros import plan_record as pr
    from tests.test_plan_record import seed_result

    seed_result(root, task, {"task_id": task, "status": "running"})
    bar = [{"id": "c1", "claim": "the page opens", "support": "open it"}]
    texts = [dict(goal="ship", plan=prose, done_when=bar, affected_paths=["a.py"]),
             dict(goal="ship", plan=f"{prose}\nand a cache", done_when=bar, affected_paths=["a.py", "b.py"]),
             dict(goal="ship it all", plan=f"{prose}\nand a cache", done_when=[{**bar[0], "surface": "phone"}],
                  affected_paths=["a.py", "b.py"])]
    latest = None
    for n, fields in enumerate(texts[:revisions], start=1):
        record, latest, _created = pr.append_revision(root, task, pr.compose_revision(latest, **fields), body=False)
        if n in answered:
            pr.append_ask(root, task, {"ask_id": pr.next_ask_id(record), "ts": "t", "revision": n, "message": "look", "participants": [
                {"seat_id": "s1", "model": "m/a", "owner_marked": True, "status": "answered", "dispatched": True,
                 "reply": {"prose": "fine", "objections": [], "withdrawn": []}}]})


def _plan_of(root, task="work", **metadata):
    from types import SimpleNamespace

    from ouroboros.tools.plan_delivery import plan_of_work_section

    return plan_of_work_section(SimpleNamespace(task_id=task, drive_root=root, task_metadata=metadata))


@pytest.mark.parametrize("answered, revisions, said, later", [
    ((1,), 1, "The council answered about this text.", ()),
    ((), 1, "No council seat has answered about it.", ()),
    ((1,), 3, "last answered about revision 1. Its author has written 2 more since", ("path added: b.py", "+and a cache", "ship it all")),
    ((1, 2), 3, "last answered about revision 2. Its author has written 1 more since", ("surface: phone", "ship it all")),
])
def test_a_critic_of_the_change_reads_the_plan_the_council_last_answered_about(tmp_path, answered, revisions, said, later):
    """What the council read last stays whole beside what the author wrote afterwards, and nobody claims an answer it
    did not get."""
    _planned_work(tmp_path, answered=answered, revisions=revisions)
    text = _plan_of(tmp_path)
    assert said in text and "### Goal\n\nship\n" in text and "neither the owner's words nor law for the change" in text
    assert all(words in text for words in later)
    assert (f"Changes since revision {max(answered, default=0)}:" in text) is bool(later)


def test_a_part_of_a_planned_work_names_whose_plan_it_is_and_a_gap_is_said_without_failing_the_review(tmp_path, monkeypatch):
    from ouroboros import plan_record as pr

    _planned_work(tmp_path, answered=(1,), revisions=1)
    named = "It is the plan of work {}, which this one belongs to; the change may be one part of it."
    assert named.format("work") in _plan_of(tmp_path, "helper", root_task_id="work")
    _planned_work(tmp_path, answered=(1,), revisions=1, task="branch")  # a helper's own parent planned too
    assert named.format("branch") in _plan_of(tmp_path, "leaf", root_task_id="work", parent_task_id="branch")
    assert _plan_of(tmp_path, "other") == ""  # a work without a plan adds nothing
    ancestry = "supervisor.continuation_admission.continuation_ancestry"
    monkeypatch.setattr(ancestry, lambda _root, task, gaps=None, **_k: (task, "work"))
    assert "It is the plan of work work, an earlier one that this work continues" in _plan_of(tmp_path, "next")
    monkeypatch.setattr(ancestry, lambda _root, task, gaps=None, **_k: gaps.append(task) or (task,))
    assert "No plan was found; a work before next could not be read." in _plan_of(tmp_path, "next")
    monkeypatch.setattr(pr, "load_plan_record", lambda *_a: (_ for _ in ()).throw(OSError("disk")))
    assert "The plan record of work work could not be read: OSError: disk" in _plan_of(tmp_path)


def test_a_revision_whose_text_is_lost_says_so_beside_the_latest_text(tmp_path, monkeypatch):
    from ouroboros.tools import plan_delivery

    _planned_work(tmp_path, answered=(1,))
    monkeypatch.setattr(plan_delivery, "delivered_revision", lambda _root, _task, row: {
        **row, **({"plan": "", "plan_unavailable": "plan-1.json"} if row["n"] == 1 else {})})
    text = _plan_of(tmp_path)
    assert "(its text could not be read back: plan-1.json)" in text and "no longer inline" in text and "```diff" not in text
    assert "affected path added: b.py" in text and "The latest text, whole:" in text and "one page\nand a cache" in text
