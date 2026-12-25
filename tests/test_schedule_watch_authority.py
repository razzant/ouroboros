"""Watch edits must keep their own read authority and cannot spend a recorded choice again."""
from __future__ import annotations

import json

import pytest

from ouroboros.answer_facts import ANSWER_SUBMISSION, late_quiz_input
from ouroboros.loop_messages import _initialize_owner_directives
from ouroboros.owner_source import answer_submission_key
from ouroboros.schedule_contract import normalize_watch
from ouroboros.tools.followup import _manage_schedules
from supervisor import schedule_watch as watch
from tests._schedule_inputs import _owner_root
from tests import test_schedule_watch as scheduler, test_watch_reader as reader
from tests.test_schedule_watch import SPEC, _root, _set, rewrite, stored

# Request the scheduler and its sources by their normal fixture names.
q, feed, mcp_source = scheduler.q, scheduler.feed, reader.mcp_source


_LABEL = "Watch the test parcel once."
_DIRECT = "Check my test parcel again and tell me about the next update."


def _press(q, *, quiz="card-a", delivery="original"):
    ctx = _root(q)
    card = {"quiz_id": quiz, "state": "answered", "question": "Follow this parcel?",
            "answered_at": "2026-12-16T08:03:00Z", "options": [_LABEL], "answered_index": 0}
    ctx._owner_directives = [{**late_quiz_input({"task_id": "asker", "quiz_id": quiz}, card), "msg_id": delivery}]
    return ctx


def _living_press(q, *, submission="first", delivery="original"):
    ctx = _root(q)
    ctx._owner_directives = [{"source": "owner_press", "content": _LABEL, "msg_id": delivery,
                              ANSWER_SUBMISSION: answer_submission_key("living-card", submission),
                              "reply_to": {"card_id": "living-card", "form": False, "pressed_label": _LABEL}}]
    return ctx


def _presses(q, *cards):
    """One running root holding several answered cards with the same label, in arrival order."""
    ctx = _root(q)
    ctx._owner_directives = [
        {**late_quiz_input({"task_id": "asker", "quiz_id": quiz},
                           {"quiz_id": quiz, "state": "answered", "question": question,
                            "answered_at": "2026-12-16T08:03:00Z", "options": [_LABEL], "answered_index": 0}),
         "msg_id": f"mail-{quiz}", "chat_id": "1", "client_message_id": f"quiz_late_answer:asker:{quiz}"}
        for quiz, question in cards]
    return ctx


def _update(ctx, sid, **args):
    return _manage_schedules(ctx, "update", schedule_id=sid, reason="Check the requested change", **args)


@pytest.mark.parametrize("completed", [False, True], ids=["widen", "rearm"])
def test_same_quiz_through_another_delivery_cannot_make_a_one_run_watch_unlimited(q, feed, completed):
    assert _set(_press(q), owner_words=_LABEL).startswith("FOLLOWUP_SCHEDULED")
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    sid = row["id"]
    if completed:
        def exhaust(row):
            row["watch_state"].update(runs=1, seq=3, last_triggered_at="2026-12-16T08:05:00Z")
            watch.finish_exhausted(row)

        rewrite(q, exhaust, sid)
    before = stored(q, sid)
    replay = json.loads(_update(_press(q, delivery="forwarded-copy"), sid, watch={"max_runs": 0}, owner_words=_LABEL))
    assert replay["status"] == "watch_unbound" and not replay["changed"]
    assert stored(q, sid) == before
    reduction = json.loads(_update(_root(q), sid, watch={"interval_minutes": 60}))
    assert reduction["ok"] and reduction["changed_fields"] == ["trigger"]
    assert stored(q, sid)["watch"] == before["watch"]

    fresh = json.loads(_update(_press(q, quiz="card-b", delivery="new-card"), sid,
                               watch={"max_runs": 2}, owner_words=_LABEL))
    assert fresh["ok"]
    after = stored(q, sid)
    assert after["watch"]["binding"] == before["watch"]["binding"]
    assert after["enabled"] and not after.get("completed_at")
    assert after["watch_state"].get("runs", 0) == int(completed)
    assert len(after["watch_state"]["used_presses"]) == 2
    assert "used_presses" not in json.dumps(fresh)


def test_living_card_label_can_be_used_again_only_for_another_accepted_submission(q, feed):
    assert _set(_living_press(q), owner_words=_LABEL).startswith("FOLLOWUP_SCHEDULED")
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    sid = row["id"]
    replay = _update(_living_press(q, delivery="another-copy"), sid, watch={"max_runs": 2}, owner_words=_LABEL)
    assert json.loads(replay)["status"] == "watch_unbound" and stored(q, sid) == row
    fresh = _update(_living_press(q, submission="second"), sid, watch={"max_runs": 2}, owner_words=_LABEL)
    assert json.loads(fresh)["ok"]


def test_old_choice_cannot_reappear_after_new_choice_and_trigger_conversion(q, feed):
    assert _set(_press(q), owner_words=_LABEL).startswith("FOLLOWUP_SCHEDULED")
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    sid = row["id"]
    assert json.loads(_update(_press(q, quiz="card-b"), sid, watch={"mode": "key"}, owner_words=_LABEL))["ok"]
    assert json.loads(_update(_root(q), sid, cron="0 9 * * *"))["ok"]
    before = stored(q, sid)
    assert len(before["watch_state"]["used_presses"]) == 2
    replay = json.loads(_update(_press(q, delivery="old-mail"), sid, watch=SPEC, owner_words=_LABEL))
    assert replay["status"] == "watch_unbound" and stored(q, sid) == before
    positive = _update(_root(q, words=_DIRECT), sid, watch=SPEC, owner_words=_DIRECT)
    assert json.loads(positive)["ok"]
    assert stored(q, sid)["watch_state"]["used_presses"] == before["watch_state"]["used_presses"]


def test_press_bound_is_non_evicting_and_direct_requests_still_work(q, feed):
    assert _set(_press(q), owner_words=_LABEL).startswith("FOLLOWUP_SCHEDULED")
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    sid = row["id"]
    first, = row["watch_state"]["used_presses"]
    rewrite(q, lambda row: row["watch_state"].update(used_presses=[first, *[f"{i:032x}" for i in range(1023)]]), sid)
    before = stored(q, sid)
    newer = json.loads(_update(_press(q, quiz="card-b"), sid, watch={"max_runs": 2}, owner_words=_LABEL))
    assert newer["status"] == "watch_press_limit" and stored(q, sid) == before
    direct = _update(_root(q, words=_DIRECT), sid, watch={"max_runs": 2}, owner_words=_DIRECT)
    assert json.loads(direct)["ok"]
    assert stored(q, sid)["watch_state"]["used_presses"] == before["watch_state"]["used_presses"]


@pytest.mark.parametrize("bad", [{}, False, ""])
@pytest.mark.parametrize("clock", [{}, {"cron": "0 9 * * *"}, {"run_at": "2030-01-01T00:00:00Z"}])
def test_supplied_watch_never_disappears_through_falsy_values(q, feed, bad, clock):
    ctx = _root(q)
    assert _set(ctx).startswith("FOLLOWUP_SCHEDULED")
    [before] = q.queue.load_schedule_store(q.root)["tasks"]
    reply = _set(ctx, watch=bad, **clock)
    update = _update(ctx, before["id"], watch=bad, **clock)
    expected = "FOLLOWUP_TRIGGER_REQUIRED" if clock else "FOLLOWUP_WATCH_INVALID"
    assert expected in reply and expected in update
    assert q.queue.load_schedule_store(q.root)["tasks"] == [before]
    assert len(feed.binds) == 1


@pytest.mark.parametrize("restriction", ["disabled", "network", "changed-identity"])
def test_partial_widen_rechecks_the_editor_against_the_pinned_mcp_read(tmp_path, mcp_source, restriction):
    from supervisor.queue import load_schedule_store

    source, tool, settings, _, publish, calls = mcp_source
    ctx = _owner_root(tmp_path, {"origin_message_ref": {"chat_id": 1, "client_message_id": "parcel-request"}})
    ctx.drive_root = ctx.budget_drive_root = source.drive_root
    ctx.current_chat_id = 1
    _initialize_owner_directives(ctx, [{"role": "user", "content": _DIRECT}])
    spec = {**SPEC, "tool": tool, "arguments": {"tracking": "synthetic"}, "label": "Test parcel"}
    assert _set(ctx, watch=spec, owner_words=_DIRECT).startswith("FOLLOWUP_SCHEDULED")
    [row] = load_schedule_store(source.drive_root)["tasks"]
    sid = row["id"]
    if restriction == "disabled":
        ctx.task_contract["disabled_tools"] = [tool]
    elif restriction == "network":
        ctx.task_contract["allowed_resources"] = {"network": False}
    else:
        settings["MCP_SERVERS"][0]["args"].append("other-installation")
        publish()
    reply = _update(ctx, sid, watch={"max_runs": 0}, owner_words=_DIRECT)
    assert "FOLLOWUP_WATCH_REFUSED" in reply
    assert load_schedule_store(source.drive_root)["tasks"] == [row]
    assert json.loads(_update(ctx, sid, watch={"interval_minutes": 60}))["ok"]
    [less] = load_schedule_store(source.drive_root)["tasks"]
    assert less["watch"] == row["watch"]
    if restriction == "changed-identity":
        assert json.loads(_update(ctx, sid, watch={**spec, "max_runs": 0}, owner_words=_DIRECT))["ok"]
        assert load_schedule_store(source.drive_root)["tasks"][0]["watch"]["binding"] != row["watch"]["binding"]
    assert not calls.exists() and not (source.drive_root / "list.jsonl").exists()


def test_window_receipts_disclose_checks_beyond_the_regular_interval(q, feed):
    ctx = _root(q)
    reply = _set(ctx, watch={**SPEC, "mode": "windows"})
    assert "every 15 min normally" in reply and "at least 30 seconds apart" in reply
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    receipt = json.loads(_update(ctx, row["id"], watch={"interval_minutes": 60}))
    assert "at least 30 seconds apart" in receipt["watch_cadence_note"]


# --- a supplied watch.path is validated, never defaulted through falseness (R4 #4) ------------------------


@pytest.mark.parametrize("bad", [0, False, "", {}, None])
def test_a_falsy_supplied_path_is_refused_not_silently_the_whole_answer(bad):
    with pytest.raises(ValueError, match="watch.path"):
        normalize_watch({**SPEC, "path": bad})


def test_omitted_empty_and_first_element_paths_stay_explicit():
    assert "path" not in normalize_watch(SPEC)["trigger"], "no path stays the whole answer"
    assert "path" not in normalize_watch({**SPEC, "path": []})["trigger"], "[] is the whole answer, explicitly"
    assert normalize_watch({**SPEC, "path": [0]})["trigger"]["path"] == [0], "[0] is the first element"
    bound = normalize_watch({**SPEC, "path": [0]})
    row = {"type": "watch", "trigger": bound["trigger"],
           "watch": {"arguments": bound["arguments"], "binding": {"grant": "g"}}}
    assert normalize_watch({"interval_minutes": 5}, row["trigger"], row["watch"])["trigger"]["path"] == [0]
    assert "path" not in normalize_watch({"path": []}, row["trigger"], row["watch"])["trigger"], "[] clears it"


def test_a_falsy_path_spends_no_sole_run_on_the_whole_answer(q, feed):
    ctx = _root(q)
    assert _set(ctx).startswith("FOLLOWUP_SCHEDULED")
    [before] = q.queue.load_schedule_store(q.root)["tasks"]
    for surface in (_set(ctx, watch={**SPEC, "path": 0}),
                    _update(ctx, before["id"], watch={"path": 0})):
        assert "FOLLOWUP_WATCH_INVALID" in surface
    assert q.queue.load_schedule_store(q.root)["tasks"] == [before]
    assert len(feed.binds) == 1


# --- a choice that authorized a one-shot cannot extend or reopen it as a watch (R4 #7) --------------------


@pytest.mark.parametrize("consumed", [False, True], ids=["pending", "consumed"])
def test_the_press_that_authorized_a_one_shot_cannot_make_it_a_watch(q, feed, consumed):
    assert _set(_press(q), run_at="2030-05-07T00:00:00Z", watch=None, owner_words=_LABEL).startswith("FOLLOWUP_SCHEDULED")
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    sid = row["id"]
    cited = next(item for item in row["task"]["metadata"]["owner_corpus"] if item.get("basis") == "cited")
    assert cited["quiz_id"] == "card-a", "the one-shot's authority is the press its corpus recorded"
    if consumed:
        rewrite(q, lambda row: row.update(enabled=False, completed_at="2026-12-16T09:00:00Z", next_run_at=""), sid)
    before = stored(q, sid)
    replay = json.loads(_update(_press(q, delivery="later-mail"), sid, watch=SPEC, owner_words=_LABEL))
    assert replay["status"] == "watch_unbound" and not replay["changed"]
    assert stored(q, sid) == before, "the spent press refuses before anything is written"

    fresh = json.loads(_update(_press(q, quiz="card-b", delivery="new-card"), sid, watch=SPEC, owner_words=_LABEL))
    assert fresh["ok"]
    after = stored(q, sid)
    assert after["trigger"]["type"] == "watch" and after["enabled"] and not after.get("completed_at")
    assert after["watch"]["bound_by"]["press"] == ["quiz", "asker", "card-b"]
    assert after["watch_state"]["used_presses"] == [watch._digest(["quiz", "asker", "card-b"])]
    direct = _update(_root(q, words=_DIRECT), sid, watch={"max_runs": 2}, owner_words=_DIRECT)
    assert json.loads(direct)["ok"], "a direct request still widens what the recorded choices cannot"


# The same label can answer unrelated questions. Availability and arrival order cannot select a question.
_CARDS = (("card-a", "Set the first parcel check?"), ("card-b", "Follow the demonstration parcel instead?"),
          ("card-c", "Extend the existing parcel watch to a second update?"))


def test_watch_creation_selects_one_question_by_quiz_id(q, feed):
    ctx = _presses(q, *_CARDS)
    ambiguous = _set(ctx, owner_words=_LABEL)
    assert "OWNER_WORDS_UNVERIFIED" in ambiguous and all(f"quiz:{quiz}" in ambiguous for quiz, _ in _CARDS)
    assert not q.queue.load_schedule_store(q.root)["tasks"] and not feed.binds
    assert _set(ctx, owner_words=_LABEL, owner_choice="quiz:card-a").startswith("FOLLOWUP_SCHEDULED")
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    assert row["watch"]["bound_by"]["press"] == ["quiz", "asker", "card-a"]
    cited, = [item for item in row["task"]["metadata"]["owner_corpus"] if item.get("basis") == "cited"]
    assert cited["reply_to"]["text"].splitlines()[0] == _CARDS[0][1]


@pytest.mark.parametrize("reassign", [False, True], ids=["binding-only", "with-assignment"])
def test_watch_update_selects_the_requested_card_and_refuses_replay(q, feed, reassign):
    assert _set(_presses(q, _CARDS[0]), owner_words=_LABEL).startswith("FOLLOWUP_SCHEDULED")
    [before] = q.queue.load_schedule_store(q.root)["tasks"]
    sid = before["id"]
    ctx = _presses(q, *_CARDS)
    ambiguous = _update(ctx, sid, watch={"max_runs": 2}, owner_words=_LABEL)
    assert "OWNER_WORDS_UNVERIFIED" in ambiguous and "quiz:card-b" in ambiguous and "quiz:card-c" in ambiguous
    assert stored(q, sid) == before and len(feed.binds) == 1

    # Even the only unspent candidate cannot stand in for a spent choice with the same label.
    both = _presses(q, _CARDS[0], _CARDS[1])
    assert "OWNER_WORDS_UNVERIFIED" in _update(both, sid, watch={"max_runs": 2}, owner_words=_LABEL)
    replay = json.loads(_update(ctx, sid, watch={"max_runs": 2}, owner_words=_LABEL, owner_choice="quiz:card-a"))
    assert replay["status"] == "watch_unbound" and not replay["changed"] and stored(q, sid) == before

    changed = {"context": "Use the new parcel update as evidence."} if reassign else {}
    widen = json.loads(_update(ctx, sid, watch={"max_runs": 2}, owner_words=_LABEL, owner_choice="quiz:card-c", **changed))
    assert widen["ok"], widen
    after = stored(q, sid)
    assert after["watch"]["bound_by"]["press"] == ["quiz", "asker", "card-c"]
    assert after["watch"]["bound_by"]["msg_id"] == "mail-card-c"
    assert after["watch_state"]["used_presses"] == [watch._digest(["quiz", "asker", "card-a"]),
                                                   watch._digest(["quiz", "asker", "card-c"])]
    corpus = after["task"]["metadata"]["owner_corpus"]
    if reassign:
        cited, = [item for item in corpus if item.get("basis") == "cited"]
        assert cited["quiz_id"] == "card-c" and cited["reply_to"]["text"].splitlines()[0] == _CARDS[2][1]
        assert any(item.get("basis") == "cited" and item.get("quiz_id") == "card-a"
                   and item["reply_to"]["text"].splitlines()[0] == _CARDS[0][1] for item in after["prior_owner_corpus"])
    else:
        assert corpus == before["task"]["metadata"]["owner_corpus"]


def test_watch_selection_requires_the_held_choice_and_its_complete_label(q, feed):
    assert _set(_root(q)).startswith("FOLLOWUP_SCHEDULED")
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    ctx = _presses(q, *_CARDS)
    ctx._owner_directives.append(late_quiz_input({"task_id": "asker", "quiz_id": "unavailable"}, {}))
    ctx._owner_directives.extend(_root(q, words=_DIRECT)._owner_directives)
    for choice, words in [("quiz:unavailable", _LABEL), ("quiz:card-a", _DIRECT),
                          ("quiz:card-c", "Watch the test parcel"), ("quiz:card-b", ""),
                          ("card-c", _LABEL), ("", _LABEL), (None, _LABEL)]:
        assert "OWNER_WORDS_UNVERIFIED" in _set(ctx, owner_words=words, owner_choice=choice)
        assert "OWNER_WORDS_UNVERIFIED" in _update(ctx, row["id"], watch={"max_runs": 2},
                                                   owner_words=words, owner_choice=choice)
    assert q.queue.load_schedule_store(q.root)["tasks"] == [row] and len(feed.binds) == 1


def test_watch_selects_living_submission_not_card_or_delivery(q, feed):
    ctx = _living_press(q)
    first = ctx._owner_directives[0]
    second = _living_press(q, submission="second", delivery="new-delivery")._owner_directives[0]
    # Two transport copies of the first accepted press count as one match.
    ctx._owner_directives.append({**first, "msg_id": "another-copy"})
    assert _set(ctx, owner_words=_LABEL).startswith("FOLLOWUP_SCHEDULED")
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    sid = row["id"]
    ctx._owner_directives.append(second)
    pick = f"submission:{second[ANSWER_SUBMISSION]}"
    ambiguous = _update(ctx, sid, watch={"max_runs": 2}, owner_words=_LABEL)
    assert "OWNER_WORDS_UNVERIFIED" in ambiguous and pick in ambiguous and stored(q, sid) == row
    assert json.loads(_update(ctx, sid, watch={"max_runs": 2}, owner_words=_LABEL, owner_choice=pick))["ok"]
    assert stored(q, sid)["watch"]["bound_by"]["press"] == ["submission", second[ANSWER_SUBMISSION]]


def test_ordinary_schedule_citation_keeps_its_precedence(q, feed):
    ctx = _presses(q, *_CARDS)
    assert "OWNER_WORDS_UNVERIFIED" in _set(ctx, watch=None, run_at="2030-05-07T00:00:00Z", owner_words=_LABEL,
                                           owner_choice="quiz:card-c")
    assert _set(ctx, watch=None, run_at="2030-05-07T00:00:00Z", owner_words=_LABEL).startswith("FOLLOWUP_SCHEDULED")
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    assert "OWNER_WORDS_UNVERIFIED" in _update(ctx, row["id"], cron="0 9 * * *", owner_words=_LABEL,
                                              owner_choice="quiz:card-c")
    assert stored(q, row["id"]) == row
    cited, = [item for item in row["task"]["metadata"]["owner_corpus"] if item.get("basis") == "cited"]
    assert cited["quiz_id"] == "card-a"
    assert not feed.binds


# --- a choice spent on this row's read cannot authorize its next assignment replacement (R5) ---------------


def test_a_press_spent_on_a_binding_widen_cannot_replace_the_assignment(q, feed):
    assert _set(_presses(q, _CARDS[0]), owner_words=_LABEL).startswith("FOLLOWUP_SCHEDULED")
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    sid = row["id"]
    # A binding-only widen by a fresh press: the assignment's corpus still records only the creating choice.
    widen = json.loads(_update(_presses(q, _CARDS[0], _CARDS[2]), sid, watch={"max_runs": 2}, owner_words=_LABEL,
                               owner_choice="quiz:card-c"))
    assert widen["ok"] and stored(q, sid)["task"]["metadata"]["owner_corpus"] == row["task"]["metadata"]["owner_corpus"]
    before = stored(q, sid)
    assert len(before["watch_state"]["used_presses"]) == 2, "the widen spends the fresh choice on the read alone"
    # The same choice, in a later request, cannot now also authorize replacing the objective.
    replay = json.loads(_update(_presses(q, _CARDS[2]), sid,
                                context="Use the demonstration parcel as evidence.", owner_words=_LABEL))
    assert replay["status"] == "owner_basis_not_separate" and not replay["changed"] and stored(q, sid) == before
    # A fresh choice still can, and it spends nothing on the read it does not touch.
    fresh = json.loads(_update(_presses(q, ("card-d", "Follow the fresh parcel update?")), sid,
                              context="Use the fresh parcel update as evidence.", owner_words=_LABEL))
    assert fresh["ok"], fresh
    assert [item for item in stored(q, sid)["task"]["metadata"]["owner_corpus"]
            if item.get("basis") == "cited" and item.get("quiz_id") == "card-d"]
    assert stored(q, sid)["watch_state"]["used_presses"] == before["watch_state"]["used_presses"]
    assert json.loads(_update(_root(q, words=_DIRECT), sid, context="Use the owner's direct request.",
                              owner_words=_DIRECT))["ok"], "a direct request replaces the objective too"


def test_a_press_spent_on_one_combined_decision_is_not_a_second_decision(q, feed):
    assert _set(_presses(q, _CARDS[0]), owner_words=_LABEL).startswith("FOLLOWUP_SCHEDULED")
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    sid = row["id"]
    combined = json.loads(_update(_presses(q, *_CARDS), sid, watch={"max_runs": 2}, owner_words=_LABEL,
                                  owner_choice="quiz:card-c", context="Use the demonstration parcel as evidence."))
    assert combined["ok"], "one fresh choice may renew the read and replace the assignment together"
    before = stored(q, sid)
    again = json.loads(_update(_presses(q, _CARDS[2]), sid,
                               context="Use the second demonstration instead.", owner_words=_LABEL))
    assert again["status"] == "owner_basis_not_separate" and not again["changed"] and stored(q, sid) == before
    assert json.loads(_update(_presses(q, ("card-d", "Follow the fresh demonstration request?")), sid,
                              context="Use a fresh request instead.", owner_words=_LABEL))["ok"]


def test_an_ordinary_schedules_own_press_still_cannot_replace_its_assignment(q, feed):
    assert _set(_presses(q, _CARDS[0]), run_at="2030-05-07T00:00:00Z", watch=None,
                owner_words=_LABEL).startswith("FOLLOWUP_SCHEDULED")
    [row] = q.queue.load_schedule_store(q.root)["tasks"]
    sid = row["id"]
    before = stored(q, sid)
    replay = json.loads(_update(_presses(q, _CARDS[0]), sid,
                                context="Use another parcel update instead.", owner_words=_LABEL))
    assert replay["status"] == "owner_basis_not_separate" and not replay["changed"] and stored(q, sid) == before
    fresh = json.loads(_update(_presses(q, _CARDS[1]), sid,
                               context="Use the fresh parcel update.", owner_words=_LABEL))
    assert fresh["ok"] and stored(q, sid)["task"]["metadata"]["owner_corpus"] != before["task"]["metadata"]["owner_corpus"]
