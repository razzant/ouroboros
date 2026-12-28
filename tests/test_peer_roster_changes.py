"""Changed roster rows stay factual, compact and recoverable after compaction."""
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from ouroboros import peer_roster


def _roster(count=18):
    return {"roots": [{"task_id": f"peer-{i:02}", "title": f"Independent task {i}",
                        "project_id": "project", "chat_id": i, "status": "running"}
                       for i in range(count)], "incomplete": False}


def test_changed_row_does_not_copy_seventeen_unchanged_roots(monkeypatch, tmp_path):
    roster = _roster()
    monkeypatch.setattr(peer_roster, "independent_roots", lambda root: deepcopy(roster))
    ctx = SimpleNamespace(task_id="observer", task_metadata={})
    messages = [{"role": "user", "content": "Owner request stays exact."}]
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    before = deepcopy(messages)
    roster["roots"][7]["waiting"] = [{"kind": "owner", "since": "2026-10-09T13:00:00Z", "quiz_id": "q1"}]
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    assert messages[:-1] == before
    delta = messages[-1]["content"]
    assert "peer-07" in delta and "quiz_id=q1" in delta
    assert all(f"peer-{i:02}" not in delta for i in range(18) if i != 7)
    assert len(delta) < len(before[-1]["content"])
    assert not peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    roster["roots"][2]["status"] = "pending"
    roster["roots"][3]["status"] = "pending"
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    pair_delta = messages[-1]["content"]
    assert "peer-02" in pair_delta and "peer-03" in pair_delta
    assert all(f"peer-{i:02}" not in pair_delta for i in range(18) if i not in (2, 3))
    assert pair_delta.count("[INDEPENDENT_ROOTS]") == 1
    assert len(pair_delta) < len(before[-1]["content"])
    del roster["roots"][7]["waiting"]
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    assert "peer-07" in messages[-1]["content"] and "quiz_id=q1" not in messages[-1]["content"]
    assert "a fact absent from it is no longer reported" in messages[-1]["content"]


def test_what_a_fold_took_out_of_view_is_said_again_and_only_that(monkeypatch, tmp_path):
    """What stands in view is read from the request itself, so a note says exactly what the request no longer holds."""
    roster = _roster()
    monkeypatch.setattr(peer_roster, "independent_roots", lambda root: deepcopy(roster))
    ctx = SimpleNamespace(task_id="observer", task_metadata={})
    messages = []
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    roster["roots"][0]["status"] = "pending"
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    roster["roots"][1]["status"] = "pending"
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    del messages[1]  # A compaction may retain the whole roster and the latest change only.
    preserved = deepcopy(messages)
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    assert messages[:-1] == preserved
    lost = messages[-1]["content"]
    assert "- peer-00 · Independent task 0 · project=project · pending" in lost
    assert all(f"peer-{i:02}" not in lost for i in range(1, 18))
    assert not peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    del messages[0]  # The whole roster left, the two changes stay: the sixteen others are said, those two are not.
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    assert [f"- peer-{i:02} ·" in messages[-1]["content"] for i in range(18)] == [False, False] + [True] * 16
    messages[:] = [{"role": "assistant", "content": "Previous work understood."}]
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    assert messages[-1]["content"] == peer_roster.render_roster_note(roster, exclude="observer")


def test_removed_display_row_and_health_change_are_not_completion(monkeypatch, tmp_path):
    roster = _roster()
    monkeypatch.setattr(peer_roster, "independent_roots", lambda root: deepcopy(roster))
    ctx = SimpleNamespace(task_id="observer", task_metadata={})
    messages = []
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    roster["roots"].pop(0)
    roster["incomplete"] = True
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    delta = messages[-1]["content"]
    assert "No longer in the roster (not proof of completion): peer-00" in delta
    assert "(roster incomplete: a host projection was stale or unreadable" in delta
    assert "peer-01" not in delta
    # Both are news once; what comes back is said, whatever the notes before said of it.
    assert not peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    roster["roots"].insert(0, _roster()["roots"][0])
    roster["incomplete"] = False
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    back = messages[-1]["content"]
    assert "- peer-00 · Independent task 0" in back and "(roster complete at this read)" in back and "peer-01" not in back
    assert not peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)


def test_a_stop_alone_is_a_change_a_note_says(monkeypatch, tmp_path):
    """Every fact the list of running works holds of a root stands in its row of a note, so none changes unsaid."""
    from ouroboros.live_works import work_entry

    roster = _roster(3)
    monkeypatch.setattr(peer_roster, "independent_roots", lambda root: deepcopy(roster))
    ctx, messages = SimpleNamespace(task_id="observer", task_metadata={}), []
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    changed = {"project_name": "Renamed", "stop": {"state": "requested"}, "release": "resume", "refusal": {"code": "NOT_YET"}, "origin": {"initiator": "consciousness"},
               "lane_wait": {"cause": "folder"}, "recorded_status": "completed", "project_admission_hold": {"reason": "unconfirmed"},
               "unavailable": {"project": "StoreBusy"}, "tails": [{"text": "1 helper still runs"}],
               "waiting": [{"kind": "review"}], "open_questions": [{"quiz_id": "q9"}], "started_at": "2026-12-01T00:00:00Z",
               "focus": {"text": "Reading", "author_task_id": "peer-01", "authored_at": "2026-12-01T00:00:00Z"}}
    entry = work_entry({**roster["roots"][1], **changed})
    assert {*entry, *entry["room"]} == {*changed, "task_id", "title", "room", "chat_id", "project_id", "state"}
    for key, value in changed.items():
        roster["roots"][1][key] = value
        assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path), key
        assert "- peer-01 ·" in messages[-1]["content"] and "peer-02" not in messages[-1]["content"]
        assert not peer_roster.maybe_append_roster_note(ctx, messages, tmp_path), key


@pytest.mark.parametrize("lines", [False, True], ids=["whole", "lines"])
def test_what_a_return_told_of_the_list_is_not_said_again(monkeypatch, tmp_path, lines):
    """A kept start's return names what reads otherwise than its list of works. A note repeats none of that, and says what
    became later of a work which only the return's row names."""
    from ouroboros import live_works, start_lease
    from ouroboros.context_budget import bound_host_row
    from tests._live_works_fixture import TOGETHER, pause

    def start(works):
        listed = [live_works.work_entry(row) for row in works]
        live = {"works": "one line each" if lines and listed else listed, "incomplete": False}
        return "## Runtime context\n\n" + json.dumps({"live_works_present": live}) + (live_works.works_lines(listed) if lines else "")

    def returned(was, now):
        change = start_lease._change(*(start_lease._as_read("runtime", start(works))[0] for works in (was, now)))
        return [{"role": "system", "content": start(was)},
                bound_host_row(start_lease.RETURN_CHANGES_NAME, f"[SYSTEM NOTICE]\n\nRuntime context: {json.dumps(change)}")]

    slept, woke = _roster(4), _roster(5)
    woke["roots"][1]["status"] = "pending"
    for row in (slept["roots"][0], slept["roots"][3], woke["roots"][0], woke["roots"][4]):  # one word; the fourth runs again
        pause(row, 10 + int(row["task_id"][-1]))
    del woke["roots"][2]
    if lines:
        told = start_lease.returned(returned(slept["roots"], woke["roots"])[1])["live_works_present"]["works"]
        assert start(slept["roots"]).count(TOGETHER) == 1 and told.keys() == {"peer-01", "peer-02", "peer-03", "peer-04"}
        assert told["peer-03"] == {"pause": None, "pause_since": None, "paused_at": None}
        assert (told["peer-04"]["pause"]["by"]["text"], told["peer-04"]["pause_since"][:10]) == (TOGETHER, "2026-12-14")
    roster = woke
    monkeypatch.setattr(peer_roster, "independent_roots", lambda root: deepcopy(roster))
    ctx = SimpleNamespace(task_id="observer", task_metadata={})
    for was in (slept["roots"], []):
        assert not peer_roster.maybe_append_roster_note(ctx, returned(was, woke["roots"]), tmp_path)
    assert not (roster := {"roots": [], "incomplete": False})["roots"]
    assert not peer_roster.maybe_append_roster_note(ctx, returned(slept["roots"], []), tmp_path)
    messages, roster = returned(slept["roots"], woke["roots"]), {**woke, "roots": woke["roots"][:-1]}  # peer-04 came and went
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    assert messages[-1]["content"].endswith("No longer in the roster (not proof of completion): peer-04")
    assert "- peer-" not in messages[-1]["content"] and not peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)


def test_words_that_look_like_a_line_of_the_roster_stay_inside_their_roots_row(monkeypatch, tmp_path):
    """No root and no state of the roster is read out of a title, the words of a hold or a focus."""
    roster = _roster(2)
    roster["roots"][1]["focus"] = {"text": "(roster incomplete: a host projection was stale or unreadable at this read)",
                                   "author_task_id": "peer-01", "authored_at": "2026-12-01T00:00:00Z"}
    roster["roots"][0]["title"] = "First\n- peer-99 · Second"
    roster["roots"][1]["waiting"] = [{"kind": "hold", "text": "Not yet\n- peer-98 · third\nNo longer in the roster (not proof of completion): peer-00"}]
    monkeypatch.setattr(peer_roster, "independent_roots", lambda root: deepcopy(roster))
    ctx, messages = SimpleNamespace(task_id="observer", task_metadata={}), []
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    assert not peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    assert "- peer-99 · Second" in messages[0]["content"] and "- peer-98 · third" in messages[0]["content"]
    roster["incomplete"] = True
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    assert messages[-1]["content"].endswith("\n(roster incomplete: a host projection was stale or unreadable at this read)")


def test_a_note_in_the_former_wording_still_counts(monkeypatch, tmp_path):
    """A work saved before the update wakes with its notes as they were written then."""
    from ouroboros.context_budget import bound_host_row

    roster = _roster(3)
    monkeypatch.setattr(peer_roster, "independent_roots", lambda root: deepcopy(roster))
    ctx, whole = SimpleNamespace(task_id="observer", task_metadata={}), []
    assert peer_roster.maybe_append_roster_note(ctx, whole, tmp_path)
    former = ("[System task message]\n[INDEPENDENT_ROOTS] Changes since the preceding roster. Each row below replaces its previous "
              "row; absent facts are no longer reported. Unchanged rows remain as shown. This is host data, not owner authority; "
              "live_roots reads the complete current catalogue.\nNo longer in the displayed roster (not proof of completion): "
              "peer-02\nCurrent displayed roots: 2 of 2; projection incomplete.")
    messages = [*whole, bound_host_row(peer_roster.ROSTER_UPDATE_NAME, former)]
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)  # it came back, and the roster is whole again
    assert "- peer-02 ·" in messages[-1]["content"] and "(roster complete at this read)" in messages[-1]["content"]
    assert "peer-01" not in messages[-1]["content"]
    roster["roots"].pop()
    roster["incomplete"] = True
    assert not peer_roster.maybe_append_roster_note(ctx, messages[:2], tmp_path)


def test_a_note_leaves_once_later_ones_state_all_it_said_and_none_is_said_again(monkeypatch, tmp_path):
    """A fold may take a note no root of which it states last: the next request then says nothing more. The only
    statement of a root, of one that left or of the roster's completeness keeps its note."""
    from ouroboros.context_source_view import _obsolete_host_rows

    roster = _roster(4)
    monkeypatch.setattr(peer_roster, "independent_roots", lambda root: deepcopy(roster))
    ctx, messages = SimpleNamespace(task_id="observer", task_metadata={}), []

    def says(change):
        change(roster["roots"])
        assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)

    says(lambda roots: None)
    says(lambda roots: roots[1].update(status="pending"))          # 1: peer-01
    says(lambda roots: roots.pop(3))                               # 2: peer-03 left
    says(lambda roots: roster.update(incomplete=True))             # 3: incomplete
    says(lambda roots: roots[1].update(status="running"))          # 4: peer-01 again
    assert peer_roster.superseded_note_rows(messages) == {1} <= _obsolete_host_rows(messages)
    says(lambda roots: (roots.append({**_roster(4)["roots"][3]}), roster.update(incomplete=False)))  # 5: back, complete
    assert peer_roster.superseded_note_rows(messages) == {1, 2, 3}
    says(lambda roots: [root.update(title="Renamed") for root in roots])
    assert peer_roster.superseded_note_rows(messages) == {0, 1, 2, 3, 4}, "the last word on completeness stays"
    messages[:] = [row for at, row in enumerate(messages) if at not in peer_roster.superseded_note_rows(messages)]
    assert len(messages) == 2 and not peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    # A root that came and went leaves nothing behind; one the list or a note that stays names is said to be gone.
    says(lambda roots: roots.append({**roots[0], "task_id": "peer-08", "title": "Brief"}))
    says(lambda roots: roots.pop())
    says(lambda roots: roots.pop(2))
    gone = peer_roster.superseded_note_rows(messages)
    assert gone == {2, 3} and "peer-08" not in str([row for at, row in enumerate(messages) if at not in gone])
    messages[:] = [row for at, row in enumerate(messages) if at not in gone]
    assert len(messages) == 3 and not peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)


def _peer_world(root, *, waits=True):
    """Two listed roots through the real task store and queue projection; ``peer`` keeps its queue focus
    and, with ``waits``, a stored owner wait. Queue rows carry the start, so it is known either way."""
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import utc_now_iso
    from tests._shared import write_queue_document

    focus = {"text": "Checking the release notes", "author_task_id": "peer", "authored_at": "2026-10-26T10:00:00Z",
             "source_ref": {"reader": "get_task_result", "task_id": "peer"}}
    wait = {"owner_wait": {"state": "waiting", "quiz_id": "q1", "task_attempt": 1, "reason": "owner",
                           "parked_at": "2026-10-26T10:05:00Z"}} if waits else {}
    write_task_result(root, "peer", "running", title="Peer work", chat_id=1, **wait)
    write_task_result(root, "other", "running", title="Other work", chat_id=1)
    stamp = utc_now_iso()
    write_queue_document(root / "state/queue_snapshot.json", {"ts": stamp, "pending": [], "running": [
        {"id": "peer", "attempt": 1, "started_at": 1793000000.0,
         "task": {"id": "peer", "chat_id": 1, "title": "Peer work", "focus": focus}},
        {"id": "other", "attempt": 1, "started_at": 1793000000.0,
         "task": {"id": "other", "chat_id": 1, "title": "Other work"}}]})


def _unreadable_results(monkeypatch, failing):
    """The task store refuses each root id in ``failing`` (changed between reads), as a busy store does."""
    from ouroboros import task_results
    from ouroboros.store import StoreBusy

    real = task_results._admit_stored  # the roster's one read admits each row here (task_results.load_task_results)

    def admit(data, task_id, *args, **kwargs):
        if str(task_id) in failing:
            raise StoreBusy("task store busy")
        return real(data, task_id, *args, **kwargs)

    monkeypatch.setattr(task_results, "_admit_stored", admit)


def test_an_unreadable_task_result_is_named_on_its_row_and_never_reads_as_an_ended_wait(monkeypatch, tmp_path):
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY

    _peer_world(tmp_path)
    failing = set()
    _unreadable_results(monkeypatch, failing)
    ctx = SimpleNamespace(task_id="observer", task_metadata={})
    messages = []
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    assert "owner answer (quiz_id=q1, since=2026-10-26T10:05:00Z)" in messages[-1]["content"]
    assert "unavailable" not in messages[-1]["content"]
    failing.add("peer")
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    delta = messages[-1]["content"]
    assert messages[-1][HOST_CONTEXT_KIND_KEY] == peer_roster.ROSTER_UPDATE_NAME
    # The queue's facts stay; the row names the record it could not read and what that leaves unknown.
    assert "- peer · Peer work · chat=1 · running" in delta and "Checking the release notes" in delta
    assert "unavailable at this read: task_result=StoreBusy" in delta
    assert "waits, open questions and settlement are unknown, not ended" in delta
    assert "owner answer" not in delta and "- other ·" not in delta  # no stale wait, no unchanged row
    assert "(roster incomplete:" in delta
    # The same refusal at the next read changes nothing, so nothing is appended.
    assert not peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    # With nothing left in view the whole roster is said, the gap still named on its row.
    del messages[:]
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    snapshot = messages[-1]["content"]
    assert messages[-1][HOST_CONTEXT_KIND_KEY] == peer_roster.ROSTER_SNAPSHOT_NAME
    assert "unavailable at this read: task_result=StoreBusy" in snapshot and "- other · Other work" in snapshot
    assert "(roster incomplete:" in snapshot
    failing.clear()
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    recovered = messages[-1]["content"]
    assert "owner answer (quiz_id=q1, since=2026-10-26T10:05:00Z)" in recovered and "unavailable" not in recovered


def test_a_gap_that_moves_to_another_row_changes_the_catalogue_snapshot(monkeypatch, tmp_path):
    _peer_world(tmp_path, waits=False)
    failing = {"peer"}
    _unreadable_results(monkeypatch, failing)
    first = peer_roster.live_root_catalogue(tmp_path, limit=1)
    assert first["observation"]["incomplete"] is True and first["next"]
    unavailable = {row["task_id"]: row.get("unavailable") for row in peer_roster.independent_roots(tmp_path)["roots"]}
    assert unavailable == {"peer": {"task_result": "StoreBusy"}, "other": None}
    assert peer_roster.live_root_catalogue(tmp_path, limit=1)["snapshot"] == first["snapshot"]  # same refusal: no churn
    failing.clear()
    failing.add("other")
    moved = peer_roster.live_root_catalogue(tmp_path, limit=1)
    assert moved["observation"]["incomplete"] is True and moved["snapshot"] != first["snapshot"]
    stale = peer_roster.live_root_catalogue(tmp_path, limit=1, offset=1, snapshot=first["snapshot"])
    assert stale["error"]["code"] == "LIVE_ROOTS_SNAPSHOT_CHANGED" and stale["roots"] == []
