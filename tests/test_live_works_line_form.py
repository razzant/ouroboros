"""K5 (call-fit consensus v3, D2): the list of running works as one line per work, delivered once.

The Runtime section's shorter form states each running work as one line of every fact of its row; a route that holds
the full rows keeps their bytes. The late roster note after a head whose list is in view says only what reads otherwise
now than that list, or an earlier note, states it.
"""
import copy
import json
from types import SimpleNamespace

from ouroboros import peer_roster
from ouroboros.context_sections import runtime_host_section
from ouroboros.live_works import WORKS_LINES_HEADING, listed_works, live_works_present, work_entry, work_line, works_lines
from ouroboros.memory_floor import view_tokens
from tests import _live_works_fixture as fixture


def _parse(line):
    """The legend's grammar read back: ``- <task_id>`` then ``key=JSON`` pairs separated by one space."""
    assert line.startswith("- ")
    task_id, rest = line[2:].split(" ", 1)
    pairs, at, decoder = {}, 0, json.JSONDecoder()
    while at < len(rest):
        key = rest[at:rest.index("=", at)]
        value, end = decoder.raw_decode(rest, at + len(key) + 1)
        assert key not in pairs and (end == len(rest) or rest[end] == " ")
        pairs[key], at = value, end + 1
    return task_id, pairs


def _read(lines):
    """The lines under the legend: each work's pairs, a number of a Pause standing for the line that says it."""
    said = {number: json.loads(text) for number, text in (line[6:].split(": ", 1) for line in lines if line.startswith("Pause "))}
    works = dict(_parse(line) for line in lines if not line.startswith("Pause "))
    for pairs in works.values():
        if isinstance(pairs.get("pause"), int):
            pairs["pause"] = said[str(pairs["pause"])]
    return works


def _rebuild(line):
    """A ``works`` entry from its line, by the legend alone (the retained source by its digest and size)."""
    task_id, pairs = _parse(line)
    work = {"task_id": task_id, "open_questions": [], "waiting": []}
    names = {"state": "state", "title": "title", "started": "started_at"}
    focus = {}
    for key, value in pairs.items():
        if key in names:
            work[names[key]] = value
        elif key == "chat":
            work["room"] = {"chat_id": value, "project_id": pairs.get("project_id", ""),
                            "project_name": pairs.get("project_name", "")}
        elif key in ("project_id", "project_name"):
            continue
        elif key.startswith("focus"):
            focus[{"focus": "text", "focus_at": "authored_at", "focus_source": "source_ref"}.get(key, key[6:])] = value
        else:
            work[key] = value
    if focus:
        focus.setdefault("author_task_id", task_id)
        if "sha256" in focus:
            focus["source_handle"] = {"kind": "task_source", "root": "artifact_store",
                                      "sha256": focus.pop("sha256"), "size": focus.pop("size")}
        work["focus"] = focus
    if "pause" in work:  # one Pause, which the row states as its stop, as what it waits for and as its release
        said, since = work.pop("pause"), work.pop("pause_since")
        both = {"release": said["release"], "state": said["state"]}
        work["stop"] = {**both, "cause": "pause", "scope": said["scope"], "by": {**said["by"], "at": since},
                        "paused_at": work.pop("paused_at")}
        work["waiting"] = [{**both, "kind": "owner_pause", "reason": said["reason"], "since": since,
                            "by": f"{said['by']['actor']}: {said['by']['text']}"}]
        work.update(release=said["release"], refusal={})
    return work


def _as_its_line_has_it(work):
    """The row without what its line leaves to a reader: the retained source's path, a Pause's ids and card labels."""
    shown = copy.deepcopy(work)
    shown.get("focus", {}).get("source_handle", {}).pop("path", None)
    for record in (shown["stop"], *shown["waiting"]) if shown.get("stop", {}).get("cause") == "pause" else ():
        for key in ("fence_id", "generation", "request_id", "requested_at", "text", "ui_code"):
            record.pop(key, None)
    return shown


def _unknown_tail_row():
    """A waiting root whose run nobody can confirm, whose task result this read could not open (the roster's own
    words for both), as ``work_entry`` lists it."""
    from ouroboros.gateway.work_status import work_tails

    return {"task_id": "w99unk", "title": "A work with an unread record", "state": "running",
            "room": {"chat_id": 1, "project_id": "", "project_name": None}, "started_at": None,
            "open_questions": [], "waiting": [{"kind": "unknown", "since": None, "reason": "model_handoff"}],
            "tails": work_tails([], [{"kind": "run", "state": "unknown", "run_id": "run-" + "r" * 32}]),
            "unavailable": {"task_result": "StoreBusy"}}


def test_every_fact_of_a_row_comes_back_from_its_line(tmp_path):
    """Every kind of row the roster lists (an open owner question, the owner's Pause with its author and words, a
    held Continue, a sleep, a model wait, a project room, a dated focus with its retained source) and an unknown tail
    on an unread record: the legend rebuilds each entry; only the retained source's path and a Pause's ids and labels
    leave, behind their readers."""
    fixture.build(tmp_path)
    present = live_works_present(tmp_path)
    works = present["works"] + [_unknown_tail_row()]
    assert {work["task_id"][3:6] for work in works} >= {"que", "pau", "hel", "sle", "mod", "pro", "unk"}
    for work in works:
        line = work_line(work)
        assert "\n" not in line and _rebuild(line) == _as_its_line_has_it(work)
    paused = next(work for work in works if "stop" in work)
    assert "wait until I answer about the budget" in work_line(paused)  # the owner's words, in his Pause
    asked = next(work for work in works if work["open_questions"])
    assert json.dumps(asked["open_questions"][0]["question"], ensure_ascii=False) in work_line(asked)


def _former_line(work):
    """A work's line as versions before December 29, 2026 wrote it: its Pause whole in each of four facts."""
    held = {key: work[key] for key in ("waiting", "stop", "release", "refusal") if work.get(key, []) != []}
    return work_line({key: value for key, value in work.items() if key not in held}) + "".join(
        f" {key}={json.dumps(value, ensure_ascii=False, separators=(',', ':'))}" for key, value in held.items())


def test_a_pause_of_several_works_is_said_once_and_each_of_them_still_has_it_whole(tmp_path):
    """One word stopped three works: the list says it once, and their lines hold its number and their own two times. Read
    back, each work has the same Pause as from its line alone, and as from the line an earlier version wrote."""
    fixture.build(tmp_path, kinds=("together",) * 3 + ("paused",) * 2 + ("held", "focused"))
    works = live_works_present(tmp_path)["works"]
    text = works_lines(works)
    lines = text.strip().split("\n")
    assert [line.startswith("Pause ") for line in lines[1:]] == [True] + [False] * 7
    assert text.count(fixture.TOGETHER) == 1 and text.count(" pause=1 ") == 3
    alone = {task_id: facts for work in works for task_id, facts in listed_works(works_lines([work]))[0].items()}
    assert listed_works(text)[0] == alone == _read(lines[1:])
    former = f"\n\n{WORKS_LINES_HEADING}:\n" + "\n".join(map(_former_line, works))
    assert listed_works(former)[0] == alone and former.count(fixture.TOGETHER) == 6
    for work in works:
        facts, stop = alone[work["task_id"]], work.get("stop", {})
        if stop.get("cause") == "pause":
            assert (facts["pause"]["by"]["text"], facts["pause_since"], facts["paused_at"]) == (
                stop["by"]["text"], stop["by"]["at"], stop["paused_at"])
        assert ("pause" in facts) == (stop.get("cause") == "pause")
    assert "Pause <n>" in text and "Pause <n>" not in works_lines([work for work in works if "stop" not in work])


def test_a_pause_keeps_everybody_who_pressed_it(tmp_path):
    """A mind lifts its own Pause, so a line never makes one its own: a press that named nobody, marked where it placed the
    Pause, and one with other words or at another time stand beside the author. An exact repeat and a press of an earlier
    Pause say nothing."""
    from ouroboros.task_results import load_task_result, write_task_result

    fixture.build(tmp_path, kinds=("paused",) * 3)

    def pressed(task_id, requests, **fields):  # by their request ids, as the fence keeps them; the row's own id placed the Pause
        fence = load_task_result(tmp_path, task_id)["owner_pause"]
        write_task_result(tmp_path, task_id, "running", owner_pause={**fence, **fields, "requests": {
            key: {"fence_id": fence["fence_id"], "generation": 1, **press} for key, press in requests.items()}})

    by = load_task_result(tmp_path, "w00pau")["owner_pause"]["by"]
    other, again = {**by, "actor": "ouroboros", "text": "and for the release"}, {**by, "at": "2026-11-27T10:00:00Z"}
    earlier = {"by": {**by, "text": "wait for the deploy"}, "fence_id": "f-earlier", "generation": 0}
    pressed("w00pau", {"r-0": earlier, "r0": {}, "r-1": {"by": other}, "r-2": {"by": again}, "r-3": {"by": by}})
    pressed("w01pau", {"r1": {"by": load_task_result(tmp_path, "w01pau")["owner_pause"]["by"]}, "r-4": {}})
    pressed("w02pau", {"r2": {}}, by=None)
    late, own, nobody = (_parse(work_line(work))[1]["pause"] for work in live_works_present(tmp_path)["works"])
    assert late["by"]["actor"] == "owner"
    assert late["other_presses"] == [{"by": None, "first": True}, {"by": other}, {"by": again}]
    assert own["other_presses"] == [{"by": None}]  # the author placed this one
    assert "by" not in nobody and nobody["reason"] == "paused_unattributed"


def test_what_is_not_one_plain_pause_stays_in_the_line(tmp_path):
    """A run that still works while the Pause waits for it, and another wait of the same work, stay beside the Pause; a
    refused resume and records that do not agree keep the row whole."""
    fixture.build(tmp_path, kinds=("paused",))
    [work] = live_works_present(tmp_path)["works"]
    [wait], stop = work["waiting"], work["stop"]
    assert " pause=" in work_line(work) and " stop=" not in work_line(work)
    for changed in ({"refusal": {"reason": "restore_failed"}}, {"waiting": [{**wait, "state": "requested"}]}, {"waiting": []}):
        row = {**work, **changed}
        assert _rebuild(work_line(row)) == {**row, "focus": _as_its_line_has_it(work)["focus"]}, changed
    sleep = {"kind": "sleep", "since": "2026-11-26T08:00:00Z"}
    for settlement, state, times in (("external_writers_running", "requested", 1), ("settled", "paused", 2)):
        row = {**work, "stop": {**stop, "state": state}, "waiting": [sleep, {**wait, "state": state, "settlement": settlement}]}
        if times == 1:
            del row["stop"]["paused_at"]
        facts = _parse(work_line(row))[1]
        assert facts["waiting"] == [sleep] and ("paused_at" in facts) == (times == 2)
        assert facts["pause"].get("settlement") == (settlement if times == 1 else None)  # once it stopped, its time says so


def test_the_retained_focus_source_is_read_back_from_what_its_line_names(tmp_path):
    """The one fact the line leaves to a reader: the digest it states selects the retained bytes."""
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.task_finalization import focus_source_projection
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.utils import utc_now_iso
    from tests._shared import write_queue_document

    source = {"reader": "get_task_result", "task_id": "w00foc"}
    ref = store_actor_source_bytes(tmp_path, "w00foc", category="context_checkpoints", source_id="focus_source_get_task_result",
                                   data=b"RETAINED_ANSWER of the reader", extension="md")
    handle = {key: ref[key] for key in ("kind", "root", "path", "size", "sha256")}
    focus = {"text": "Reading the release notes", "author_task_id": "w00foc", "authored_at": "2026-11-26T10:00:00Z",
             "source_ref": source, "source_handle": handle}
    write_task_result(tmp_path, "w00foc", "running", title="Release", chat_id=1, focus=focus)
    write_queue_document(tmp_path / "state/queue_snapshot.json", {"ts": utc_now_iso(), "pending": [], "running": [
        {"id": "w00foc", "attempt": 1, "task": {"id": "w00foc", "chat_id": 1, "focus": focus}}]})
    [work] = live_works_present(tmp_path)["works"]
    named = _rebuild(work_line(work))["focus"]["source_handle"]
    read = focus_source_projection(tmp_path, "w00foc", load_task_result(tmp_path, "w00foc"), 0, named["size"],
                                   sha256=named["sha256"])
    assert "RETAINED_ANSWER of the reader" in json.dumps(read, ensure_ascii=False)
    assert (named["size"], named["sha256"]) == (handle["size"], handle["sha256"])
    # Only an earlier version's line has such facts, and only beside one does the legend explain them.
    bare = {**work, "focus": {key: focus[key] for key in ("text", "author_task_id", "authored_at")}}
    assert "focus_source_sha256" in works_lines([bare, work]) and "focus_source" not in works_lines([bare])
    assert _rebuild(work_line(bare)) == bare


def test_a_route_that_holds_the_rows_keeps_their_bytes_and_a_tight_one_reads_one_line_per_work(tmp_path):
    """The full text is the producer's object exactly as before this form existed; the shorter form keeps the list's
    other facts in its object and the legend once, and is measured beside it at the install's count."""
    fixture.build(tmp_path)
    present = live_works_present(tmp_path)
    present["incomplete"] = True  # a stale or unreadable source stays said in both forms
    data = {"budget": {"remaining_usd": 10}, "live_works_present": present}
    part = runtime_host_section(copy.deepcopy(data), "\n\n## Task-tree coordination ledger\n\nledger")
    assert part.full_text == str(part) == ("## Runtime context\n\n" + json.dumps(data, ensure_ascii=False, separators=(
        ",", ":")) + "\n\n## Task-tree coordination ledger\n\nledger")
    body = part.operative_view.split("\n\n", 1)[1]
    projected, end = json.JSONDecoder().raw_decode(body)
    shown = projected["live_works_present"]
    assert shown["incomplete"] is True and shown["note"] == present["note"] and shown["works"] != present["works"]
    lines = body[end:].split("\n\n")[1].split("\n")
    assert lines[0].startswith(WORKS_LINES_HEADING) and body.count(WORKS_LINES_HEADING) == 1
    assert [_rebuild(line) for line in lines[1:]] == [_as_its_line_has_it(work) for work in present["works"]]
    assert body.endswith("## Task-tree coordination ledger\n\nledger")
    rows = json.dumps(present["works"], ensure_ascii=False, separators=(",", ":"))
    print(f"\nK5 measure: {len(present['works'])} works; rows {view_tokens(rows)} est. tokens, "
          f"lines with legend {view_tokens(body[end:].split(chr(10) * 2)[1])} est. tokens")
    assert view_tokens("\n".join(lines)) < view_tokens(rows)  # the floor takes only a shorter form


def _head(root, *, shorter=False, exclude="observer"):
    """The head's Runtime section as a context build sends it, in either form."""
    part = runtime_host_section({"live_works_present": live_works_present(root, exclude=exclude)})
    return {"role": "user", "content": [{"type": "text", "text": "## Identity\n\n..."},
                                        {"type": "text", "text": part.operative_view if shorter else part.full_text}]}


def _ctx():
    return SimpleNamespace(task_id="observer", task_metadata={})


def test_after_an_unchanged_head_nothing_is_said_twice_however_many_run(tmp_path):
    """Both forms of the head, waits, questions, holds and more than forty works among them: a root it states as the
    roster says it now is not repeated, so no note is appended at all."""
    fixture.build(tmp_path, kinds=(*fixture.KINDS, *("together",) * 3, *("focused",) * 45))
    assert len(live_works_present(tmp_path, exclude="observer")["works"]) > 45
    for shorter in (False, True):
        messages = [_head(tmp_path, shorter=shorter)]
        assert not peer_roster.maybe_append_roster_note(_ctx(), messages, tmp_path) and len(messages) == 1


def test_after_a_change_the_note_delivers_exactly_the_change(tmp_path):
    from ouroboros.task_results import write_task_result

    fixture.build(tmp_path, kinds=("focused",) * 46)
    messages, ctx = [_head(tmp_path)], _ctx()
    write_task_result(tmp_path, "w43foc", "running", model_waits={"m": {
        "state": "waiting", "task_attempt": 1, "reason": "quota", "role": "main", "started_at": "2026-11-26T08:00:00Z"}})
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    first = messages[-1]["content"]
    assert "- w43foc · " in first and "model access (reason=quota" in first
    assert first.count("\n- w") == 1
    assert not peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)  # nothing new: nothing appended
    write_task_result(tmp_path, "w05foc", "completed")
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    second = messages[-1]["content"]
    assert "- w05foc · " in second and second.count("\n- w") == 1
    del messages[1]  # a fold took the first change: the next note says it again, and nothing else
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    again = messages[-1]["content"]
    assert again.count("\n- w") == 1 and first.partition("\n- w43foc")[2] == again.partition("\n- w43foc")[2] != ""
    # The wait is over: the root reads again as the head states it, yet a note in view still says otherwise.
    write_task_result(tmp_path, "w43foc", "running", model_waits={})
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    assert "- w43foc · " in messages[-1]["content"] and "model access" not in messages[-1]["content"]
    # The head leaves view (a renewal rebuilt it): what only it said is said, what the notes state is not.
    messages[0] = {"role": "user", "content": "A rebuilt head without the list."}
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    assert [f"- w{n:02}foc · " in messages[-1]["content"] for n in range(46)] == [n not in (5, 43) for n in range(46)]


def test_the_list_holds_what_started_a_work_and_which_conversation_it_is(tmp_path):
    """The head and the note state one set of facts: origin and the conversation lane stand in the list, a change of
    them is a change, and a root the head listed and the roster no longer does is named, never read as finished."""
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import utc_now_iso
    from tests._shared import write_queue_document

    fixture.build(tmp_path, kinds=("focused",) * 3)
    messages = [_head(tmp_path)]
    snapshot = json.loads((tmp_path / "state/queue_snapshot.json").read_text(encoding="utf-8"))
    snapshot["running"][0]["task"]["metadata"] = {"owner_ingress": True}
    snapshot["running"] = snapshot["running"][:2]
    write_queue_document(tmp_path / "state/queue_snapshot.json", {**snapshot, "ts": utc_now_iso()})
    write_task_result(tmp_path, "w02foc", "completed")
    assert peer_roster.maybe_append_roster_note(_ctx(), messages, tmp_path)
    note = messages[-1]["content"]
    assert "- w00foc · " in note and "owner_ingress" in note and "- w01foc" not in note
    assert "No longer in the roster (not proof of completion): w02foc" in note
    works = {work["task_id"]: work for work in live_works_present(tmp_path, exclude="observer")["works"]}
    assert "owner_ingress" in works["w00foc"]["origin"] and "origin=" in work_line(works["w00foc"])
    row = {"task_id": "talk", "title": "", "suggested_name": "A name", "chat_id": 1, "project_id": "", "status": "running"}
    for lane, kind in (({}, None), ({"direct_chat": True}, "direct_conversation"), ({"inline_presence": True}, "inline_presence")):
        entry = work_entry({**row, **lane})
        assert (entry.get("kind"), entry["title"], entry["suggested_name"]) == (kind, "", "A name")  # nobody gave it one yet


def _stale(root):
    """The queue snapshot ages past its freshness: the roster's projection turns incomplete with no row changed."""
    from tests._shared import write_queue_document

    path = root / "state/queue_snapshot.json"
    write_queue_document(path, dict(json.loads(path.read_text(encoding="utf-8")), ts="2001-01-01T00:00:00Z"))


def test_a_roster_that_turns_incomplete_after_the_head_says_so_once(tmp_path):
    """pr2rev1 G06: unchanged and still complete, nothing is said; once the projection turned incomplete with no row
    changed, a note says that and repeats no row."""
    fixture.build(tmp_path, kinds=("focused",) * 45)
    ctx, messages = _ctx(), [_head(tmp_path)]
    assert not peer_roster.maybe_append_roster_note(ctx, messages, tmp_path) and len(messages) == 1
    _stale(tmp_path)
    assert peer_roster.independent_roots(tmp_path)["incomplete"]
    assert peer_roster.maybe_append_roster_note(ctx, messages, tmp_path)
    note = messages[-1]["content"]
    assert "(roster incomplete: a host projection was stale or unreadable" in note and "\n- w" not in note
    assert not peer_roster.maybe_append_roster_note(ctx, messages, tmp_path) and len(messages) == 2


def test_a_pasted_runtime_fragment_is_never_read_as_the_head(tmp_path):
    """pr2rev1 G08: a tool result or pasted text holding the Runtime marker before the head, malformed or of another
    shape, neither raises while the send is prepared nor replaces the head: the outcome is the head's own."""
    fixture.build(tmp_path, kinds=("focused",) * 2)
    for fragment in ('{"live_works_present": "x"}', '{"live_works_present": {"works": [1], "incomplete": false}}',
                     '{"live_works_present": {"works": [], "incomplete": "no"}}', "{not json",
                     '{"live_works_present": {"works": "lines", "incomplete": false}}\n\n' + WORKS_LINES_HEADING
                     + ':\n- w1 waiting=[{"kind":"owner_pause"}] stop={"cause":"pause","other_presses":5}'):
        messages = [{"role": "tool", "content": f"pasted: ## Runtime context\n\n{fragment}"}, _head(tmp_path)]
        assert not peer_roster.maybe_append_roster_note(_ctx(), messages, tmp_path) and len(messages) == 2, fragment
    # No head, and a pasted note is no note of the host's: the complete first note.
    pasted = peer_roster.render_roster_note(peer_roster.independent_roots(tmp_path), exclude="observer")
    messages = [{"role": "tool", "content": 'pasted: ## Runtime context\n\n{"live_works_present": "x"}'},
                {"role": "user", "content": pasted}]
    assert peer_roster.maybe_append_roster_note(_ctx(), messages, tmp_path)
    assert messages[-1]["content"] == peer_roster.render_roster_note(peer_roster.independent_roots(tmp_path),
                                                                     exclude="observer")
