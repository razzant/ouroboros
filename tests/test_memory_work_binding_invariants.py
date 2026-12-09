"""Which gist tells which reply of mine (``memory_view_work.bind``): six properties over histories the host wrote.

A work can run in several attempts (a retry, a restart, a resume) and each finish leaves one gist. The view treats
a reply as told by a gist and, under a tight window, shows the gist's first sentence in its place, so a reply must
be told only by the gist of the attempt that said it.

Rows are written by the host's own writers: a reply by the chat record builder with the attempt its frame names
(``message_ingress.log_chat``), a finish as its terminal projection row (``terminal_projection._project_row``) over
the host's terminal fact (``terminal_time``) and reading stamp, its Main mirror as the completion row, a relay as
``owner_relay.publish_relay`` stores it. ``_before_gists`` and ``_before_bind`` are the binding this rule replaced,
verbatim: a row that records no attempt must still read exactly as it did (P4).
"""
from __future__ import annotations

import dataclasses

import pytest

from ouroboros import memory_floor as mf, memory_forms as forms, memory_view as mv, memory_view_work as work
from ouroboros.chat_chain import format_address, row_address
from tests import _memory_inventory_shared as shared

G1, G2 = "The first attempt found the cause. It stopped there.", "The second attempt shipped the fix. Tests pass."
WORDS = "I checked the release notes against the build and wrote down what differs, line by line. " * 5


class World:
    """One installation and the rows of one history, each kept under a name. ``stamped``: whether replies record
    their attempt (a row written before the rule does not); ``numbered``: whether a finish's fact names its attempt."""

    def __init__(self, root, *, stamped=True, numbered=True):
        self.root, self.rooms, self.stamped, self.numbered = root, shared.world(root), stamped, numbered
        self.rows, self.facts, self.clock = {}, {}, 0

    def _ts(self):
        self.clock += 1
        return f"2026-12-01T00:{self.clock:02d}:00+00:00"

    def project(self, task, room="alpha"):
        """``task`` lives in a Project room; its chat id."""
        from ouroboros.projects_registry import bind_task_to_project, list_reserved_projects
        from ouroboros.task_results import write_task_result

        chat = self.rooms[room]
        found = next(p for p in list_reserved_projects(self.root) if p["chat_id"] == chat)
        write_task_result(self.root, task, "running", chat_id=1, title=task)
        bind_task_to_project(self.root, task, found["id"], chat, origin={"absent": "system"})
        return chat

    def reply(self, name, task, *, attempt=None, chat=1):
        """A reply of ``task`` as the send seam stores it, with the attempt its frame named."""
        from supervisor.message_ingress import log_chat

        said = {"reply_attempt": attempt} if self.stamped and attempt is not None else {}
        self.rows[name] = log_chat("out", chat, 0, f"{name}: {WORDS}", ts=self._ts(), task_id=task,
                                   drive_root=self.root, require_write=True, **said)
        return self.rows[name]

    def _result(self, task, attempt, gist, chat, dated, fold_read):
        from ouroboros.memory_reading import finish_stamp
        from ouroboros.terminal_time import terminal_time_fact, terminal_time_patch

        result = {"status": "completed", "task_id": task, "root_task_id": task, "chat_id": chat,
                  "read_spans": finish_stamp({}),  # every finish carries its stamp; this work recorded nothing
                  **({"task_attempt": attempt, "started_at": self._ts()} if self.numbered and attempt is not None else {}),
                  **({"wake_summary": gist} if gist else {}), **({"fold_read": True} if fold_read else {})}
        fact = (terminal_time_patch({}, result, status="completed", task_id=task, observed_at=self._ts())["terminal_time"]
                if dated else terminal_time_fact(result))  # a recovered end: the host records its time unknown
        self.facts[task, attempt] = fact
        return {**result, "terminal_time": fact}

    def finish(self, name, task, *, attempt=None, gist="", chat=1, dated=True, fold_read=False):
        """The finish of one attempt as ``terminal_projection`` writes its row."""
        from ouroboros.project_dialogue import append_canonical_task_summary
        from ouroboros.terminal_projection import _project_row

        row = {**_project_row(task, self._result(task, attempt, gist, chat, dated, fold_read), {}, {"chat_id": chat}),
               "ts": self._ts()}
        assert append_canonical_task_summary(self.root, row)
        self.rows[name] = row
        return row

    def mirror(self, name, task, *, attempt, gist):
        """That finish's copy in Main, as the completion row keeps it (``project_dialogue``, ``_chat_record``)."""
        from supervisor.message_ingress import log_chat

        meta = {"role": "system", "system_type": "project_completion_summary", "status": "completed",
                "terminal_time": self.facts[task, attempt], "wake_summary": gist, "project_name": "Alpha",
                "task_name": task, "target_label": f"Alpha › {task}"}
        self.rows[name] = log_chat("system", 1, 0, f"Alpha › {task} · Done", ts=self._ts(), task_id=task,
                                   record_type="project_completion_summary", message_meta=meta,
                                   drive_root=self.root, require_write=True)
        return self.rows[name]

    def relay(self, name, sender, target, *, quoted=None, summary="", **said):
        """A note ``sender`` passed to ``target``, as ``owner_relay.publish_relay`` stores its row."""
        from ouroboros.owner_relay import KIND_RELAY, owner_quote, relay_envelope
        from supervisor.message_ingress import log_chat

        quotes = [owner_quote(self.root, quoted)] if quoted else []
        self.rows[name] = log_chat(
            "out", 1, 0, f"{name}: a note for this work. {WORDS}", ts=self._ts(), task_id=target,
            record_type=KIND_RELAY, client_message_id=f"relay:{name}:{target}",
            message_meta={"relay": {**relay_envelope(name, quotes, chat_id=1, summary=summary),
                                    "sender": {"task_id": sender}, "target": {"task_id": target}}},
            drive_root=self.root, require_write=True, **said)
        return self.rows[name]

    def owner(self, name, text):
        from ouroboros import dialogue_store as ds

        self.rows[name] = {"chat_id": 1, "direction": "in", "ts": self._ts(), "client_message_id": name, "text": text}
        ds.append(self.root, "chat", self.rows[name])
        return self.rows[name]

    def address(self, name):
        return format_address(row_address(self.rows[name]))

    def view(self, chat=1):
        """An integrating focus in room ``chat``: its own room and its other conversations."""
        return mv.capture_memory_view(self.root, {"id": "reader001", "chat_id": chat}, dataclasses.replace(
            mv.ROLE_DEFAULTS["integrator"], room_id=str(chat)))

    def before(self, chat=1):
        """The same rows as the binding before this rule read them."""
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(work, "gists", _before_gists)
            patch.setattr(work, "bind", _before_bind)
            return self.view(chat)


def _before_gists(by_room, format_address, *other_sources):
    found = {}
    for room, entries in (pair for source in (by_room, *other_sources) for pair in source.items()):
        for address, meta, pos in entries:
            task = str(meta.get("task_id") or "")
            if task and meta.get("wake_summary") and pos >= found.get(task, {}).get("pos", -1):
                found[task] = {"summary": str(meta["wake_summary"]), "ts": meta.get("ts") or "",
                               "room_id": room, "address": format_address(address), "pos": pos}
    return found


def _before_bind(room, groups, summaries):
    rooms = ([room] if room else []) + [r for g in groups for r in g["rooms"]]
    for item in rooms:
        for word in item.get("lane1", item.get("words", ())):
            if word.get("kind") != "ouroboros":
                continue
            if word.get("owner_quoted"):
                word["work_id"] = "relay:" + word["address"]
                continue
            gist = summaries.get(word.get("task_id"))
            if word.get("relay_summary"):
                gist = {"summary": word["relay_summary"], "ts": word["ts"],
                        "room_id": item["room_id"], "address": word["address"]}
                word["work_id"] = "relay:" + word["address"]
            else:
                word["work_id"] = word.get("task_id", "")
            if gist:
                word["gist"] = dict(gist)
        for task in item.get("lane2", item.get("tasks", ())):
            if gist := summaries.get(task.get("task")):
                task["gist"] = dict(gist)


def _mine(snapshot):
    """Every reply of mine the view holds, by address: in this room and in my other conversations."""
    held = [*(snapshot.room or {}).get("lane1", ()),
            *(word for group in snapshot.conversations for room in group["rooms"] for word in room["words"])]
    return {word["address"]: word for word in held if word["kind"] == "ouroboros"}


def _told(snapshot, world):
    """``{row name: (the gist that tells it or None, its established mark)}`` of the replies this view holds."""
    mine = _mine(snapshot)
    return {name: ((mine[at].get("gist") or {}).get("summary"), (mine[at].get("gist") or {}).get("established"))
            for name in world.rows if (at := world.address(name)) in mine}


def _tasks(snapshot):
    held = [*(snapshot.room or {}).get("lane2", ()),
            *(task for group in snapshot.conversations for room in group["rooms"] for task in room["tasks"])]
    return {task["task"]: task for task in held if task.get("task")}


def _unmarked(gist):
    """A bound gist without the mark this rule adds: what the binding before it bound."""
    return {key: value for key, value in (gist or {}).items() if key != "established"}


def _stage_levels(snapshot):
    """The view at each ordinary stage of the walk: every form of the stages so far, as the floor selects them."""
    listed = forms.list_elements(snapshot)
    stages = snapshot.__dict__["_form_stages"]
    levels, taken = [mv.FULL_VIEW], set()
    for stage in (name for name in forms.STAGES if name in forms.ORDINARY_STAGES):
        taken |= {(step, ident) for step, ident, *_ in listed if stages[step, ident] == stage}
        chosen = forms.normalized(taken)
        levels.append(mv.FloorLevel(tuple((step, ids) for step in forms.LADDER if (ids := tuple(
            ident for at, ident, *_ in listed if at == step and (step, ident) in chosen)))))
    return levels


def _drawn(snapshot, level, note=""):
    return mv.render_story(snapshot, level) + "\n" + mv.render_room(snapshot, level, floor_note=note)


def _fit(snapshot, mode, window):
    return mf.render_view_for_mode(snapshot, mode=mode, owner_mode=mode, window_tokens=window, known_window=True,
                                   output_reserve=1_000, ratio=1.0, non_memory_tokens=0)


# --- the histories: each returns {reply: the gist that tells it or None}, {task: its newest gist} -----------------

def one_attempt(world):
    world.reply("a1", "solo", attempt=1)
    world.reply("a2", "solo", attempt=1)
    world.finish("end", "solo", attempt=1, gist=G1)
    return {"a1": G1, "a2": G1}, {"solo": G1}


def retry(world):
    world.reply("a1", "twice", attempt=1)
    world.finish("end1", "twice", attempt=1, gist=G1)
    world.reply("b1", "twice", attempt=2)
    world.finish("end2", "twice", attempt=2, gist=G2)
    return {"a1": G1, "b1": G2}, {"twice": G2}


def direct_turn_then_retry(world):
    world.reply("a1", "direct", attempt=0)  # a first direct turn is attempt 0: an attempt like any other
    world.finish("end0", "direct", attempt=0, gist=G1)
    world.reply("b1", "direct", attempt=1)
    world.finish("end1", "direct", attempt=1, gist=G2)
    return {"a1": G1, "b1": G2}, {"direct": G2}


def first_attempt_left_no_gist(world):
    world.reply("a1", "silent", attempt=1)
    world.finish("end1", "silent", attempt=1)
    world.reply("b1", "silent", attempt=2)
    world.finish("end2", "silent", attempt=2, gist=G2)
    return {"a1": None, "b1": G2}, {"silent": G2}


def correction_between_attempts(world):
    world.reply("a1", "fixed", attempt=1)
    world.finish("end1", "fixed", attempt=1, gist=G1)
    world.reply("correction", "fixed", attempt=1)  # said by attempt 1 and stored after its finish
    world.reply("b1", "fixed", attempt=2)
    world.finish("end2", "fixed", attempt=2, gist=G2)
    return {"a1": G1, "correction": None, "b1": G2}, {"fixed": G2}


def reply_between_finish_and_mirror(world):
    chat = world.project("mirrored")
    world.reply("a1", "mirrored", attempt=1, chat=chat)
    world.finish("end", "mirrored", attempt=1, gist=G1, chat=chat)
    world.reply("late", "mirrored", attempt=1, chat=chat)
    world.mirror("copy", "mirrored", attempt=1, gist=G1)
    return {"a1": G1, "late": None}, {"mirrored": G1}


def dated_then_recovered(world):
    world.reply("a1", "crashed", attempt=1)
    world.finish("end1", "crashed", attempt=1, gist=G1)
    world.reply("b1", "crashed", attempt=2)
    world.finish("end2", "crashed", attempt=2, gist=G2, dated=False)
    return {"a1": G1, "b1": G2}, {"crashed": G2}


def recovered_finish_names_no_attempt(world):
    world.reply("a1", "lost", attempt=1)
    world.finish("end1", "lost", attempt=1, gist=G1)
    world.reply("b1", "lost", attempt=2)
    world.finish("end2", "lost", gist=G2, dated=False)  # a recovered row that kept no attempt: nobody's own finish
    return {"a1": G1, "b1": None}, {"lost": G2}


def fold_read_finish(world):
    world.reply("a1", "reader", attempt=1)
    world.finish("end1", "reader", attempt=1, gist=G1, fold_read=True)
    world.reply("b1", "reader", attempt=2)
    world.finish("end2", "reader", attempt=2, gist=G2, fold_read=True)
    return {"a1": G1, "b1": G2}, {"reader": G2}


HISTORIES = [one_attempt, retry, direct_turn_then_retry, first_attempt_left_no_gist, correction_between_attempts,
             reply_between_finish_and_mirror, dated_then_recovered, recovered_finish_names_no_attempt,
             fold_read_finish]


def _foci(world):
    """The history's own room, then a room that sees it among my other conversations."""
    return world.rows["a1"]["chat_id"], world.rooms["beta"]


# --- P1, P2, P5, P6: replies that recorded their attempt -------------------------------------------------------

@pytest.mark.parametrize("history", HISTORIES, ids=lambda history: history.__name__)
def test_a_reply_is_told_only_by_the_gist_of_its_own_attempts_finish_written_after_it(tmp_path, history):
    """P1: a reply that recorded its attempt takes the gist of the finish of that task and attempt, written after it,
    and no other (``established``). P2: written after that finish, or with no gist on it, the reply is untold. P5: a
    finish and its Main mirror are one finish, so a reply between them comes after it. P6: the task line tells the
    task's newest gist. One rule in this room and among my other conversations."""
    world = World(tmp_path)
    replies, tasks = history(world)
    for chat in _foci(world):
        snapshot = world.view(chat)
        assert {name: _told(snapshot, world)[name] for name in replies} == {
            name: (gist, True if gist else None) for name, gist in replies.items()}
        for task, gist in tasks.items():
            line = _tasks(snapshot)[task]
            assert line["gist"]["summary"] == gist and work.first_sentence(gist) in line["line"]


def test_each_gist_is_drawn_at_its_own_attempts_replies(tmp_path):
    """P1 as the mind reads it: where replies yield to tellings, each attempt's gist stands at that attempt's replies."""
    world = World(tmp_path)
    retry(world)
    world.reply("later", "other")  # the room's last reply of mine stays whole: let it be another work's
    here = world.view(1)
    text = _drawn(here, mf.ordinary_level(here))
    lines = {name: next(line for line in text.splitlines() if line.startswith(f"[{world.address(name)}; work twice]"))
             for name in ("a1", "b1")}
    assert f"«{G1}»" in lines["a1"] and f"«{G2}»" in lines["b1"]
    there = world.view(world.rooms["beta"])
    far = _drawn(there, mf.ordinary_level(there))
    assert far.count(f"«{work.first_sentence(G1)}»") == far.count(f"«{work.first_sentence(G2)}»") == 1
    assert not any(world.rows[name]["text"] in shown for name in ("a1", "b1") for shown in (text, far))


@pytest.mark.parametrize("history, untold", [(first_attempt_left_no_gist, "a1"), (correction_between_attempts, "correction")],
                         ids=["attempt without a gist", "after its attempt's finish"])
def test_a_reply_no_gist_tells_stays_whole_through_every_ordinary_stage(tmp_path, history, untold):
    """P2 as the mind reads it: such a reply is not replaced by another attempt's sentence at any ordinary stage,
    here or among my other conversations, while its work's told reply is."""
    world = World(tmp_path)
    history(world)
    world.reply("later", "other")
    for chat in _foci(world):
        snapshot = world.view(chat)
        levels = _stage_levels(snapshot)
        assert all(world.rows[untold]["text"] in _drawn(snapshot, level) for level in levels)
        assert world.rows["b1"]["text"] not in _drawn(snapshot, levels[-1])


# --- P3: relays ------------------------------------------------------------------------------------------------

def test_a_relay_records_no_attempt_and_reads_as_before_beside_replies_that_do(tmp_path):
    """P3: a relay's row is its receiver's and records no attempt, whatever its caller passes. One quoting my human
    has no gist, one with its own line is told by that line alone, one without keeps its sender's newest gist, each
    exactly as before; the sender's and the receiver's own replies keep their own attempts' gists beside them."""
    world = World(tmp_path)
    world.reply("t1", "teller", attempt=1)
    world.finish("tend1", "teller", attempt=1, gist=G1)
    world.reply("t2", "teller", attempt=2)
    limit = world.owner("limit", "Do not touch the invoices until Friday.")
    world.relay("quoting", "teller", "receiver", quoted=limit, summary="Passed on a limit.")
    world.relay("captioned", "teller", "receiver", summary="Told the receiver where the notes are.")
    world.relay("bare", "teller", "receiver")
    world.relay("stamped", "teller", "receiver", reply_attempt=2)  # a caller passing its sender's attempt
    world.finish("tend2", "teller", attempt=2, gist=G2)
    world.reply("r1", "receiver", attempt=1)
    world.finish("rend", "receiver", attempt=1, gist="The receiver finished. Nothing else.")
    assert "reply_attempt" not in world.rows["stamped"]
    for chat in (1, world.rooms["beta"]):
        told, mine, before = _told(world.view(chat), world), _mine(world.view(chat)), _mine(world.before(chat))
        assert told["quoting"] == (None, None) and told["captioned"] == ("Told the receiver where the notes are.", False)
        assert told["bare"] == told["stamped"] == (G2, False)
        assert (told["t1"], told["t2"]) == ((G1, True), (G2, True))
        assert told["r1"] == ("The receiver finished. Nothing else.", True)
        for name in ("quoting", "captioned", "bare", "stamped"):
            now, was = mine[world.address(name)], before[world.address(name)]
            assert now["work_id"] == was["work_id"] and "reply_attempt" not in now
            assert _unmarked(now.get("gist")) == (was.get("gist") or {})
    # A row another writer stamped is still a relay: its sender's attempt never binds it.
    assert "reply_attempt" not in work.speech_facts({**world.rows["bare"], "reply_attempt": 1}, {"kind": "ouroboros"})


# --- P4: rows that recorded no attempt -------------------------------------------------------------------------

@pytest.mark.parametrize("numbered", [True, False], ids=["finishes name their attempt", "finishes name none"])
@pytest.mark.parametrize("history", HISTORIES, ids=lambda history: history.__name__)
def test_rows_without_an_attempt_read_exactly_as_before_and_are_never_established(tmp_path, history, numbered):
    """P4: a reply written before the rule records no attempt (its finish may name its own). It is told as before
    and marked not established, and the view draws the same text at every ordinary stage and in every mode, roomy
    and tight."""
    world = World(tmp_path, stamped=False, numbered=numbered)
    history(world)
    assert not any("reply_attempt" in row for row in world.rows.values())
    for chat in (1, world.rooms["alpha"], world.rooms["beta"]):
        now, was = world.view(chat), world.before(chat)
        assert _mine(now).keys() == _mine(was).keys()
        for address, word in _mine(now).items():
            old = _mine(was)[address]
            assert word.get("work_id") == old.get("work_id") and _unmarked(word.get("gist")) == (old.get("gist") or {})
            assert ("gist" in word) == ("gist" in old) and (word.get("gist") or {"established": False})["established"] is False
        assert {name: task.get("gist") for name, task in _tasks(now).items()} == {
            name: task.get("gist") for name, task in _tasks(was).items()}
        levels = _stage_levels(now)
        assert levels == _stage_levels(was) and len(set(levels)) > 1
        assert all(_drawn(now, level) == _drawn(was, level) for level in levels)
        whole = mf.tokens_of(mv.story_chars(now)) + mf.tokens_of(mv.room_chars(now))
        for mode in ("max", "low", "nano"):
            cut = 0
            for window in (10**7, *range(whole + 2_000, whole + 800, -200)):
                fit, old = _fit(now, mode, window), _fit(was, mode, window)
                assert (fit.level, fit.note) == (old.level, old.note)
                assert _drawn(now, fit.level, fit.note) == _drawn(was, old.level, old.note)
                cut += bool(fit.level.addressed)
            assert cut  # the sweep reaches windows that take forms: the tight views were compared too


def test_readers_that_number_rows_do_not_read_a_replys_attempt(tmp_path):
    """A body that does not know the field ignores it: the readers that number a chat row (history's terminal
    carriers, ``project_completion_facts``) read ``task_attempt`` and a finish's witness, never ``reply_attempt``."""
    from ouroboros.project_completion_facts import matches_history_attempt, recorded_attempt

    row = World(tmp_path).reply("a1", "solo", attempt=3)
    assert row["reply_attempt"] == 3 and "task_attempt" not in row
    assert recorded_attempt(row) is None and matches_history_attempt(row, 7) is True
