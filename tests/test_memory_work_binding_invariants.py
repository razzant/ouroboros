"""Which gist tells which reply of mine (``memory_view_work.bind``), and what a reply's recorded attempt proves.

A work can run in several attempts (a retry, a restart, a resume) and each finish leaves one gist. The view treats
a reply as told by its work's newest gist and, under a tight window, shows the gist's first sentence in its place.
A reply now records the attempt that wrote its words; that changes no telling and no drawing at any stage or mode.
It only marks a word's copy of its gist ``established`` (True, else no mark: never a negative fact) when the gist
provably tells it: the gist is the finish of the reply's own attempt, that finish's own terminal row (never its Main
mirror) proves the sentence staged by that attempt (``wake_summary_own``), was read here and written after the reply.
A page or a telling can take the finish row and leave the reply open: the reply still stands by that gist (P7).

Rows are written by the host's own writers: a reply by the chat record builder with the attempt its frame names
(``message_ingress.log_chat``), a finish as its terminal projection row (``terminal_projection._project_row``) over
the host's terminal fact (``terminal_time``) and reading stamp, its Main mirror as the completion row, a relay as
``owner_relay.publish_relay`` stores it, a sealed finish as a published page covers it. ``_before_gists`` and
``_before_bind`` are the target's binding, verbatim but for the row's number beside its address: every history whose newest finish is
open, stamped or not, must read exactly as it did (P4).
"""
from __future__ import annotations

import dataclasses

import pytest

from ouroboros import dialogue_store as ds
from ouroboros import memory_floor as mf
from ouroboros import memory_forms as forms
from ouroboros import memory_inventory as inv
from ouroboros import memory_sealing
from ouroboros import memory_view as mv
from ouroboros import memory_view_work as work
from ouroboros.chat_chain import format_address, row_address
from ouroboros.memory_view_rows import row_facts
from tests import _memory_inventory_shared as shared

G1, G2 = "The first attempt found the cause. It stopped there.", "The second attempt shipped the fix. Tests pass."
WORDS = "I checked the release notes against the build and wrote down what differs, line by line. " * 5
THREAD = {"provider": "github", "account_id": "me", "conversation_id": "repo.1", "thread_id": "i1"}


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

    def _result(self, task, attempt, gist, chat, dated, fold_read, read, own=False):
        from ouroboros.memory_reading import finish_stamp
        from ouroboros.terminal_time import terminal_time_fact, terminal_time_patch

        stamp = finish_stamp({})  # every finish carries its stamp; a work that recorded nothing counts nothing
        if read:  # the work was shown that row of its room whole: its fold stands for it
            at = next(pos for address, _meta, pos in inv.open_room_rows(self.root, chat)
                      if format_address(address) == self.address(read))
            stamp.update(room=str(chat), spans=[[at, at]])
        result = {"status": "completed", "task_id": task, "root_task_id": task, "chat_id": chat, "read_spans": stamp,
                  **({"task_attempt": attempt, "started_at": self._ts()} if self.numbered and attempt is not None else {}),
                  **({"wake_summary": gist} if gist else {}), **({"wake_summary_own": True} if gist and own else {}),
                  **({"fold_read": True} if fold_read else {})}
        fact = (terminal_time_patch({}, result, status="completed", task_id=task, observed_at=self._ts())["terminal_time"]
                if dated else terminal_time_fact(result))  # a recovered end: the host records its time unknown
        self.facts[task, attempt] = fact
        return {**result, "terminal_time": fact}

    def finish(self, name, task, *, attempt=None, gist="", chat=1, dated=True, fold_read=False, read="", own=True, **stamp):
        """The finish of one attempt as ``terminal_projection`` writes its row; ``read``: a row it was shown whole;
        ``own``: the attempt that staged the gist's sentence is this one (``wake_summary_own``: a finish_task of the
        attempt that finishes); False, a sentence carried from another attempt or written before the rule; ``stamp``:
        a place's own fields on the row."""
        from ouroboros.project_dialogue import append_canonical_task_summary
        from ouroboros.terminal_projection import _project_row

        result = self._result(task, attempt, gist, chat, dated, fold_read, read, own)
        row = {**_project_row(task, result, {}, {"chat_id": chat}), "ts": self._ts(), **stamp}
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

    def relay(self, name, sender, target, *, quoted=(), summary="", chat=1, **said):
        """A note ``sender`` passed to ``target``, as ``owner_relay.publish_relay`` stores its row; ``quoted``: a row of my
        human's or several."""
        from ouroboros.owner_relay import KIND_RELAY, owner_quote, relay_envelope
        from supervisor.message_ingress import log_chat

        quotes = [owner_quote(self.root, row) for row in ([quoted] if isinstance(quoted, dict) else quoted)]
        self.rows[name] = log_chat(
            "out", chat, 0, f"{name}: a note for this work. {WORDS}", ts=self._ts(), task_id=target,
            record_type=KIND_RELAY, client_message_id=f"relay:{name}:{target}",
            message_meta={"relay": {**relay_envelope(name, quotes, chat_id=chat, summary=summary),
                                    "sender": {"task_id": sender}, "target": {"task_id": target}}},
            drive_root=self.root, require_write=True, **said)
        return self.rows[name]

    def seal(self, first, last):
        """A page of the room holding ``first`` .. ``last`` covers them: they are sealed, no longer open rows."""
        from ouroboros.chronicle_store import ChronicleStore
        from ouroboros.tools.chronicle import page_covers

        room = str(self.rows[first]["chat_id"])
        covers = page_covers(self.root, room, from_addr=self.address(first), to_addr=self.address(last))["covers"]
        made = ChronicleStore(self.root).publish_page(room_id=room, text="The work and its finish.", covers=covers,
                                                      author=shared.MIND)
        assert made.ok
        return made.record["id"]

    def tell(self, name):
        """A telling takes exactly that row, as ``seal(name, name)`` does by a page."""
        from ouroboros.chronicle_store import ChronicleStore

        row = self.rows[name]
        made = ChronicleStore(self.root).publish_telling(
            room_id=str(row["chat_id"]), text="The work and its finish.", author=shared.MIND,
            rooms={str(row["chat_id"]): [row_address(row)["row_sha256"]]})
        assert made.ok
        return made.record["id"]

    def deliver(self, name, task, chat):
        """A reply of ``task`` in a place, as its receipt names it: by the delivery's own origin, with no attempt."""
        self.rows[name] = shared.msg(self._ts(), f"{name}: {WORDS}", chat_id=chat, direction="out", type="presence_delivery",
                                     source="presence:github", transport={
                                         **THREAD, "delivery": {"state": "delivered"}, "origin": {"kind": "automatic", "task_id": task}})
        ds.append(self.root, "chat", self.rows[name])

    def system(self, name, kind, chat, **fields):
        """A host's or a program's row: a work's notice (``task_id``), a skill's note."""
        self.rows[name] = shared.msg(self._ts(), "One helper process was stopped.", chat_id=chat, direction="system",
                                     type=kind, **fields)
        ds.append(self.root, "chat", self.rows[name])

    def owner(self, name, text, chat=1):
        self.rows[name] = {"chat_id": chat, "direction": "in", "ts": self._ts(), "client_message_id": name, "text": text}
        ds.append(self.root, "chat", self.rows[name])
        return self.rows[name]

    def address(self, name):
        return format_address(row_address(self.rows[name]))

    def view(self, chat=1, role="integrator", **fields):
        """An integrating focus in room ``chat``: its own room and its other conversations."""
        return mv.capture_memory_view(self.root, {"id": "reader001", "chat_id": chat}, dataclasses.replace(
            mv.ROLE_DEFAULTS[role], room_id=str(chat), **fields))

    def before(self, chat=1):
        """The same rows as the binding before this rule read them (it had no proofs to return or read)."""
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(work, "gists", lambda *sources: (_before_gists(*sources), {}))
            patch.setattr(work, "bind", lambda room, groups, summaries, _proofs: _before_bind(room, groups, summaries))
            return self.view(chat)


def _before_gists(by_room, format_address, *other_sources):
    found = {}
    for room, entries in (pair for source in (by_room, *other_sources) for pair in source.items()):
        for address, meta, pos in entries:
            task = str(meta.get("task_id") or "")
            if task and meta.get("wake_summary") and pos >= found.get(task, {}).get("pos", -1):
                found[task] = {"summary": str(meta["wake_summary"]), "ts": meta.get("ts") or "",
                               "room_id": room, "address": format_address(address), "pos": pos, **row_facts(address, room)}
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
    """``{row name: (the gist that tells it or None, whether it is established)}`` of the replies this view holds;
    the mark is sparse (True, or absent), never False."""
    mine = _mine(snapshot)
    assert all((word.get("gist") or {}).get("established", True) is True for word in mine.values())
    return {name: ((mine[at].get("gist") or {}).get("summary"), "established" in (mine[at].get("gist") or {}))
            for name in world.rows if (at := world.address(name)) in mine}


def _tasks(snapshot):
    held = [*(snapshot.room or {}).get("lane2", ()),
            *(task for group in snapshot.conversations for room in group["rooms"] for task in room["tasks"])]
    return {task["task"]: task for task in held if task.get("task")}


def _place():
    """The room of ``THREAD``, where a delivery of mine lands."""
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import presence_chat_id

    return presence_chat_id(conversation_key(*THREAD.values()))


def _unmarked(gist):
    """A bound gist without the mark and the attempt this rule adds: what the binding before it bound."""
    return {key: value for key, value in (gist or {}).items() if key not in ("established", "finish_attempt")}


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


# --- the histories: each returns {reply: whether its gist is established}, {task: its newest gist} -------------

def one_attempt(world):
    world.reply("a1", "solo", attempt=1)
    world.reply("a2", "solo", attempt=1)
    world.finish("end", "solo", attempt=1, gist=G1)
    return {"a1": True, "a2": True}, {"solo": G1}


def retry(world):
    world.reply("a1", "twice", attempt=1)
    world.finish("end1", "twice", attempt=1, gist=G1)
    world.reply("b1", "twice", attempt=2)
    world.finish("end2", "twice", attempt=2, gist=G2)
    return {"a1": False, "b1": True}, {"twice": G2}


def direct_turn_then_retry(world):
    world.reply("a1", "direct", attempt=0)  # a first direct turn is attempt 0: an attempt like any other
    world.finish("end0", "direct", attempt=0, gist=G1)
    world.reply("b1", "direct", attempt=1)
    world.finish("end1", "direct", attempt=1, gist=G2)
    return {"a1": False, "b1": True}, {"direct": G2}


def first_attempt_left_no_gist(world):
    world.reply("a1", "silent", attempt=1)
    world.finish("end1", "silent", attempt=1)
    world.reply("b1", "silent", attempt=2)
    world.finish("end2", "silent", attempt=2, gist=G2)
    return {"a1": False, "b1": True}, {"silent": G2}


def correction_between_attempts(world):
    world.reply("a1", "fixed", attempt=1)
    world.finish("end1", "fixed", attempt=1, gist=G1)
    world.reply("correction", "fixed", attempt=1)  # said by attempt 1 and stored after its finish
    world.reply("b1", "fixed", attempt=2)
    world.finish("end2", "fixed", attempt=2, gist=G2)
    return {"a1": False, "correction": False, "b1": True}, {"fixed": G2}


def reply_between_finish_and_mirror(world):
    chat = world.project("mirrored")
    world.reply("a1", "mirrored", attempt=1, chat=chat)
    world.finish("end", "mirrored", attempt=1, gist=G1, chat=chat)
    world.reply("late", "mirrored", attempt=1, chat=chat)
    world.mirror("copy", "mirrored", attempt=1, gist=G1)  # the newest gist row, written after ``late``
    return {"a1": True, "late": False}, {"mirrored": G1}


def sealed_finish_open_mirror(world):
    """A page seals the Project work through its finish; the late reply and the Main mirror stay open."""
    chat = world.project("paged")
    world.reply("a1", "paged", attempt=1, chat=chat)
    world.finish("end", "paged", attempt=1, gist=G1, chat=chat)
    world.reply("late", "paged", attempt=1, chat=chat)
    world.mirror("copy", "paged", attempt=1, gist=G1)
    world.reply("after", "unrelated", chat=chat)
    world.seal("a1", "end")
    return {"late": False}, {"paged": G1}


def dated_then_recovered(world):
    world.reply("a1", "crashed", attempt=1)
    world.finish("end1", "crashed", attempt=1, gist=G1)
    world.reply("b1", "crashed", attempt=2)
    world.finish("end2", "crashed", attempt=2, gist=G2, dated=False)
    return {"a1": False, "b1": True}, {"crashed": G2}


def recovered_finish_names_no_attempt(world):
    world.reply("a1", "lost", attempt=1)
    world.finish("end1", "lost", attempt=1, gist=G1)
    world.reply("b1", "lost", attempt=2)
    world.finish("end2", "lost", gist=G2, dated=False)  # a recovered row that kept no attempt: nobody's own finish
    return {"a1": False, "b1": False}, {"lost": G2}


def fold_read_finish(world):
    world.reply("a1", "reader", attempt=1)
    world.finish("end1", "reader", attempt=1, gist=G1, fold_read=True)
    world.reply("b1", "reader", attempt=2)
    world.finish("end2", "reader", attempt=2, gist=G2, fold_read=True)
    return {"a1": False, "b1": True}, {"reader": G2}


def fold_read_then_retry(world):
    """Attempt 1 folds a row it really read; attempt 2 retries and finishes without a fold."""
    world.reply("read", "another")
    world.reply("a1", "rereader", attempt=1)
    world.finish("end1", "rereader", attempt=1, gist=G1, fold_read=True, read="read")
    world.reply("b1", "rereader", attempt=2)
    world.finish("end2", "rereader", attempt=2, gist=G2)
    return {"a1": False, "b1": True}, {"rereader": G2}


def paused_direct_turn(world):
    """A direct turn paused and resumed: its replies before the pause recorded 0, the pause renumbered the resumed
    turn and its one finish records 1 (``budget_pause``, ``events_budget``)."""
    world.reply("a1", "resumed", attempt=0)
    world.reply("b1", "resumed", attempt=1)
    world.finish("end", "resumed", attempt=1, gist=G1)
    return {"a1": False, "b1": True}, {"resumed": G1}


def presence_reply_after_its_finish(world):
    """A v0 Presence turn logs its reply after its finish row (``finish_turn`` after ``handle_task``)."""
    world.finish("end", "presence-turn", attempt=0, gist=G1)
    world.reply("a1", "presence-turn", attempt=0)
    return {"a1": False}, {"presence-turn": G1}


def carried_gist(world):
    """Attempt 2 publishes a finish whose sentence attempt 1 staged (a saved selection resumed): its terminal proves
    the gist nobody's own, so it establishes no reply, of either attempt."""
    world.reply("a1", "carried", attempt=1)
    world.reply("b1", "carried", attempt=2)
    world.finish("end2", "carried", attempt=2, gist=G2, own=False)
    return {"a1": False, "b1": False}, {"carried": G2}


def finish_proves_nothing(world):
    """One attempt, whose finish recorded no proof that it staged its sentence (an older body's finish): unknown is
    not established."""
    world.reply("a1", "unproven", attempt=1)
    world.finish("end1", "unproven", attempt=1, gist=G1, own=False)
    return {"a1": False}, {"unproven": G1}


def mixed(world):
    """A reply written before the rule, then numbered replies, then a retry."""
    world.reply("legacy", "mixed")  # an older body's row: no attempt
    world.reply("a1", "mixed", attempt=1)
    world.finish("end1", "mixed", attempt=1, gist=G1)
    world.reply("b1", "mixed", attempt=2)
    world.finish("end2", "mixed", attempt=2, gist=G2)
    return {"legacy": False, "a1": False, "b1": True}, {"mixed": G2}


HISTORIES = [one_attempt, retry, direct_turn_then_retry, first_attempt_left_no_gist, correction_between_attempts,
             reply_between_finish_and_mirror, sealed_finish_open_mirror, dated_then_recovered,
             recovered_finish_names_no_attempt, fold_read_finish, fold_read_then_retry, paused_direct_turn,
             presence_reply_after_its_finish, carried_gist, finish_proves_nothing, mixed]
# The cross-mode comparison (P4) is costly: a representative set of shapes (a retry, a mirror read open and sealed,
# a carried gist, replies written before the rule beside numbered ones) keeps it focused.
DRAWN_HISTORIES = [retry, reply_between_finish_and_mirror, sealed_finish_open_mirror, carried_gist, mixed]


def _foci(world, replies):
    """The history's own room, then a room that sees it among my other conversations."""
    return world.rows[next(iter(replies))]["chat_id"], world.rooms["beta"]


# --- P1, P2, P6: what a reply's recorded attempt proves --------------------------------------------------------

@pytest.mark.parametrize("history", HISTORIES, ids=lambda history: history.__name__)
def test_a_gist_is_established_only_for_a_reply_of_its_own_attempt_its_own_finish_read_after_it(tmp_path, history):
    """P1: a reply's gist is ``established`` exactly when the reply recorded attempt ``k``, its work's newest gist is
    the finish of ``k``, and that finish's own terminal row, read here, proves the sentence ``k``'s own and was
    written after the reply. P2: otherwise it is not (no mark), and the reply keeps the target's gist (P4 pins the
    gist itself). P6: the task line tells the work's newest gist. One rule in this room and among my other
    conversations."""
    world = World(tmp_path)
    replies, tasks = history(world)
    for chat in _foci(world, replies):
        snapshot = world.view(chat)
        told = _told(snapshot, world)
        assert {name: told[name] for name in replies} == {name: (tasks[world.rows[name]["task_id"]], established)
                                                         for name, established in replies.items()}
        for task, gist in tasks.items():
            line = _tasks(snapshot)[task]
            assert line["gist"]["summary"] == gist and work.first_sentence(gist) in line["line"]
            assert "established" not in line["gist"]  # a task line tells; only a word's copy is marked


# --- P5: a mirror is its finish, never where it was written ----------------------------------------------------

@pytest.mark.parametrize("history", [reply_between_finish_and_mirror, sealed_finish_open_mirror],
                         ids=lambda history: history.__name__)
def test_a_mirror_never_moves_where_its_finish_was_written(tmp_path, history):
    """P5: the Main mirror is written after the late reply and carries the newest gist; still only the finish's own
    terminal row says where the finish was written, and one a record holds, not given here, says nothing."""
    world = World(tmp_path)
    history(world)
    task = world.rows["late"]["task_id"]
    by_room = inv.open_rows_by_room(world.root)
    pos = {format_address(address): at for entries in by_room.values() for address, _meta, at in entries}
    summaries, proofs = work.gists(by_room, format_address)
    assert pos[world.address("copy")] > pos[world.address("late")] and summaries[task]["address"] == world.address("copy")
    assert proofs["told", task] == 1 and all(isinstance(key, str) for key in summaries)  # works only, proofs apart
    assert proofs.get(("written", task, 1)) == pos.get(world.address("end"))  # the own row, or none once sealed


# --- P3: relays ------------------------------------------------------------------------------------------------

def test_a_relay_records_no_attempt_and_reads_as_before_beside_replies_that_do(tmp_path):
    """P3: a relay's row is its receiver's and records no attempt, whatever its caller passes. One that alone holds my human's
    words here has no gist, one with its own line is told by that line alone, one without keeps its sender's newest gist,
    each exactly as before and never established; the sender's and receiver's own replies beside them are marked."""
    world = World(tmp_path)
    world.reply("t1", "teller", attempt=1)
    world.finish("tend1", "teller", attempt=1, gist=G1)
    world.reply("t2", "teller", attempt=2)
    limit = world.owner("limit", "Do not touch the invoices until Friday.", chat=world.rooms["alpha"])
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
        assert told["quoting"] == (None, False) and told["captioned"] == ("Told the receiver where the notes are.", False)
        assert told["bare"] == told["stamped"] == (G2, False)
        assert (told["t1"], told["t2"]) == ((G2, False), (G2, True))
        assert told["r1"] == ("The receiver finished. Nothing else.", True)
        for name in ("quoting", "captioned", "bare", "stamped"):
            now, was = mine[world.address(name)], before[world.address(name)]
            assert now["work_id"] == was["work_id"] and "reply_attempt" not in now
            assert _unmarked(now.get("gist")) == (was.get("gist") or {})
    # Once pages took every finish each still says what it said: a relay's words are its sender's or my human's.
    shown = {chat: _told(world.view(chat), world) for chat in (1, world.rooms["beta"])}
    for name in ("tend1", "tend2", "rend"):
        world.seal(name, name)
    assert {chat: _told(world.view(chat), world) for chat in shown} == shown
    # A row another writer stamped is still a relay: its sender's attempt never binds it.
    assert "reply_attempt" not in work.speech_facts({**world.rows["bare"], "reply_attempt": 1}, {"kind": "ouroboros"})


def test_a_relay_is_told_by_its_line_where_the_words_it_copies_stand_and_whole_where_it_alone_holds_them(tmp_path):
    """My human's words that a relay of mine quotes were said twice in a room that shows the message itself, and the copy
    stood whole before the talk. Where every quoted message stands in the same room the relay is a reply like any other and
    yields to its own line; the message stands by itself. Where one of them does not (said in another chat, told since, a
    source that names no row, a work that moved to a Project while they stayed in Main) it is their only copy there."""
    world = World(tmp_path)
    beta = world.project("moved", "beta")
    here = world.owner("here", "HERE: do not touch the invoices until Friday.")
    there = world.owner("there", "THERE: keep the brass keys with Mira.", chat=world.rooms["alpha"])
    for name, quoted, target in (("copies", here, "receiver"), ("brings", there, "receiver"), ("both", [here, there], "receiver"),
                                 ("travels", here, "moved")):
        world.relay(name, "teller", target, quoted=quoted, summary=f"{name} a limit.")
    said = {"copies": "copies a limit.", "brings": None, "both": None, "travels": None}

    def relays(chat=1):
        snapshot = world.view(chat)
        lane = {row["address"]: row for row in snapshot.room["lane1"]}
        return snapshot, {name: lane[world.address(name)] for name in said if world.address(name) in lane}
    main, held = relays()
    project, moved = relays(beta)
    assert set(held) == {"copies", "brings", "both"} and set(moved) == {"travels"}
    for name, row in {**held, **moved}.items():
        assert ((row.get("gist") or {}).get("summary"), "owner_quoted" in row) == (said[name], said[name] is None), name
        assert row["work_id"] == "relay:" + row["address"]
    # At the ordinary stages the copy yields to its line and the message stands once, by itself; the only copies stand whole.
    text = mv.render_room(main, mf.ordinary_level(main))
    assert text.count(here["text"]) == 3 and "«copies a limit.»" in text  # itself, beside THERE in the relay of both, and in the Project
    assert all(row["line"] in text for name, row in held.items() if name != "copies") and held["copies"]["line"] not in text
    assert moved["travels"]["line"] in mv.render_room(project, mf.ordinary_level(project))
    # Told, the message leaves the room: its copy is the only one left.
    world.tell("here")
    assert "owner_quoted" in relays()[1]["copies"] and "gist" not in relays()[1]["copies"]
    # A quote that names no row, and a view saved before the rows were listed, keep what they hold. So does a copy of a row
    # that stands here without its words: only named as delivered in another room, or lost to the store.
    unnamed = {**world.rows["copies"], "relay": {**world.rows["copies"]["relay"], "quotes": [{"text": here["text"]}]}}
    assert work.speech_facts(unnamed, {"kind": "ouroboros"})["owner_quoted"] == [""]
    stands, address = {"text_sha256": "f" * 64}, world.address("here")
    for row, quoted, kept in ((stands, [""], True), (stands, True, True), (stands, [address], False), (stands, [address, ""], True),
                              ({}, [address], False), ({**stands, "again": address}, [address], True), ({"text_sha256": ""}, [address], True)):
        words = [{"kind": "human", "owner_side": True, "address": address, **row},
                 {"kind": "ouroboros", "address": "row:1@r", "task_id": "t", "owner_quoted": quoted}]
        work.bind({"room_id": "1", "lane1": words}, (), {})
        assert ("owner_quoted" in words[1]) is kept, (row, quoted)


# --- P4: no view changes ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("rows", ["stamped", "unstamped, finishes name none"])
@pytest.mark.parametrize("history", DRAWN_HISTORIES, ids=lambda history: history.__name__)
def test_every_history_reads_exactly_as_on_the_target(tmp_path, history, rows):
    """P4: whether replies record their attempt or not (``mixed`` holds both), each word's work and gist (but for the
    mark), each task line's gist and the drawn text at every ordinary stage and in Max, Low and Nano, roomy and
    tight, are the target's binding's over the same stored rows. A word without a recorded attempt is never marked."""
    world = World(tmp_path, stamped=rows == "stamped", numbered=not rows.endswith("none"))
    history(world)
    for chat in sorted({1, world.rooms["alpha"], world.rooms["beta"], *(row["chat_id"] for row in world.rows.values())}):
        now, was = world.view(chat), world.before(chat)
        if not world.stamped:
            assert mv.snapshot_json(now) == mv.snapshot_json(was)
        assert _mine(now).keys() == _mine(was).keys()
        for address, word in _mine(now).items():
            old = _mine(was)[address]
            assert word.get("work_id") == old.get("work_id") and _unmarked(word.get("gist")) == (old.get("gist") or {})
            assert ("gist" in word) == ("gist" in old)
            assert "reply_attempt" in word or "established" not in (word.get("gist") or {})
        assert {name: _unmarked(task.get("gist")) for name, task in _tasks(now).items()} == {
            name: _unmarked(task.get("gist")) for name, task in _tasks(was).items()}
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


# --- P7: a record that took the finish row ---------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["page", "telling"])
@pytest.mark.parametrize("said, ended", [("main", "main"), ("project", "project"), ("place", "place"), ("place", "main")],
                         ids=["main", "project", "place", "place, finished in Main"])
def test_a_record_that_takes_only_the_finish_leaves_the_open_replies_their_gist(tmp_path, said, ended, kind):
    """P7: whoever writes a page or a telling was shown a finished work's replies by its gist alone, so the record can
    take the finish row and leave them open. They keep that gist, established as before, in their own room and among my
    other conversations, whichever room held the finish, and so does the work's line: at a start's gate no reply stands
    whole again and no block counts the work as one without a gist. The gist's address still reads the row.
    Withdrawing the record gives the view back; once a record takes the replies too, the work's line lets the gist go
    and can yield to a count."""
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext

    world = World(tmp_path)
    rooms = {"main": 1, "place": _place(), **({"project": world.project("told")} if said == "project" else {})}
    here, there = rooms[said], rooms[ended]
    say = ((lambda name, task: world.deliver(name, task, here)) if said == "place" else
           lambda name, task: world.reply(name, task, attempt=1, chat=here))
    stamp = {"source": "presence:github"} if ended == "place" else {}
    say("a1", "told")
    world.finish("end", "told", attempt=1, gist=G1, chat=there, **stamp)
    say("a2", "told")  # stored after the finish, as a connector's receipt can be: told, never established
    world.system("later", "custody_notice", there, task_id="told", root_task_id="told", **stamp)  # the line's open row
    say("after", "unrelated")  # a room's last reply stays whole on its own ground
    world.system("note", "project_notice", there)  # no place's row is the newest there: ``sealed`` names none of it
    foci = {here, there, 1, world.rooms["beta"]}  # the replies' room, the finish's, and rooms that see both elsewhere

    def gate(snapshot):
        text = _drawn(snapshot, mf.telling_level(snapshot))
        return text, [line for line in text.split("\n") if "tasks without a gist" in line]

    first = {chat: world.view(chat) for chat in foci}
    record = world.seal("end", "end") if kind == "page" else world.tell("end")
    for chat in foci:
        now = world.view(chat)
        told, (text, counted) = _told(now, world), gate(now)
        assert (told["a1"], told["a2"]) == ((G1, said != "place"), (G1, False)) and told == _told(first[chat], world)
        assert _tasks(now)["told"]["gist"] == _tasks(first[chat])["told"]["gist"] and counted == gate(first[chat])[1]
        assert "a1: I checked" not in text and "a2: I checked" not in text and work.first_sentence(G1) in text
        gist = _mine(now)[world.address("a1")]["gist"]
        reader = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="reader001", current_chat_id=1)
        read = _memory_read(reader, room_id=gist["room_id"], rows=True, **{"from": gist["address"], "to": gist["address"]})
        assert gist["address"] == world.address("end") and world.rows["end"]["text"] in read
    assert ChronicleStore(tmp_path).decide(record, False, shared.MIND, "Open it again.").ok
    for chat in foci:
        again = world.view(chat)
        assert _mine(again) == _mine(first[chat]) and _tasks(again) == _tasks(first[chat])
    for name in ("end", "a1", "a2"):
        world.seal(name, name)
    line = _tasks(done := world.view(there))["told"]
    assert "gist" not in line and forms.stage_of(done, "F1", line["first"]) == "task_facts"


def test_the_newest_finish_tells_a_work_whether_a_record_holds_it_or_an_older_one(tmp_path):
    """P7: of a work's several finishes the newest tells it, for its replies and its line alike, whichever of them a
    record holds; and the held finish still proves the sentence its own attempt's."""
    world = World(tmp_path)
    retry(world)
    for held in ("end2", "end1"):  # the newest alone, then both
        world.seal(held, held)
        for chat in (1, world.rooms["beta"]):
            snapshot = world.view(chat)
            assert _told(snapshot, world) == {"a1": (G2, False), "b1": (G2, True)}
            line = _tasks(snapshot).get("twice")
            assert line is None if held == "end1" else line["gist"]["summary"] == G2 and work.first_sentence(G2) in line["line"]


def test_a_helper_given_the_rooms_lanes_reads_its_open_replies_by_the_gist_too(tmp_path, monkeypatch):
    """P7 in a view of one room alone, which reads that room instead of the whole tail, whatever else it draws. The held
    finishes' task lineages are one read. A view that draws no row looks for no finish."""
    from ouroboros import projects_registry

    world = World(tmp_path)
    one_attempt(world)
    world.reply("b1", "other", attempt=1)
    world.finish("other_end", "other", attempt=1, gist=G2)
    world.seal("end", "end")
    world.seal("other_end", "other_end")
    for page in ({}, {"story": False, "room_page": False}):
        snapshot = world.view(1, "child", room_lanes=True, **page)
        assert not snapshot.conversations
        assert _told(snapshot, world) == {"a1": (G1, True), "a2": (G1, True), "b1": (G2, True)}
    rows, reads, read = {"1": inv.open_room_rows(tmp_path, "1")}, [], projects_registry._read_lineage
    monkeypatch.setattr(projects_registry, "_TASK_LINEAGE", {})
    monkeypatch.setattr(projects_registry, "_ROOM_ANSWERS", {})
    monkeypatch.setattr(projects_registry, "_read_lineage",
                        lambda root, ids, **known: reads.append(set(ids)) or read(root, ids, **known))
    assert len(memory_sealing.held_finishes(tmp_path, rows)["1"]) == 2 and len(reads) == 1, reads
    monkeypatch.setattr(memory_sealing, "held_finishes", lambda *_args: pytest.fail("nothing here draws a reply"))
    assert world.view(1, "child").active


def test_held_finishes_name_only_works_with_an_open_reply_and_their_rooms_in_one_order(tmp_path, monkeypatch):
    """P7's lookup is bounded by what is open, not by what was ever told. A finish that two rooms hold (a place's row
    without its stamp stands in Main too) comes with both in one order, whatever the process hashes first and
    whichever room an earlier finish of another work named before."""
    from ouroboros.chronicle_store import ChronicleStore

    world, place = World(tmp_path), _place()

    def hold(name, *rooms):
        row = row_address(world.rows[name])["row_sha256"]
        for room in map(str, rooms):
            at = next(pos for address, _meta, pos in inv.open_room_rows(tmp_path, room) if address["row_sha256"] == row)
            assert ChronicleStore(tmp_path).publish_page(room_id=room, text="Told.", author=shared.MIND,
                                                         covers={"rows": [row], "stream_span": [at, at]}).ok
        return row

    world.deliver("e1", "early", place)
    world.finish("early_end", "early", attempt=1, gist=G2, chat=place, source="presence:github")
    world.deliver("a1", "told", place)
    world.finish("end", "told", attempt=1, gist=G1, chat=place)
    world.reply("b1", "over", attempt=1)
    world.finish("closed", "over", attempt=1, gist=G2)
    world.seal("b1", "closed")
    assert memory_sealing.held_finishes(tmp_path, inv.open_rows_by_room(tmp_path)) == {}  # open: read where it stands
    early, row = hold("early_end", place), hold("end", 1, place)
    held = memory_sealing.held_finishes(tmp_path, inv.open_rows_by_room(tmp_path))
    assert [(room, [address["row_sha256"] for address, _meta, _pos in entries]) for room, entries in held.items()] == [
        ("1", [row]), (str(place), [early, row])]
    monkeypatch.setattr(inv, "terminal_rows", lambda *_args, **_tasks: pytest.fail("no reply of mine is open"))
    assert memory_sealing.held_finishes(tmp_path, {"1": []}) == {}


def test_readers_that_number_rows_do_not_read_a_replys_attempt(tmp_path):
    """A body that does not know the field ignores it: the readers that number a chat row (history's terminal
    carriers, ``project_completion_facts``) read ``task_attempt`` and a finish's witness, never ``reply_attempt``."""
    from ouroboros.project_completion_facts import matches_history_attempt, recorded_attempt

    row = World(tmp_path).reply("a1", "solo", attempt=3)
    assert row["reply_attempt"] == 3 and "task_attempt" not in row
    assert recorded_attempt(row) is None and matches_history_attempt(row, 7) is True


@pytest.mark.parametrize("history, eligible, excluded", [
    ("retry", 0, 2), ("matching", 1, 0), ("earlier", 0, 1), ("mixed", 1, 2)])
def test_told_reply_cost_requires_the_bound_summary_in_the_alternate(tmp_path, history, eligible, excluded):
    """The offline report only credits a folded reply if the view still shows its work's telling."""
    import json

    from devtools.context_fit_report import measure_core
    from ouroboros.context_fit import ContextCore

    world = World(tmp_path)
    if history in ("retry", "mixed"):
        fold_read_then_retry(world)  # the first attempt's fold hides the newer task summary
        if history == "mixed":
            world.reply("other_reply", "separate", attempt=1)
            world.finish("end3", "separate", attempt=1, gist="An independent telling.")
    else:
        world.reply("read", "another")
        world.reply("a1", "reader", attempt=1)
        world.finish("end1", "reader", attempt=1, gist=G1, fold_read=True, read="read")
        if history == "earlier":  # the matching fold survives only by count
            world.reply("extra", "extra")
            world.finish("end2", "other", attempt=1, gist="Another fold.", fold_read=True, read="extra")
    snap = world.view(world.rooms["beta"])
    core = ContextCore(base_prompt="SYSTEM", bible_md="BIBLE", memory_view=snap, body_map="",
                       development_md="", semi_stable_text="", dynamic_text="",
                       user_content_json=json.dumps("Current assignment."))
    cost = measure_core(core, [], root=tmp_path, window=250_000, reserve=10_000, told_reply_cost=True)["told_reply_cost"]
    assert (cost["eligible_replies"], cost["excluded_replies"]) == (eligible, excluded)
    if not eligible:
        assert cost["control"] == cost["alternate"] and cost["input_tokens_saved"] == 0
