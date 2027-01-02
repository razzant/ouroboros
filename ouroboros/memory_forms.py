"""Lists the shorter forms of the mind's memory in the order they yield, and shares by turns what a tight window gives back.

Each element keeps an existing rung and source identity. Stages order those
elements; the clean-start guard walks only ordinary forms, event counts first.
"""
import math
from collections import defaultdict, deque
from itertools import groupby

from ouroboros import memory_view as mv, memory_view_conversations as conversations, memory_view_legacy as legacy
from ouroboros.memory_view_work import works, work_line, task_gist_line, task_line, told_by_count
from ouroboros.memory_form_facts import form_counts as form_counts

BESIDE = "F5w"  # the one form that adds: a record my story holds shorter stands whole beside the talk (``by_turns``)
LADDER = ("F1", "F6w", "F6g", "F3", "F2", "F4", "F7p", "F5l", "F5", "F5a", "F7", "F7a", "F8", "F8a", "F6a", BESIDE)
# The owner's order A keeps work_final before remote_last.
STAGES = ("remote_events", "remote_told", "remote_unread", "remote_gists", "task_facts", "work_progress",
          "remote_mine", "remote_people", "remote_all", "work_final", "remote_last", "story_ordinary",
          "story_openings", "room_emergency", "task_only", "protected_replies", "remote_count", "story_count",
          "unread_count", "physical_rows", "room_ranges", "owner")
# My shortest telling of the whole horizon: before ``story_openings`` every source keeps my telling or its
# conversation's line; from there on a form is an opening, an address, a range or a count (owner 15.11.2026, 3A, 4A).
TELLING_STAGES = frozenset(STAGES[:STAGES.index("story_openings")])
# This room's own forms, which an owner's mode target never takes (SPEC 2.13: "this room does not yield to a target").
ROOM_STEPS = frozenset({"F1", "F2", "F4", "F7p", "F7a", "F8", "F8a"})


def _catalogue(snapshot):
    """One capture's forms, source facts and stages; not a render or a persistent snapshot field."""
    room = snapshot.room or {}
    words = {w["id"]: w for g in snapshot.conversations for r in g["rooms"] for w in r["words"]}
    own = {w["address"]: w for w in room.get("lane1", ())}
    tasks = {t["first"]: t for t in room.get("lane2", ())}
    records = {r["id"]: r for r in [*snapshot.story, *room.get("notes", ())]}
    progress, finals, answered = {}, {}, set()  # answered: the works with replies here, by their own key
    for key, rows in works(room):
        progress["work:" + key + ":progress"] = rows
        finals["work:" + key + ":final"] = rows
        answered.add(key)
    parents = {w["id"]: g["key"] for g in snapshot.conversations for r in g["rooms"] for w in r["words"]}
    kinds = {ident: kind for data in conversations.source_index(snapshot).values() for ident, kind in data["kinds"].items()}
    return dict(room=room, words=words, own=own, tasks=tasks, records=records, progress=progress,
                finals=finals, parents=parents, kinds=kinds, answered=answered,
                standing={r["id"] for r in room.get("under_parts", ()) if r.get("standing")
                          or mv.tellings.keeps_lead(r) and "lead_rule" in r})


def _catalogued(snapshot):
    if "_form_catalogue" not in snapshot.__dict__:
        object.__setattr__(snapshot, "_form_catalogue", _catalogue(snapshot))
    return snapshot.__dict__["_form_catalogue"]


def stage_of(snapshot, step, ident):
    cached = _catalogued(snapshot)
    if ident.startswith("bare:") and step in ("F2", "F6w", "F7p"):
        return "owner" if step == "F2" and cached["own"].get(ident[5:], {}).get("owner_quoted") else "physical_rows"
    if step == "F1":
        task = cached["tasks"][ident]
        return "task_facts" if not task.get("gist") or task.get("task") in cached["answered"] else "task_only"
    if step == "F2":
        if ident in cached["progress"]:
            return "work_progress"
        if ident in cached["finals"]:
            return "protected_replies" if any(w.get("protected_reply") for w in cached["finals"][ident]) else "work_final"
        own = cached["own"][ident]
        if own.get("owner_quoted"):  # a relay of my human's words yields with my human's own words, last
            return "owner"
        return "protected_replies" if own.get("protected_reply") else "room_emergency"
    if step == "F6w":
        kind = cached["kinds"][ident]
        return ("remote_told" if kind == "told" else "remote_unread" if kind == "unread"
                else "remote_mine" if cached["words"][ident]["kind"] == "ouroboros" else "remote_people")
    if step == "F6g":
        return ("remote_events" if ident.startswith("events:") else "remote_all" if ident.startswith("all:")
                else "remote_last" if ident.startswith("last:") else "remote_gists")
    if step == "F6a":
        return "unread_count" if ident == "unread" else "remote_count"
    if step in ("F5l", "F8"):
        record = cached["records"][ident]
        return "story_ordinary" if "lead_rule" in record and record.get("text", "").strip() else "story_openings"
    if step == "F4" and ident in cached["standing"]:
        return "story_ordinary"
    if step in ("F5a", "F8a"):
        return "story_count"
    if step == "F7a":
        return "room_ranges"
    if step == "F5":
        return "story_openings"
    return "owner" if step == "F7" else "room_emergency"


ORDINARY_STAGES = frozenset({"remote_events", "remote_told", "remote_unread", "remote_gists", "task_facts",
                             "work_progress", "work_final", "story_ordinary"})


def ordinary_pairs(snapshot, elements=None, stages_of=ORDINARY_STAGES):
    """The forms of ``stages_of`` (by default the ordinary ones): their sources keep my telling in view."""
    key = "_ordinary_forms" if stages_of is ORDINARY_STAGES else "_telling_forms"
    cached = snapshot.__dict__.get(key)
    if elements is not None and cached and cached[0] is elements:
        return cached[1]
    listed = list_elements(snapshot) if elements is None else elements
    stages = snapshot.__dict__.get("_form_stages", {})
    pairs = {(step, ident) for step, ident, *_ in listed if stages[step, ident] in stages_of}
    if elements is not None:
        object.__setattr__(snapshot, key, (elements, pairs))
    return pairs


def supersedes(step, ident):
    if step in ("F2", "F6w", "F7p", "F7") and ident.startswith("bare:"):
        return ((step, ident[5:]), *(supersedes(step, ident[5:]) if ident.startswith("bare:work:") else ()))
    if step == "F5":
        return (("F5l", ident),)
    if step == "F2" and ident.startswith("work:") and ident.endswith(":final"):
        return ((step, ident.removesuffix(":final") + ":progress"),)
    if step == "F6g" and ident.startswith(("all:", "last:")):
        key = ident.split(":", 1)[1]
        return ((step, "events:" + key), (step, key), (step, "all:" + key)) if ident.startswith("last:") else (
            (step, "events:" + key), (step, key))
    if step == "F6g" and not ident.startswith("events:"):
        return ((step, "events:" + ident),)
    return ()


def normalized(selected, replacements=None):
    """Superseded forms do not acquire a second receipt or a different price key."""
    chosen = set(selected)
    relations = replacements.items() if replacements is not None else ((p, supersedes(*p)) for p in selected)
    for pair, lower in relations:
        if pair in selected:
            chosen.difference_update(lower)
    return chosen


class NormalizedLevels:
    """``table.level(normalized(pairs of level | extra), level.by_budget)`` for one level after another, from the
    previous level's normalised table: only the steps whose ids changed are compared, and only the pairs they add or
    drop move. ``cover[q]`` counts the selected pairs whose ``supersedes`` names ``q``, so the normalised set is
    exactly the selected pairs no selected pair covers (``normalized``), and a step's ordered ids are rebuilt only when
    its normalised members changed (in the table's order, as ``table.level`` keeps them)."""

    def __init__(self, table, extra=()):
        self.table, self.extra, self.levels = table, defaultdict(set), {}
        for step, ident in extra:
            self.extra[step].add(ident)
        self.inputs, self.cover, self.chosen, self.ordered = defaultdict(set), defaultdict(int), defaultdict(set), {}
        changed = set()
        for step, ids in self.extra.items():
            for ident in ids:
                self._add((step, ident), changed)
        for step in changed:
            self._order(step)

    def _add(self, pair, changed):
        step, ident = pair
        self.inputs[step].add(ident)
        for lower in supersedes(step, ident):
            self.cover[lower] += 1
            if self.cover[lower] == 1 and lower[1] in self.chosen[lower[0]]:
                self.chosen[lower[0]].discard(lower[1])
                changed.add(lower[0])
        if not self.cover[pair]:
            self.chosen[step].add(ident)
            changed.add(step)

    def _drop(self, pair, changed):
        step, ident = pair
        self.inputs[step].discard(ident)
        if ident in self.chosen[step]:
            self.chosen[step].discard(ident)
            changed.add(step)
        for lower in supersedes(step, ident):
            self.cover[lower] -= 1
            if not self.cover[lower] and lower[1] in self.inputs[lower[0]]:
                self.chosen[lower[0]].add(lower[1])
                changed.add(lower[0])

    def _order(self, step):
        self.ordered[step] = tuple(i for i in self.table.ids.get(step, ()) if i in self.chosen[step])

    def __call__(self, level):
        changed, steps = set(), {}
        for step, ids in level.addressed:  # a saved level may name a step twice (``kept_level``): every occurrence counts
            steps[step] = steps[step] + tuple(ids) if step in steps else ids
        for step in set(steps) | set(self.levels):
            ids = steps.get(step, ())
            held = self.levels.get(step, ())
            if held is ids or held == ids:
                continue
            self.levels[step] = ids
            old, new = set(self.inputs[step]), set(ids) | self.extra.get(step, set())
            for ident in new - old:
                self._add((step, ident), changed)
            for ident in old - new:
                self._drop((step, ident), changed)
        for step in changed:
            self._order(step)
        return mv.FloorLevel(tuple((step, self.ordered[step]) for step in LADDER if self.ordered.get(step)),
                             by_budget=level.by_budget)


class WorkPrices:
    """Marginal savings from a work's own pieces, including the telling it replaces.

    A final line replaces the remaining replies plus the intermediate line, when
    selected. The task's gist moves to the work line only once, on its first fold,
    and back to a task line that still stands when the work goes by its address.
    """
    def __init__(self, room, elements, price):
        self.replies = {ident: (whole, short) for step, ident, whole, short in elements
                        if step == "F2" and ident.removeprefix("bare:").startswith("work:")}
        self.tellings = defaultdict(list)
        for task in room.get("lane2", ()):
            if task.get("gist"):
                self.tellings[task["task"]].append((task["first"], price(task_gist_line(task, room["room_id"])),
                                                  price(task_line(task)) - price(task_line(task, folded=True))))

    def saving(self, ident, selected):
        whole, short = self.replies[ident]
        if ident.startswith("bare:"):
            return whole - short - sum(inline for first, _gist, inline in self.tellings.get(ident[10:].rsplit(":", 1)[0], ())
                                       if ("F1", first) not in selected)
        progress = ident.removesuffix(":final") + ":progress"
        if ident.endswith(":final") and ("F2", progress) in selected:
            previous_whole, previous_short = self.replies[progress]
            whole -= previous_whole - previous_short
        else:
            key = ident.removeprefix("work:").rsplit(":", 1)[0]
            whole += sum(gist if ("F1", first) in selected else inline
                         for first, gist, inline in self.tellings.get(key, ()))
        return max(0, whole - short)


class Selection:
    """A reversible walk's choices, with visible ids and ordered tuples maintained per rung.

    Taking a coarser form hides its predecessor; returning it reveals that choice
    again. Only the changed rungs need ordering when the next price asks for a level.
    """
    def __init__(self, table, pairs=(), *, old=(), aggregates=None):
        self.table, self.old, self.aggregates = table, old, aggregates or {}
        self.pairs = {(s, i) for s, i in pairs if i in table.positions.get(s, ())}
        self.by_step, self.ordered = defaultdict(set), {}
        self.upper, self.lower = table.replacements
        visible = self.pairs.copy()
        for upper, lower in self.upper.items():
            if upper in self.pairs:
                visible.difference_update(lower)
        for step, ident in visible:
            self.by_step[step].add(ident)
        self.new_count = len(visible.difference(old))

    def __contains__(self, pair):
        return pair in self.pairs

    def _visible(self, pair, shown):
        step, ident = pair
        ids = self.by_step[step]
        if (ident in ids) != shown:
            if shown:
                ids.add(ident)
            else:
                ids.discard(ident)
            self.new_count += (1 if shown else -1) * (pair not in self.old)
            self.ordered.pop(step, None)

    def add(self, pair):
        if pair in self.pairs:
            return
        self.pairs.add(pair)
        for lower in self.upper.get(pair, ()):
            self._visible(lower, False)
        uppers = self.lower.get(pair)
        if not uppers or not any(p in self.pairs for p in uppers):
            # A newly selected pair cannot already be visible. Only predecessors
            # need the conditional update above (some are absent or hidden).
            step, ident = pair
            self.by_step[step].add(ident)
            self.new_count += pair not in self.old
            self.ordered.pop(step, None)

    def discard(self, pair):
        self.pairs.discard(pair)
        self._visible(pair, False)
        for lower in self.upper.get(pair, ()):
            if lower in self.pairs and not any(p in self.pairs for p in self.lower.get(lower, ())):
                self._visible(lower, True)

    def level(self, ladder, by_budget=0, budget=False, forced=()):
        """``forced``: pairs the window took past a target's floor, which the target's count never names."""
        addressed, new = [], self.new_count
        for step in ladder:
            ids = self.by_step.get(step)
            if not ids:
                continue
            if step == BESIDE or step in self.aggregates and not any(self.by_step.get(s) for s in self.aggregates[step]):
                new -= sum((step, i) not in self.old for i in ids)
                if step != BESIDE:
                    continue
            if step not in self.ordered:
                whole = self.table.ids[step]
                self.ordered[step] = whole if len(ids) == len(whole) else tuple(sorted(ids, key=self.table.positions[step].__getitem__))
            addressed.append((step, self.ordered[step]))
        shown = {step: set(ids) for step, ids in addressed} if forced else {}
        new -= sum(i in shown.get(s, ()) and (s, i) not in self.old for s, i in forced)
        return mv.FloorLevel(tuple(addressed), by_budget=by_budget + (new if budget else 0))


def swallowed(snapshot, step, ident, selected):
    """A grouped conversation owns its inner forms until it is returned to full text."""
    uppers = selected.lower.get((step, ident))
    if uppers and any(upper in selected for upper in uppers):
        return True
    if step not in ("F6w", "F6g"):
        return False
    if not (selected.by_step.get("F6g") or selected.by_step.get("F6a")):
        return False
    key = (snapshot.__dict__["_form_catalogue"]["parents"].get(ident.removeprefix("bare:")) if step == "F6w" else
           ident.split(":", 1)[1] if ident.startswith(("all:", "last:", "events:")) else ident)
    return (("F6a", key) in selected or step == "F6w" and any(
        ("F6g", name) in selected for name in (key, "all:" + key, "last:" + key))
        or step == "F6g" and ident.startswith("events:") and ("F6g", key) in selected
        or step == "F6g" and ident == key and ("F6g", "all:" + key) in selected
        or step == "F6g" and ident != "last:" + key and ("F6g", "last:" + key) in selected)


def _unread_return_prices(snapshot, price):
    """The shared unread form hides these local rows in addition to each group's original saving."""
    cached = snapshot.__dict__.get("_unread_return_prices")
    if cached is None:
        from ouroboros.memory_view_conversation_forms import counted_unread_lines
        index = conversations.source_index(snapshot)
        cached = {g["key"]: price("\n".join(counted_unread_lines(g, index[g["key"]])))
                  for g in snapshot.conversations}
        object.__setattr__(snapshot, "_unread_return_prices", cached)
    return cached


def _return_counted_prefix(batch, taken, current, target, failed, level, measure):
    """Locate the fitting nearest prefix after a failed batch of pieces, without replaying every one of its forms.

    The full batch has already failed; the view with none of it back fits. The measured
    costs of both ends place every other probe and the one between halves what is left: forms of like size take a few
    measures, no mix more than two a halving. Every accepted view is measured, and the immediately older prefix is
    known not to fit.
    """
    low, high, shown, halve = 0, len(batch), 0, False
    def move(count):
        nonlocal shown
        for pairs, _delta in batch[shown:count]:
            for pair in pairs:
                taken.discard(pair)
        for pairs, _delta in reversed(batch[count:shown]):
            for pair in pairs:
                taken.add(pair)
        shown = count
    while high - low > 1:
        part = 0.5 if halve else (target - current) / (failed - current)
        probe, halve = low + max(1, min(high - low - 1, int((high - low) * part))), not halve
        move(probe)
        actual = measure(level(taken))
        if actual <= target:
            low, current = probe, actual
        else:
            high, failed = probe, actual
    move(low)
    return current


def take_shortest_prefix(pairs, taken, current, target, level, measure):
    """Take the fewest of ``pairs``, in their order, whose view fits, or all of them when no number does.

    ``current``, the view with none of them, has already failed. Only for pairs each of which shortens the view
    whatever stands before it: one measure then answers for every shorter or longer prefix, so halves
    (``_return_counted_prefix``, from all of them back) end exactly where a measure after each pair would.
    """
    for pair in pairs:
        taken.add(pair)
    least = measure(level(taken))
    if least <= target:
        _return_counted_prefix([((pair,), 0) for pair in reversed(pairs)], taken, least, target, current, level, measure)


def restore(snapshot, table, taken, added, target, current, level, measure, price, only=None):
    """Probe a stage's affordable prefix together; a failed batch searches its prefix lengths (``_return_counted_prefix``).

    Return order and blocking stay local to a stage. The accumulated price is
    only an estimate (a record that returns from a count costs its whole line, not its line less an address): every
    accepted batch has its complete price checked, and a failed one restores its choices before a shorter prefix.
    ``only``: the forms that may return here, all of them without it.
    """
    if target is None:
        return current
    added = [entry for entry in added if entry[0] in taken and (only is None or entry[0] in only)]
    for _stage, entries in groupby(reversed(added), key=lambda item: table.stages[item[0]]):
        extra = _unread_return_prices(snapshot, price) if _stage == "remote_count" and ("F6a", "unread") in taken else {}
        pending = deque((pair, delta + extra.get(pair[1], 0)) for pair, delta in entries)
        while pending:
            batch, cost = [], 0
            while pending:
                pair, delta = pending[0]
                if swallowed(snapshot, *pair, taken):
                    pending.popleft()
                    continue
                step, ident = pair
                if step in ("F2", "F7p") and ident.startswith("bare:") and not ident.startswith("bare:work:") and (
                        step, ident[5:]) in taken and taken.by_step.get("F7a"):
                    delta = 0  # under this room's range a row's address and its opening read alike
                if current > target or current + cost + delta > target:  # a batch comes back only to a view that fits
                    break
                pending.popleft()
                taken.discard(pair)
                batch.append(((pair,), delta))
                cost += delta
            if not batch:
                if not pending:
                    break
                # A local saving can exceed the actual restore price by rounding
                # or shared headers. Probe before giving up on this stage;
                # a failed probe still ends that stage's older prefix.
                pair, _delta = pending.popleft()
                taken.discard(pair)
                actual = measure(level(taken))
                if actual <= target:
                    current = actual
                    continue
                taken.add(pair)
                break
            actual = measure(level(taken))
            if actual <= target:
                current = actual
                continue
            for (pair,), _delta in reversed(batch):
                taken.add(pair)
            if len(batch) > 1:
                current = _return_counted_prefix(batch, taken, current, target, actual, level, measure)
            break
    return current


def _sides(snapshot, table, taken, added, price, needed=(), laid=(), tellings=False, beside=False):
    """Who shares the room a tight window leaves (``by_turns``), each queue's next piece last, as they yield: this
    conversation's own rows, the replies my human's words need (``needed``) before all others; a line for each of its
    finished works, then my notes here; my human's words elsewhere, from the newest, and the same words from those that need
    the least room, so that a fresh message stands whole though it is long, and of the older ones as many as can; my story,
    the accounts I selected and then my newest tellings; a line for each of my other conversations, then its earlier
    results. A piece is ``(the forms to lift together, what then stands in words, whether it stood by my telling)``; a
    finished work's replies are two, the last one and those before it. ``tellings``: they take their turn, not my accounts
    alone, and ``beside`` the talk (``BESIDE``), so that the story reads the same in every room; ``laid``: those the view had
    there."""
    form, line, text, note_whole = _catalogued(snapshot), {}, {}, {}
    unread = _unread_return_prices(snapshot, price) if ("F6a", "unread") in taken else {}
    for step, ident, whole, short in table.priced:  # what a conversation's shortest line, listed last, adds to its count
        if step == "F6g":
            line[ident.split(":", 1)[1] if ident.startswith(("events:", "all:", "last:")) else ident] = short
        elif step == "F6a" and ident != "unread":
            line[ident] = line.get(ident, whole) - short + unread.get(ident, 0)
        elif step in ("F5l", "F5"):
            text.setdefault(ident, whole)
        elif step == "F8":
            note_whole[ident] = whole
    listed = bool(taken.by_step.get("F8a"))  # the list stands: a note in it has no label in view
    talk, results, labels, notes, theirs, records, others, earlier = {}, [], [], [], {}, {}, [], []
    for pair, saving in added:
        step, ident = pair
        if step in ("F2", "F7p"):
            reply = ident.removeprefix("bare:")
            rows = form["finals"].get(reply) or form["progress"].get(reply) or [form["own"][reply]]
            if work := reply.rpartition(":")[0] if reply.startswith("work:") else "":
                before = [r for r in rows[:-1] if not r.get("protected_reply")]
                rows = (before if reply == work + ":progress" else rows if ("F2", work + ":progress") not in taken else
                        [r for r in rows if r not in before])
                results += [(rows[-1]["pos"], ([pair], price(work_line(rows)), False))] if reply != ident else []
            if (step, reply) not in taken.old:  # else it stood shorter before this walk: only that form comes back
                talk.setdefault(reply, (rows, [], bool(work) and pair not in needed, pair in needed))[1].append(pair)
        elif step == "F1" and table.stages[pair] not in TELLING_STAGES:
            results.append((form["tasks"][ident]["last_pos"], ([pair], price(form["tasks"][ident]["line"]), False)))
        elif step == "F8a" or step == "F8" and not saving:  # labels that weigh more than their notes go back with the list
            labels.append((pair, saving))
        elif step == "F8":
            # Price a note by the form in view: its label when labels stand, nothing when the list stands,
            # so coming back whole costs its whole text, not whole less label.
            notes.append(([pair], note_whole.get(ident, saving) if listed else saving, True))
        elif step == "F7":
            theirs.setdefault(ident.removeprefix("bare:"), []).append((pair, saving))
        elif (step == "F5l" or step == "F5" and ident not in table.positions.get("F5l", ())) and (  # one sentence: only an address
                tellings or form["records"][ident].get("kind") == "account"):
            apart = beside and ident in table.positions.get(BESIDE, ())
            records[ident] = [(BESIDE, ident)] if apart else [pair], text[ident] if apart else saving, True
        elif step == "F6a" and ident != "unread":
            others.append(([pair], line[ident], False))
        elif step == "F6g" and ident.startswith("last:"):
            earlier.append(([pair], saving, True))
    # The stage walk puts notes with a lead before notes without one, whatever their age; a queue's next piece is
    # its last, so order notes oldest first by when written and the freshest return first.
    room_order = {note.get("id"): n for n, note in enumerate((snapshot.room or {}).get("notes", ()) or ())}
    written = {ident: (record or {}).get("ts") or (record or {}).get("date") or ""
               for ident, record in form["records"].items()}
    notes.sort(key=lambda piece: (written.get(piece[0][0][1], ""), room_order.get(piece[0][0][1], 0)))
    talk = [(pairs, sum(price(r["line"]) for r in rows), told)
            for rows, pairs, told, _first in sorted(talk.values(), key=lambda piece: (piece[3], piece[0][-1]["pos"]))]
    results = notes + [piece for _pos, piece in sorted(results, key=lambda entry: entry[0])] + (
        [([pair for pair, _saving in labels], sum(saving for _pair, saving in labels), False)] if labels else [])
    theirs = [([pair for pair, _saving in forms], sum(saving for _pair, saving in forms), False)
              for _ident, forms in sorted(theirs.items(), key=lambda item: form["words"][item[0]]["pos"])]
    records.update({ident: ([(BESIDE, ident)], text[ident], True) for _step, ident in laid if ident in text})
    accounts, pages = [], []  # one without a lead yields later
    for ident in sorted(records, key=lambda ident: tuple(form["records"][ident].get("floor_order", ()))):
        (accounts if form["records"][ident].get("kind") == "account" else pages).append(records[ident])
    shortest = sorted(theirs, key=lambda piece: -piece[1])
    return [queue for queue in (talk, results, theirs, shortest, pages + accounts, earlier + others) if queue]


class _Lifted:
    """The selection as a return sees it: a form is lifted from its source, and what stands beside the talk is laid there."""
    def __init__(self, taken):
        self.taken = taken

    def __contains__(self, pair):
        return (pair in self.taken) != (pair[0] == BESIDE)

    def discard(self, pair):
        (self.taken.add if pair[0] == BESIDE else self.taken.discard)(pair)

    def add(self, pair):
        (self.taken.discard if pair[0] == BESIDE else self.taken.add)(pair)


def _equal_part(room, needs):
    """The most each side may have of ``room`` when what one does not need goes to the others; no bound where all fit."""
    for n, need in enumerate(sorted(needs)):
        if need * (len(needs) - n) > room:
            return room / (len(needs) - n)
        room -= need
    return math.inf


def by_turns(snapshot, table, taken, added, target, current, level, measure, price, late=(), work_room=None, missing=None, laid=()):
    """How a view that had to step down gives back what the room still holds. First a text for each message of my human's
    elsewhere that stood whole and that all the room would hold whole: none of these is left to a bare address. Then the
    first words of each message of theirs elsewhere, which else stands as a bare address, take turns with all the rest
    together: they weigh little, and this pass gives them no more than one half of the room. The sides (``_sides``) share
    the rest by turns, each from its newest end, and my human's words elsewhere once more from those that need the least
    room. Always the piece that leaves its side with the least, so each may have an equal part and what one does not need
    goes to the others. A piece that does not fit is passed over, and one larger than an equal part comes after all of its
    side: a huge paste holds up nothing. Inside my story alone no older telling goes before a newer one. What stood by a
    telling of mine (whole replies of a finished work, accounts, earlier results elsewhere) takes no more than was
    ``missing`` when what is told nowhere began to go: at the edge of a window almost nothing changes, and the tighter it is,
    the more of the fresh talk stands beside old words. The other forms come back last (``restore``), but below my tellings
    none of my story while a side still waits: its crumbs would change the beginning of every request (``missing`` is None
    where my tellings fit). A reply my human's words need (``work_room_replies``) is the first of its side, and where its turn
    did not come the room kept for the work pays for it (``work_room``: the window's own bound), so that a long one takes
    nothing from all the rest; only where that room could not pay do these replies go before the turns. No day, no count and
    no share anyone set: a part follows from the room and from what there is. ``late``: my human's words here and on my
    records, which yield last of all, and only as many as it takes."""
    for step in ("F7", "F6a"):  # a few of a kind can weigh less than what their shorter form needs beside them
        group = [pair for pair, _saving in added if pair[0] == step]
        for pair in group:
            taken.discard(pair)
        whole = measure(level(taken)) if group else current
        short = [pair for pair in group if whole > target or not pair[1].startswith("bare:")]  # all fit whole: none is an address
        for pair in short:
            taken.add(pair)
        if (current := measure(level(taken))) > whole:
            for pair in short:
                taken.discard(pair)
            current = whole
    if current > target:
        take_shortest_prefix(late, taken, current, target, level, measure)
        current = measure(level(taken))
    needed = work_room_replies(snapshot, table)
    def replies(current):
        return restore(snapshot, table, taken, added, max(target, work_room or 0), current, level, measure, price, needed)
    held, begun = [entry for entry in added if entry[0] in taken], current
    first = {pair: saving for pair, saving in held if pair[0] == "F7" and pair[1].startswith("bare:")}
    rest, left, firm = dict(held), target - current, set()
    for pair in reversed(first):  # what stood whole and all this room would hold whole never stands as a bare address
        if (whole := ("F7", pair[1].removeprefix("bare:"))) not in taken.old:
            left -= first[pair] + rest.get(whole, 0) - 1  # each line's price is rounded up on its own
            if left < 0:
                break
            firm.add(pair)
    current = restore(snapshot, table, taken, added, target, current, level, measure, price, firm)
    texts = current - begun
    if sum(saving for pair, saving in held if pair in needed) > (work_room or 0) - target:  # nothing could pay after the turns
        current = replies(current)
    if current > target:
        return replies(current)
    fits, apart, missing, lifted = missing is None, missing not in (None, math.inf), math.inf if missing is None else missing, _Lifted(taken)
    if first:  # no bound where both fit
        half = _equal_part(target - current + texts, [sum(first.values()), sum(
            saving for pair, saving in held if pair in taken and pair not in first)])
        current = restore(snapshot, table, taken, added, min(target, current - texts + half), current, level, measure, price, first)
    queues = _sides(snapshot, table, taken, [entry for entry in held if entry[0] in taken], price, needed, laid,
                    fits or apart, apart)
    def in_order(piece):  # a telling that comes back inside my story
        step, ident = piece[0][0]
        return step == "F5l" and _catalogued(snapshot)["records"][ident].get("kind") != "account"
    part, spent = _equal_part(target - current, [
        (sum(cost for _p, cost, told in queue if not told) + min(missing, sum(cost for _p, cost, told in queue if told)))
        / (2 if queue[0][0][0][0] == "F7" else 1) for queue in queues]), [0] * len(queues)  # their two turns hold the same pieces
    queues = [sorted(queue, key=lambda piece: 0 if in_order(piece) else 1 + (piece[1] <= part)) for queue in queues]
    def waiting(pairs, cost, told):  # too large now, or replies before a last one that stays short, which would not show
        return cost > (min(left, missing) if told else left) or swallowed(snapshot, *pairs[-1], taken)
    while True:
        batch, left, passed = [], target - current, [[] for _side in queues]
        while True:
            for queue, side in zip(queues, passed):
                while queue and ((back := not any(pair in lifted for pair in queue[-1][0])) or waiting(*queue[-1])):
                    piece = queue.pop()
                    side.extend([] if back else [piece])  # ``back``: it came back inside another piece
                    if not back and in_order(piece):
                        side.extend(reversed(queue))
                        queue.clear()
            ready = [n for n, queue in enumerate(queues) if queue]
            if not ready:
                break
            n = min(ready, key=lambda n: spent[n] + queues[n][-1][1])
            pairs, cost, told = queues[n].pop()
            batch.append(([pair for pair in pairs if pair in lifted], cost))
            spent[n], left, missing = spent[n] + cost, left - cost, missing - cost * told
            for pair in batch[-1][0]:
                lifted.discard(pair)
        queues = [side[::-1] for side in passed]
        waits = any(cost <= part and not (told and cost > missing) and not swallowed(snapshot, *pairs[-1], taken)
                    for queue in queues for pairs, cost, told in queue)
        if batch and (actual := measure(level(taken))) <= target:
            current = actual  # what a piece weighs is an estimate: the room it left goes round again
            continue
        if batch:
            for pairs, _cost in batch:
                for pair in pairs:
                    lifted.add(pair)
            current, waits = _return_counted_prefix(batch, lifted, current, target, actual, lambda held: level(held.taken), measure), True
        story = ("F3", "F5l", "F5", "F5a") if waits and not fits else ("F5l",) if apart else ()  # whole only beside the talk
        beside = {("F5", i) for i in taken.by_step.get(BESIDE, ()) if ("F5l", i) not in taken}  # one sentence, once
        return replies(restore(snapshot, table, taken, [
            entry for entry in added if entry[0][0] not in story and entry[0] not in beside], target, current, level, measure, price))


def work_room_replies(snapshot, table):
    """The forms of my replies here that may spend the work's room beside my human's words: one that passes those words
    on, my last one, and each that their protected words answer."""
    own = {r["address"] for r in (snapshot.room or {}).get("lane1", ()) if r.get("protected_reply") or r.get("owner_quoted")}
    return {("F2", i) for i in table.ids.get("F2", ())
            if (reply := i.removeprefix("bare:")) in own or table.stages.get(("F2", reply)) == "protected_replies"}


def list_elements(snapshot):
    if not snapshot.holds("story"):  # a story whose conversations could not be read is drawn, so it gives way as ever
        return []
    room = snapshot.room or {}
    lane1, lane2 = room.get("lane1") or [], room.get("lane2") or []
    block = conversations.floor_steps(snapshot.conversations, index=conversations.source_index(snapshot))
    work, covered, bare = [], set(), []  # ``bare``: every row and finished work by its address, which a range takes in
    for key, rows in works(room):
        partial, last = [r for r in rows[:-1] if not r.get("protected_reply")], None  # ``last``: its last line below, by address
        for suffix, taken in ((":progress", partial), (":final", rows)):
            if taken:
                whole, short = "\n".join(r["line"] for r in taken), work_line(taken)
                work.append(("work:" + key + suffix, whole, short))
                # A reply of a finished work keeps its work line only where that line is listed (shorter than the
                # replies it replaces, as below); every other reply of mine takes the plain reply forms.
                if len(short) < len(whole):
                    covered |= {r["address"] for r in taken}
                    last = taken[-1]["pos"], ("bare:work:" + key + suffix, short, work_line(taken, bare=True))
        bare += [last] if last else []
    mine = sorted((r for r in lane1 if r["kind"] == "ouroboros" and r["address"] not in covered), key=lambda r: r["pos"])
    # The longest untouched first, in my story and on a storyless view's room page alike; a record without a place before them.
    story, room_records = (sorted(records, key=lambda r: tuple(r.get("floor_order", ()))) for records in (
        snapshot.story, [*room.get("legacy", ()), *room.get("under_parts", ())]))
    bare += [(r["pos"], ("bare:" + r["address"], min(mv._row_opening(r, "my reply"), r["line"], key=len), mv._row_pointer(r, "my reply")))
             for r in mine]
    whole_records = {}

    def whole_record(entry):
        # Share the full rendering within this listing, without changing either rung's traversal.
        key = id(entry)
        if key not in whole_records:
            whole_records[key] = "\n".join(mv._page_lines(entry))
        return whole_records[key]

    def lead_form(entry):  # "" where the first sentence is all I wrote: that form would cut only the lines under it
        short, words = mv._page_short(entry, lead=True), mv._own_words(entry)[0].strip()
        return short if len(words) > len(short) or mv.first_sentence(words) != words else ""

    work_keys = {key for key, _rows in works(room)}
    steps = {
        "F1": [(r["first"], r["line"], ("" if n else mv._facts_line(room, [r]))
                + (task_gist_line(r, room["room_id"]) if r.get("gist") and r.get("task") in work_keys else "")) for n, r in enumerate(lane2)],
        **{step: block[step] for step in ("F6w", "F6g", "F6a")},
        "F2": work + [(r["address"], r["line"], mv._row_opening(r, "my reply")) for r in mine]
              + [element for _pos, element in sorted(bare, key=lambda entry: entry[0])],
        "F3": [(rid, "\n".join(map(legacy.retold_record, group)), legacy.room_pointer(group))
               for rid, group in legacy.pointer_rooms(snapshot.story).items()],
        "F4": [(r["id"], mv._retold(r, r.get("standing", False)), mv._retold(r, True))
               for r in room_records if not mv.tellings.keeps_lead(r) or lead_form(r)],
        "F7p": [(prefix + r["address"], min(mv._row_opening(r, "words"), r["line"], key=len) if prefix else r["line"], render(r, "words"))
                 for prefix, render in (("", mv._row_opening), ("bare:", mv._row_pointer)) for r in lane1
                 if r["kind"] != "ouroboros" and not r.get("owner_side", r["kind"] == "human")],
        "F7": [(r["address"], r["line"], r["short"]) for r in room.get("project_words") or () if r.get("address")]
              + block["F7"] + [(r["address"], r["line"], mv._row_pointer(r, "words")) for r in lane1
                              if r.get("owner_side", r["kind"] == "human") and not r.get("immune")]
              + [(ident, row["line"], "") for ident, row in mv.story_quote_rows(snapshot).items()],
        "F5l": [(r["id"], whole_record(r), short) for r in story if r.get("text", "").strip()
                 and r.get("kind") in ("page", "part", "telling", "account") and not r.get("told_by") and (short := lead_form(r))],
        "F5": [(r["id"], whole_record(r), mv._page_short(r)) for r in story
                if r.get("kind") != "legacy" and not mv.tellings.keeps_lead(r) and not r.get("told_by")],
        "F7a": [(str(room['room_id']), '', '')] if lane1 else [],
        "F5a": [('story', '', '')] if snapshot.story else [],
        "F8": [(n['id'], '\n'.join(mv._note_lines([n])), mv._note_pointer(n)) for n in room.get('notes', ())],
        "F8a": [(str(room['room_id']), '', '')] if room.get('notes') else [],
    }
    listed = [(step, ident, whole, short) for step in LADDER for ident, whole, short in steps.get(step, ())
              if step in ("F1", "F5a", "F7a", "F8", "F8a", "F6a") or step in ("F2", "F7p") and ident.startswith("bare:")
              or len(short) < len(whole)]
    stages = {(step, ident): stage_of(snapshot, step, ident) for step, ident, *_ in listed}
    object.__setattr__(snapshot, "_form_stages", stages)
    order = {stage: n for n, stage in enumerate(STAGES)}
    return sorted(listed, key=lambda e: order[stages[e[0], e[1]]])


def beside_held(table, old, floor):
    """What a view held whole beside the talk (``old``) and a walk takes from there before all else, to give back by turns what
    still fits: all of it, or, where the walk stops at my tellings (``floor``), what my story also holds by one: of any other
    record that whole text is the only one in view."""
    return [(step, i) for step, i in old if step == BESIDE and (
        floor is None or ("F5", i) not in old and table.stages.get(("F5l", i)) in floor)]


def last_forms(snapshot):
    """What a request takes last of all, one group after another, where it would else be refused (``take_last_forms``): my
    human's words by count, each beside a reader of every one. In order: the words a Project's root lists though they left
    the open conversation, and those of my other conversations, one line each; this room's that are shorter than their
    address, into its range. Never what governs this work, what came after my last reply in this room's open conversation,
    or a quote on an account or a telling across conversations (owner, 22 Dec 2026)."""
    room, theirs = snapshot.room or {}, [key for key, data in conversations.source_index(snapshot).items() if data["owners"]]
    here = [("F7", r["address"]) for r in room.get("lane1", ()) if r.get("owner_side", r["kind"] == "human") and not r.get("immune")]
    return ([("F7", "told")] if told_by_count(room, {"F7": ("told",)}) else [],
            [*(("F6a", key) for key in theirs), ("F6a", "owner")] if theirs else [],
            [*here, ("F7a", str(room["room_id"]))] if here else [])


def take_last_forms(groups, taken, bound, level, measure, forced):
    """Only where they bring the view under ``bound``: a count that saves nothing, or not enough, is given back."""
    took = []

    def give_back(pairs):
        for pair in pairs:
            taken.discard(pair)
        forced.difference_update(pairs)
    for group in groups:
        current, added = measure(level(taken)), [pair for pair in group if pair not in taken]
        if current <= bound:
            return
        for pair in added:
            taken.add(pair)
        forced.update(added)
        if measure(level(taken)) >= current:  # its one line is no shorter than the few words it would count
            give_back(added)
        else:
            took += added
    if measure(level(taken)) > bound:
        give_back(took)


def mark_reply_protection(lane1, task, replied=-1, told=()):
    """Mark this room's rows a view keeps whole by identity, never by position alone: my human's words that govern this
    work (their ref, or without one their exact text), the message that opened it, and their words after my last reply
    are ``immune``; my last reply and every reply of mine those words answer is a ``protected_reply`` (its own stage),
    so a later row of mine never takes that mark off a row of mine my human answered by a Reply. The message a wake
    answers is ``answered``: it stands in the wake's own frame, whatever the view does to its row. A reply of mine can
    share its id, and my human's own message stands whole here."""
    from ouroboros.chat_chain import format_address
    from ouroboros.owner_words import REPLY_TARGET, task_governing_words
    from ouroboros.task_carrier import ADMITTED_OPENING_REF
    from ouroboros.recorded_text import sha256_recorded

    governing, _absence = task_governing_words(task)  # a Reply's target rides there by its address (``REPLY_TARGET``)
    owner_ids = {g.get("ref") or sha256_recorded(g.get("text") or "") for g in governing
                 if g.get("source") != REPLY_TARGET and (g.get("ref") or g.get("text"))}
    targets = {g["ref"] for g in governing if g.get("source") == REPLY_TARGET and g.get("ref")}
    meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    for ref in (task.get("origin_message_ref"), meta.get("origin_message_ref"),
                task.get(ADMITTED_OPENING_REF), meta.get(ADMITTED_OPENING_REF)):
        if isinstance(ref, dict):
            if ref.get("client_message_id"):
                owner_ids.add(f"chat {ref.get('chat_id')} / {ref.get('client_message_id')}")
            if ref.get("row_sha256") and ref.get("ts") and ref.get("chat_id") is not None:
                owner_ids.add(format_address(ref))
    last = max((r["pos"] for r in lane1 if r["kind"] == "ouroboros" and r.get("via") != "own_account"), default=-1)
    answered = f"chat {task.get('chat_id')} / {meta['client_message_id']}" if meta.get("client_message_id") else None
    for r in lane1:
        keys = {k for k in (r.get("ref"), r.get("address"), r.get("text_sha256")) if k}
        r["immune"] = r.get("owner_side", False) and (r["pos"] > max(last, replied) or bool(keys & owner_ids))
        r["carried"] = False  # open rows have no page coverage; a reply alone is not proof of carried commitments
        if answered and r.get("ref") == answered and not (
                r["immune"] or r["kind"] == "ouroboros" or r.get("program_source") == "late_result"):
            r["answered"] = True
    for r in told:  # a Project's words I told: those that govern this work never stand by count (``last_forms``)
        r.update({"immune": True} if {r.get("ref"), r.get("address")} & owner_ids else {})
    targets |= {r["reply_to"] for r in lane1 if r["immune"] and r.get("reply_to")}
    for r in lane1:
        r["protected_reply"] = r["kind"] == "ouroboros" and (r["pos"] == last or r["address"] in targets)
