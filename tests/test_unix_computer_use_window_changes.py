"""unix_computer_use ``window_changes``: a held session's reads presented whole or as changes against the latest one.

Every read here is the production ``macos_native.op_tree`` over the dict-shaped fake accessibility surface of the
element tests (no native call). ``rebuild`` is an independent oracle of the documented application: base rows plus a
changes view must give exactly the full read's rows, every entry's ``id`` must be its row there, and every ``remove``
must count the base rows that left with it.
"""
from __future__ import annotations

import copy
import itertools
import json
import random
from collections import deque

import pytest

from skills.unix_computer_use import macos_native as native
from skills.unix_computer_use import window_changes as wc
from skills.unix_computer_use.window_changes import TreeHistory
from tests.test_unix_computer_use_element_act import FakeAX

SHAPE = ("window", "", False, 2000, 200)  # what the session asked for: root, window, include_web, max_nodes, text_limit
_STRUCT = {"id", "depth", "parent_id"}
_ENTRY = {"op", "was", "id", "under", "index", "set", "unset", "one_of", "rows"}


def E(role: str, *children: dict, **attrs) -> dict:
    return {"role": "AX" + role, **attrs, "children": list(children)}


def window(*children: dict, title="Notes", window_id=7, pad=40) -> dict:
    """A window whose unchanged padding keeps a small change smaller than the whole read."""
    filler = E("Group", *[E("StaticText", value=f"line {i}", pos=(0, 400 + 20 * i), size=(300, 18)) for i in range(pad)],
               description="Padding")
    return E("Window", *children, *([filler] if pad else []), title=title, window_id=window_id, pos=(0, 0), size=(800, 600))


def size(view: dict) -> int:
    return len(json.dumps(view, ensure_ascii=False, separators=(",", ":")).encode())


def read(win: dict, pid: int = 42, **options) -> dict:
    nodes: dict = {}
    names = itertools.count()
    queue = deque([(win, None)])  # iterative, so a chain deeper than Python's recursion limit builds too
    while queue:
        spec, up = queue.popleft()
        name = f"e{next(names)}"
        nodes[name] = {**{k: v for k, v in spec.items() if k != "children"}, "children": []}
        if up is not None:
            nodes[up]["children"].append(name)
        queue.extend((child, name) for child in spec["children"])
    root = "e0"
    options.setdefault("max_nodes", 2000)
    tree = native.op_tree(pid, ax=FakeAX(nodes, windows=[root], focused=root), **options)
    json.dumps(tree)
    return tree


def rebuild(base_nodes: list[dict], view: dict) -> list[dict]:
    rows, parent, kids = {}, {}, {}
    for row in base_nodes:
        key = ("was", row["id"])
        rows[key], kids[key] = {k: v for k, v in row.items() if k not in _STRUCT}, []
        if "parent_id" in row:
            parent[key] = ("was", row["parent_id"])
            kids[parent[key]].append(key)
    changes, claimed = view["changes"], {}
    for entry in changes:
        if entry["op"] in ("move", "remove"):
            kids[parent[("was", entry["was"])]].remove(("was", entry["was"]))
    for entry in changes:
        if entry["op"] in ("update", "move"):
            row = rows[("was", entry["was"])]
            row.update(entry.get("set", {}))
            for key in entry.get("unset", []):
                del row[key]
        if entry["op"] == "update":
            claimed[("was", entry["was"])] = entry["id"]

    for entry in sorted((e for e in changes if e["op"] in ("add", "move")), key=lambda e: e["id"]):
        under = entry["under"]
        target = ("was", under["was"]) if "was" in under else ("id", under["id"])
        key = ("id", entry["id"]) if entry["op"] == "add" else ("was", entry["was"])
        if entry["op"] == "add":
            rows[key], kids[key] = {k: v for k, v in entry.items() if k not in _ENTRY}, []
        claimed[key] = entry["id"]
        kids[target].insert(entry["index"], key)
    out, numbered, queue = [], {}, deque([(("was", 1), 0, None)])
    while queue:
        key, depth, up = queue.popleft()
        numbered[key] = len(out) + 1
        out.append({"id": numbered[key], "depth": depth, **({"parent_id": up} if up else {}), **rows[key]})
        queue.extend((kid, depth + 1, numbered[key]) for kid in kids[key])
    assert {key: numbered.get(key) for key in claimed} == claimed, "an entry's id is its row in this read"
    gone = sum(1 for key in rows if key[0] == "was" and key not in numbered)
    assert gone == sum(e["rows"] for e in changes if e["op"] == "remove"), "rows counts what left with a remove"
    return out


def compare(before: dict, after: dict) -> dict:
    history = TreeHistory()
    first = history.present(before, shape=SHAPE)
    assert first["view"] == "full" and first["full_because"] == "no_base" and first["nodes"] == before["nodes"]
    view = history.present(after, base=first["revision"], shape=SHAPE)
    json.dumps(view)
    assert view["view"] == "changes", view.get("full_because")
    assert view["base"] == first["revision"] and view["revision"] != first["revision"]
    assert "nodes" not in view and "marks" not in view and view["window"] == after["window"]
    assert rebuild(before["nodes"], view) == after["nodes"]
    whole = {"view": "full", "revision": view["revision"], "full_because": "changes_not_smaller", **after}
    assert size(view) < size(whole), "the changes answer is chosen only when the whole answer is smaller"
    return view


def row_of(tree: dict, **fields) -> int:
    (row,) = [r["id"] for r in tree["nodes"] if all(r.get(k) == v for k, v in fields.items())]
    return row


def without_pos(entries: list[dict]) -> list[dict]:
    return [{k: v for k, v in e.items() if k not in ("was", "id")} for e in entries]


# --- revisions and bases --------------------------------------------------------------------------------------------

def test_only_the_latest_complete_read_is_a_base_and_revisions_are_per_session():
    a, b = read(window(E("Button", title="OK"))), read(window(E("Button", title="OK", enabled=False)))
    history = TreeHistory()
    first = history.present(a, shape=SHAPE)
    assert set(first) >= {"view", "revision", "full_because", "nodes", "marks", "ok", "window_id"}
    assert isinstance(first["revision"], str) and len(first["revision"]) >= 20
    second = history.present(b, base=first["revision"], shape=SHAPE)
    assert second["view"] == "changes" and len(second["changes"]) == 1
    stale = history.present(b, base=first["revision"], shape=SHAPE)
    assert stale["view"] == "full" and stale["full_because"] == "base_unavailable", "an older revision is not kept"
    assert history.present(b, base="guess", shape=SHAPE)["full_because"] == "base_unavailable"
    assert TreeHistory().present(b, base=stale["revision"], shape=SHAPE)["full_because"] == "base_unavailable"
    assert len({first["revision"], second["revision"], stale["revision"]}) == 3
    same = history.present(b, base=history.present(b, shape=SHAPE)["revision"], shape=SHAPE)
    assert same["view"] == "changes" and same["changes"] == [] and same["focus"] == []


def test_a_value_change_is_one_update_with_its_description():
    before = read(window(E("TextField", title="Search", value="", identifier="q", pos=(10, 10), size=(200, 22))))
    after = read(window(E("TextField", title="Search", value="cats", identifier="q", pos=(10, 10), size=(200, 22))))
    view = compare(before, after)
    field = row_of(after, identifier="q")
    assert view["changes"] == [{"op": "update", "was": field, "id": field, "role": "TextField", "identifier": "q",
                                "label": "Search", "set": {"value": "cats"}}]


# --- order, parents, inserts, removals ------------------------------------------------------------------------------

def test_a_reorder_and_an_insert_are_one_move_and_one_add():
    buttons = [E("Button", title=t) for t in "ABCD"]
    before = read(window(E("Toolbar", *buttons)))
    after = read(window(E("Toolbar", buttons[3], buttons[0], E("Button", title="X"), buttons[1], buttons[2])))
    view = compare(before, after)
    bar = row_of(before, role="Toolbar")
    assert without_pos(view["changes"]) == [
        {"op": "move", "under": {"was": bar}, "index": 0, "role": "Button", "label": "D"},
        {"op": "add", "under": {"was": bar}, "index": 2, "role": "Button", "label": "X", "title": "X"},
    ]


def test_a_parent_change_and_nested_adds_and_removed_subtrees_rebuild_the_read():
    share = E("Button", title="Share", identifier="share")
    sheet = E("Sheet", E("StaticText", value="Delete?"), E("Button", title="Delete"), description="Confirm")
    before = read(window(E("Toolbar", E("Button", title="Back"), share), sheet))
    after = read(window(E("Toolbar", E("Button", title="Back")),
                        E("Popover", E("Group", E("Button", title="Copy")), share, description="Share menu")))
    view = compare(before, after)
    remove, popover, group, move, copy_ = view["changes"]
    assert (remove["op"], remove["label"], remove["rows"]) == ("remove", "Confirm", 3), "the sheet and its two rows"
    assert (popover["op"], popover["description"], popover["under"]) == ("add", "Share menu", {"was": 1})
    assert (group["op"], group["role"], group["under"], group["index"]) == ("add", "Group", {"id": popover["id"]}, 0)
    assert (copy_["op"], copy_["title"], copy_["under"]) == ("add", "Copy", {"id": group["id"]}), "adds are flat rows"
    assert (move["op"], move["label"], move["under"], move["index"]) == ("move", "Share", {"id": popover["id"]}, 1)


# --- ambiguity: no invented identity --------------------------------------------------------------------------------

def test_identical_siblings_say_one_of_and_rebuild_either_way():
    ok = E("Button", title="OK")
    three, two = read(window(E("Group", ok, ok, ok))), read(window(E("Group", ok, ok)))
    gone = compare(three, two)["changes"]
    assert [(e["op"], e["one_of"], e["rows"]) for e in gone] == [("remove", 3, 1)]
    came = compare(two, three)["changes"]
    assert [(e["op"], e["one_of"]) for e in came] == [("add", 3)]
    swap = compare(read(window(E("Group", ok, E("Button", title="B"), ok))), read(window(E("Group", ok, ok, E("Button", title="B")))))
    assert len(swap["changes"]) == 1 and swap["changes"][0]["op"] == "move"


def test_look_alike_siblings_that_both_changed_are_removed_and_added_not_guessed():
    before = read(window(E("TextField", title="Name", value="a"), E("TextField", title="Name", value="b")))
    after = read(window(E("TextField", title="Name", value="c"), E("TextField", title="Name", value="d")))
    view = compare(before, after)
    assert sorted(e["op"] for e in view["changes"]) == ["add", "add", "remove", "remove"]
    one = compare(before, read(window(E("TextField", title="Name", value="a"), E("TextField", title="Name", value="x"))))
    assert [(e["op"], e["set"]) for e in one["changes"]] == [("update", {"value": "x"})], "a unique fingerprint pairs"


def test_a_declared_identifier_pairs_a_renamed_control():
    before = read(window(E("Button", title="Play", identifier="transport"), E("Button", title="Stop")))
    after = read(window(E("Button", title="Pause", identifier="transport"), E("Button", title="Stop")))
    (entry,) = compare(before, after)["changes"]
    assert entry["op"] == "update" and entry["set"] == {"label": "Pause", "title": "Pause"} and entry["identifier"] == "transport"


# --- focus and links ------------------------------------------------------------------------------------------------

def test_a_focus_move_alone_is_two_updates_and_the_current_focus():
    first = E("TextField", title="First", focused=True)
    before = read(window(first, E("TextField", title="Last")))
    after = read(window(E("TextField", title="First"), E("TextField", title="Last", focused=True)))
    view = compare(before, after)
    a, b = row_of(after, label="First"), row_of(after, label="Last")
    assert view["changes"] == [
        {"op": "update", "was": a, "id": a, "role": "TextField", "label": "First", "unset": ["focused"]},
        {"op": "update", "was": b, "id": b, "role": "TextField", "label": "Last", "set": {"focused": True}},
    ]
    assert view["focus"] == [{"id": b, "role": "TextField", "label": "Last"}]


def test_a_link_target_change_alone_is_one_update_and_skipped_web_content_is_partial():
    def page(url: str) -> dict:
        return window(E("WebArea", E("Link", title="Docs", url=url), E("StaticText", value="Read the docs")))
    before, after = read(page("https://a.test/docs"), include_web=True), read(page("https://b.test/docs"), include_web=True)
    (entry,) = compare(before, after)["changes"]
    assert entry == {"op": "update", "was": entry["id"], "id": entry["id"], "role": "Link", "label": "Docs",
                     "set": {"url": "https://b.test/docs"}}
    skipped = read(page("https://a.test/docs"))
    assert skipped["truncated"] is True and skipped["truncated_by"] == ["web_content_skipped"]
    view = TreeHistory().present(skipped, shape=SHAPE)
    assert view["full_because"] == "partial" and view["incomplete"] == ["web_content_skipped"] and "revision" not in view


# --- partial reads are never a base nor a proof ---------------------------------------------------------------------

def _partials() -> dict:
    long = window(E("TextField", title="Body", value="x" * 50))
    busy = window(E("Group", E("Button", title="Hidden"), busy=True))
    unread = window(E("TextField", title="Body", value="v", unread=["value"]))
    root_busy = E("Window", title="Gone", window_id=7, busy=True)
    unknown = read(window(E("Button", title="OK")))
    unknown["until_text"] = {"status": "unknown", "reason": "read_incomplete", "reads": 2}
    shuffled = read(window(E("Button", title="OK")))
    shuffled["nodes"] = shuffled["nodes"][:1] + shuffled["nodes"][2:3] + shuffled["nodes"][1:2] + shuffled["nodes"][3:]
    flagged = read(window(E("Button", title="OK")))
    flagged["truncated"] = True
    return {"max_nodes": (read(window(E("Button", title="OK")), max_nodes=3), ["max_nodes", "children_unread"]),
            "web_skipped": (read(window(E("WebArea", E("Link", title="Docs")))), ["web_content_skipped"]),
            "truncated_flag": (flagged, ["truncated"]),
            "clipped": (read(long, text_limit=10), ["clipped"]),
            "busy_subtree": (read(busy), ["read_errors", "errors"]),
            "attribute_error": (read(unread), ["errors"]),
            "nothing_read": (read(root_busy), ["not_ok", "read_errors", "errors", "no_nodes"]),
            "until_text": (unknown, ["until_text_unknown"]),
            "malformed": (shuffled, ["malformed"])}


@pytest.mark.parametrize("case", list(_partials()))
def test_a_partial_read_is_returned_whole_without_revision_and_keeps_the_last_base(case):
    partial, reasons = _partials()[case]
    complete = read(window(E("Button", title="OK"), E("TextField", title="Body", value="v")))
    history = TreeHistory()
    base = history.present(complete, shape=SHAPE)["revision"]
    view = history.present(partial, base=base, shape=SHAPE)
    assert view["view"] == "full" and view["full_because"] == "partial" and "revision" not in view
    assert view["incomplete"] == reasons and view["nodes"] == partial["nodes"]
    again = history.present(complete, base=base, shape=SHAPE)
    assert again["view"] == "changes" and again["changes"] == [], "nothing the partial lacked was taken as removed"
    assert TreeHistory().present(partial, shape=SHAPE)["full_because"] == "partial"


# --- mismatched bases -----------------------------------------------------------------------------------------------

def _other(tree: dict, **changes) -> dict:
    out = copy.deepcopy(tree)
    out.update(changes)
    return out


@pytest.mark.parametrize(("case", "reason"), [("shape", "shape_changed"), ("window_id", "incomparable"),
                                              ("pid", "incomparable"), ("root_role", "incomparable"),
                                              ("focused_root", "incomparable"), ("renamed", "changes_not_smaller")])
def test_a_base_that_does_not_compare_gives_the_full_read_and_a_new_base(case, reason):
    spec = window(E("Button", title="OK", pos=(10, 10), size=(40, 20)))
    tree = read(spec)
    shape, other = SHAPE, read(spec)
    if case == "shape":
        shape = (*SHAPE[:2], True, *SHAPE[3:])
    elif case == "window_id":
        other = read(window(E("Button", title="OK", pos=(10, 10), size=(40, 20)), window_id=8))
    elif case == "pid":
        other = read(spec, pid=43)
    elif case == "root_role":
        other = read({**spec, "role": "AXSheet"})
    elif case == "focused_root":
        tree = _other(tree, root="AXFocusedUIElement")
        tree.pop("window_id")
        other = copy.deepcopy(tree)
        other["nodes"][0]["title"] = "Another field"
    else:  # every unmarked group renamed: forty removes and forty adds outweigh the whole read
        tree = read(window(*[E("Group", description=f"g{i}") for i in range(40)], pad=0))
        other = read(window(*[E("Group", description=f"h{i}") for i in range(40)], pad=0))
    history = TreeHistory()
    base = history.present(tree, shape=SHAPE)["revision"]
    view = history.present(other, base=base, shape=shape)
    assert view["view"] == "full" and view["full_because"] == reason and view["nodes"] == other["nodes"]
    follow = history.present(other, base=view["revision"], shape=shape)
    assert follow["view"] == "changes" and follow["changes"] == [], "the full read is the new base"


def test_present_never_changes_its_input():
    before, after = read(window(E("Button", title="A"))), read(window(E("Button", title="B")))
    kept = copy.deepcopy(after)
    history = TreeHistory()
    history.present(after, base=history.present(before, shape=SHAPE)["revision"], shape=SHAPE)
    assert after == kept


# --- every edit rebuilds: seeded trees with random edits ------------------------------------------------------------

def _random_tree(rng: random.Random, depth: int = 0) -> dict:
    role = rng.choice(["Group", "Button", "StaticText", "TextField", "Link", "Row", "Cell"])
    attrs: dict = {}
    if rng.random() < 0.6:
        attrs["title"] = rng.choice(["OK", "Open", "Cancel", "Name"])
    if rng.random() < 0.5:
        attrs["value"] = rng.choice(["", "a", "b", "long text"])
    if rng.random() < 0.15:
        attrs["identifier"] = rng.choice(["one", "two", "three"])
    if role == "Link":
        attrs["url"] = rng.choice(["https://a.test/", "https://b.test/"])
    if rng.random() < 0.4:
        attrs["pos"], attrs["size"] = (rng.randrange(0, 50), rng.randrange(0, 50)), (rng.randrange(1, 9), 10)
    kids = [_random_tree(rng, depth + 1) for _ in range(rng.randrange(0, 5) if depth < 3 else 0)]
    return E(role, *kids, **attrs)


def _all(node: dict, up=None):
    yield node, up
    for child in node["children"]:
        yield from _all(child, node)


def _edit(rng: random.Random, win: dict) -> None:
    nodes = list(_all(win))
    node, up = rng.choice(nodes)
    kind = rng.choice(["field", "insert", "delete", "move", "shuffle", "focus", "twin", "url"])
    if kind == "field":
        node[rng.choice(["title", "value"])] = rng.choice(["OK", "b", "z", ""])
    elif kind == "insert":
        node["children"].insert(rng.randrange(len(node["children"]) + 1), _random_tree(rng, 2))
    elif kind == "delete" and up is not None:
        up["children"].remove(node)
    elif kind == "move" and up is not None:
        inside = {id(n) for n, _ in _all(node)}
        target = rng.choice([n for n, _ in nodes if id(n) not in inside])
        up["children"].remove(node)
        target["children"].insert(rng.randrange(len(target["children"]) + 1), node)
    elif kind == "shuffle":
        rng.shuffle(node["children"])
    elif kind == "focus":
        for other, _ in nodes:
            other.pop("focused", None)
        node["focused"] = True
    elif kind == "twin" and up is not None:
        up["children"].insert(up["children"].index(node), copy.deepcopy(node))
    elif kind == "url":
        node["url"] = rng.choice(["https://c.test/", "https://a.test/"])
    if kind in ("field", "url") and rng.random() < 0.3:
        node["pos"] = (rng.randrange(0, 50), 5)
        node.setdefault("size", (5, 5))


@pytest.mark.parametrize("seed", range(300))
def test_seeded_edits_rebuild_the_full_read(seed):
    rng = random.Random(seed)
    spec = E("Window", *[_random_tree(rng, 1) for _ in range(rng.randrange(1, 5))], title="W", window_id=1)
    before = read(spec)
    for _ in range(rng.randrange(1, 5)):
        _edit(rng, spec)
    after = read(spec)
    changes = wc._changes(wc._Read(before["nodes"]), wc._Read(after["nodes"]))
    assert rebuild(before["nodes"], {"changes": changes}) == after["nodes"]
    for entry in changes:
        if entry["op"] == "update":
            assert entry.get("set") or entry.get("unset"), "an update says what changed"
    history = TreeHistory()
    view = history.present(after, base=history.present(before, shape=SHAPE)["revision"], shape=SHAPE)
    if view["view"] == "changes":
        assert rebuild(before["nodes"], view) == after["nodes"]
    else:
        assert view["full_because"] == "changes_not_smaller"


# --- small changes in a large tree ----------------------------------------------------------------------------------

def _table(rows: int, *, focus: int = 0, url: str = "https://docs.test/a", extra: int = 0, value: str = "") -> dict:
    body = [E("Row", E("Cell", E("StaticText", value=f"item {i}", pos=(10, 60 + 20 * i), size=(200, 18))),
              E("Cell", E("Button", title="Open", pos=(220, 60 + 20 * i), size=(40, 18))),
              pos=(0, 60 + 20 * i), size=(300, 20)) for i in range(rows + extra)]
    return E("Window", E("Toolbar", E("TextField", title="Filter", value=value, focused=focus == 0),
                          E("Link", title="Help", url=url), E("Button", title="New", focused=focus == 1)),
             E("Table", *body, description="Items"), title="Items", window_id=3, pos=(0, 0), size=(320, 9000))


@pytest.mark.parametrize("change", ["value", "focus", "link", "append"])
def test_small_changes_in_a_large_tree_stay_small(change):
    rows = 300  # 1 + 4 + 1 + 300 * 5 = 1506 nodes
    before = read(_table(rows))
    after = read(_table(rows, **{"value": {"value": "cats"}, "focus": {"focus": 1},
                                 "link": {"url": "https://docs.test/b"}, "append": {"extra": 1}}[change]))
    assert before["visited"] == 1506 and not before["truncated"]
    view = compare(before, after)
    whole = {"view": "full", "revision": view["revision"], "full_because": "changes_not_smaller", **after}
    assert size(view) * 50 < size(whole), (change, size(view), size(whole))
    assert len(view["changes"]) == {"value": 1, "focus": 2, "link": 1, "append": 5}[change]


def test_the_whole_answers_are_compared_with_focus_and_envelope_in_utf8():
    title = "Заметка " * 18

    def note(text: str) -> dict:
        return E("Window", title=text, window_id=5, focused=True, pos=(0, 0), size=(800, 600))

    before, after = read(note(title + "а")), read(note(title + "б"))
    changes = wc._changes(wc._Read(before["nodes"]), wc._Read(after["nodes"]))
    assert size({"c": changes}) < size({"c": after["nodes"]}), "the changes alone are smaller than the rows"
    history = TreeHistory()
    view = history.present(after, base=history.present(before, shape=SHAPE)["revision"], shape=SHAPE)
    assert view["view"] == "full" and view["full_because"] == "changes_not_smaller" and view["revision"]
    alternative = {"view": "changes", "revision": view["revision"], "base": "x" * len(view["revision"]),
                   **{k: v for k, v in after.items() if k not in ("nodes", "marks")},
                   "focus": [{"id": 1, "role": "Window", "label": after["nodes"][0]["label"]}], "changes": changes}
    assert size(alternative) >= size(view), "the focus and the envelope make the changes answer the larger one"


def test_a_deep_chain_of_added_rows_is_flat_and_never_recurses():
    chain = E("Group", description="leaf")
    for level in range(1100):
        chain = E("Group", chain, description=f"level {level}")
    before, after = read(window(E("Button", title="OK"))), read(window(E("Button", title="OK"), chain))
    assert after["visited"] == 1 + 1 + 1101 + 41 and not after["truncated"]
    history = TreeHistory()
    view = history.present(after, base=history.present(before, shape=SHAPE)["revision"], shape=SHAPE)
    json.dumps(view)
    changes = wc._changes(wc._Read(before["nodes"]), wc._Read(after["nodes"]))
    assert len(changes) == 1101 and {e["op"] for e in changes} == {"add"} and not any("children" in e for e in changes)
    assert rebuild(before["nodes"], {"changes": changes}) == after["nodes"]
    if view["view"] == "changes":
        assert rebuild(before["nodes"], view) == after["nodes"]
    back = history.present(before, base=view["revision"], shape=SHAPE)
    assert back["view"] == "changes" and [(e["op"], e["rows"]) for e in back["changes"]] == [("remove", 1101)]
    assert rebuild(after["nodes"], back) == before["nodes"]
