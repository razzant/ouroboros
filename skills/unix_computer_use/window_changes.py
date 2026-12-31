"""What changed in one window's accessibility tree between two reads of a held session (pure stdlib, no native calls).

``TreeHistory().present(tree, base=..., shape=...)`` takes one raw ``macos_native.op_tree`` answer and returns a JSON
object: the read itself (``view: "full"``, the raw answer with ``revision`` and ``full_because``) or what changed
since ``base`` (``view: "changes"``: the read's facts without ``nodes`` and ``marks``, ``focus`` and ``changes``).

Revisions. Only a complete read gets a ``revision`` (an unguessable string), and only the latest one is kept: it is
the one valid ``base``. A read is complete when ``ok`` is true, it is not ``truncated`` (no cut at all, including
``web_content_skipped``), carries no attribute ``errors`` or row ``unread`` facts, no clipped field (``<key>_len``), no ``children_unread``, no
``until_text`` whose status is ``unknown``, and its rows are breadth-first as the walk writes them. A partial read is
returned whole with ``incomplete`` (its reasons): it never becomes a base and is never compared, because what it lacks
is not a removal and what it shows is not proof of a change; the latest complete read stays the base. The answer is
the full read (with a new revision when complete) when ``base`` is empty (``no_base``), is not the latest revision
(``base_unavailable``), was read with another ``shape`` (``shape_changed``: the caller's read parameters, e.g. root,
window, include_web, max_nodes, text_limit), reads another thing (``incomparable``: another pid, window_id, root kind,
or, with no window_id, a root with another role, subrole, identifier, title or description), or when the whole changes
answer would not be smaller than the whole full answer, both as compact UTF-8 JSON (``changes_not_smaller``).

Rows are positions, not identities. ``id`` is a row of this read and ``was`` a row of the base read, for applying and
reading this answer only: AX gives no element identity across reads, so neither is a handle or valid in any later read
(``act`` names an element by role, label and identifier). A base row and a current row correspond only when their
subtrees are identical in order, or when one fingerprint occurs exactly once on each side among the unpaired children
of a corresponding parent: the same non-empty AXIdentifier with the same role, the identical subtree, the subtree but
bounds, the row's own fields, its own fields but bounds, then its name (role, subrole, identifier, title, description).
Rows still unpaired anywhere (out of a removed parent or into an added one too) then pair across parents by a unique
identifier, identical subtree or subtree but bounds. Anything else is ``remove`` plus ``add``, never a guessed
``update``. ``one_of: k`` on an ``add``, ``remove`` or ``move`` says the row is one of k identical sibling subtrees, so
which of them came, went or moved is not knowable; ``was``/``id`` name the one this answer chose.

Entries (``changes``; ``remove`` first by ``was``, then the rest by ``id``):
- ``update {was, id, set?, unset?}``: same place; ``set`` holds new field values, ``unset`` the fields now absent.
- ``move {was, id, under, index, set?, unset?, one_of?}``: another parent or another place among the same siblings.
- ``add {id, under, index, <fields>, one_of?}``: one new row (flat: a new row's new children are adds of their own).
- ``remove {was, rows, one_of?}``: the base row and the rows that left with it (``rows`` counts them).
``under`` is ``{"was": base row}`` or ``{"id": row of an add}``; ``index`` is the row's place among that parent's
children in this read. Entries also carry a short description of the row (role, subrole, identifier, label, url; a
short value when there is no label) without the fields ``set``/``unset`` already say. ``focus`` lists this read's
focused rows. To rebuild this read from the base read: detach every ``move``, drop every ``remove`` with what is still
under it, apply ``set``/``unset`` of updates and moves, insert every ``move`` and ``add`` in ascending ``id`` at its
``index`` under ``under``, then number breadth-first (``id``, ``depth``, ``parent_id``).
``tests/test_unix_computer_use_window_actions.py`` rebuilds a delta that follows a partial read.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import threading
from bisect import bisect_left
from collections import Counter
from difflib import SequenceMatcher
from typing import Any

_STRUCTURE = frozenset(("id", "depth", "parent_id"))
_BOUNDS = frozenset(("x", "y", "w", "h"))
_NAME = ("role", "subrole", "identifier", "title", "description")
_DESCRIBE = ("role", "subrole", "identifier", "label", "url")
_SIBLING_PASSES = ("ident", "full", "loose", "own", "loose_own", "name")
_PARENT_CHANGE_PASSES = ("ident", "full", "loose")
SHORT_VALUE = 120  # a value this short describes a row that has no label
_MISSING = object()


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=repr)


def _well_formed(nodes: list[Any]) -> bool:
    """Rows 1..n in breadth-first order: a root at depth 0, then each row under an earlier one, parents in order."""
    depth: list[int] = [0]
    last = 1
    for i, row in enumerate(nodes, 1):
        if not isinstance(row, dict) or row.get("id") != i or type(row.get("depth")) is not int:
            return False
        parent = row.get("parent_id")
        if i == 1:
            if parent is not None or row["depth"] != 0:
                return False
        elif type(parent) is not int or not last <= parent < i or row["depth"] != depth[parent] + 1:
            return False
        else:
            last = parent
        depth.append(row["depth"])
    return True


def incomplete(tree: Any) -> list[str]:
    """Why a raw ``op_tree`` answer is partial; [] when it is complete."""
    if not isinstance(tree, dict):
        return ["not_a_tree"]
    why: list[str] = []
    cuts = [str(cut) for cut in tree.get("truncated_by") or ()]
    for reason in (["not_ok"] if tree.get("ok") is not True else []) + (cuts or (["truncated"] if tree.get("truncated") else [])) + (
            ["errors"] if tree.get("errors") else []) + (
            ["until_text_unknown"] if (tree.get("until_text") or {}).get("status") == "unknown" else []):
        if reason not in why:
            why.append(reason)
    nodes = tree.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        why.append("no_nodes")
    elif not _well_formed(nodes):
        why.append("malformed")
    else:
        if any(key.endswith("_len") for row in nodes for key in row):
            why.append("clipped")
        if any("children_unread" in row for row in nodes):
            why.append("children_unread")
        if "errors" not in why and any(row.get("unread") for row in nodes):
            why.append("errors")
    return why


def _digest(own: str, kids: Any) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    data = own.encode()
    h.update(len(data).to_bytes(8, "big"))
    h.update(data)
    for kid in kids:
        h.update(kid)
    return h.digest()


class _Read:
    """One complete read indexed by row (1-based): fields, parent, children, place among siblings, fingerprints."""

    def __init__(self, nodes: list[dict[str, Any]]) -> None:
        n = len(nodes)
        self.rows: list[dict[str, Any]] = [{}] + [{k: v for k, v in row.items() if k not in _STRUCTURE} for row in nodes]
        self.parent, self.pos = [0] * (n + 1), [0] * (n + 1)
        self.kids: list[list[int]] = [[] for _ in range(n + 1)]
        for row in nodes[1:]:
            i, p = row["id"], row["parent_id"]
            self.parent[i], self.pos[i] = p, len(self.kids[p])
            self.kids[p].append(i)
        self.own, self.loose_own, self.name = [""] * (n + 1), [""] * (n + 1), [""] * (n + 1)
        self.full, self.loose = [b""] * (n + 1), [b""] * (n + 1)
        self.ident: list[str | None] = [None] * (n + 1)
        for i in range(n, 0, -1):  # children come after their parent
            row = self.rows[i]
            self.own[i] = _dump(row)
            self.loose_own[i] = _dump({k: v for k, v in row.items() if k not in _BOUNDS})
            self.name[i] = _dump([row.get(k) for k in _NAME])
            self.ident[i] = _dump([row.get("role"), row["identifier"]]) if row.get("identifier") else None
            self.full[i] = _digest(self.own[i], (self.full[c] for c in self.kids[i]))
            self.loose[i] = _digest(self.loose_own[i], (self.loose[c] for c in self.kids[i]))


def _increasing(items: list[int], keys: list[int]) -> set[int]:
    """The longest subsequence of ``items`` whose ``keys`` (one per item) increase: these stay in place."""
    tails: list[int] = []
    ends: list[int] = []
    prev: list[int | None] = [None] * len(items)
    for i, key in enumerate(keys):
        j = bisect_left(tails, key)
        if j == len(tails):
            tails.append(key)
            ends.append(i)
        else:
            tails[j], ends[j] = key, i
        prev[i] = ends[j - 1] if j else None
    keep: set[int] = set()
    at = ends[-1] if ends else None
    while at is not None:
        keep.add(items[at])
        at = prev[at]
    return keep


def _describe(row: dict[str, Any], skip: Any = ()) -> dict[str, Any]:
    out = {k: row[k] for k in _DESCRIBE if k in row and k not in skip}
    value = row.get("value")
    if "label" not in row and "value" not in skip and isinstance(value, str) and len(value) <= SHORT_VALUE:
        out["value"] = value
    return out


def _changes(old: _Read, new: _Read) -> list[dict[str, Any]]:
    o2n, n2o = [0] * len(old.rows), [0] * len(new.rows)
    todo: list[tuple[int, int]] = []

    def link(o: int, n: int) -> None:
        o2n[o], n2o[n] = n, o
        todo.append((o, n))

    def unique(olds: list[int], news: list[int], passes: tuple[str, ...]) -> None:
        for attr in passes:
            if not olds or not news:
                return
            ko, kn = getattr(old, attr), getattr(new, attr)
            co, cn = Counter(ko[o] for o in olds), Counter(kn[n] for n in news)
            once = {ko[o]: o for o in olds if ko[o] is not None and co[ko[o]] == 1}
            for n in news:
                if cn[kn[n]] == 1 and kn[n] in once:
                    link(once[kn[n]], n)
            olds, news = [o for o in olds if not o2n[o]], [n for n in news if not n2o[n]]

    done = 0

    def drain() -> None:
        nonlocal done
        while done < len(todo):
            o, n = todo[done]
            done += 1
            if old.full[o] == new.full[n]:  # identical subtrees: row for row, nothing to report inside
                stack = list(zip(old.kids[o], new.kids[n]))
                while stack:
                    a, b = stack.pop()
                    o2n[a], n2o[b] = b, a
                    stack.extend(zip(old.kids[a], new.kids[b]))
                continue
            ok, nk = old.kids[o], new.kids[n]
            if ok and nk:
                blocks = SequenceMatcher(None, [old.full[c] for c in ok], [new.full[c] for c in nk], autojunk=False)
                for a, b, size in blocks.get_matching_blocks():
                    for k in range(size):
                        link(ok[a + k], nk[b + k])
                unique([c for c in ok if not o2n[c]], [c for c in nk if not n2o[c]], _SIBLING_PASSES)

    link(1, 1)
    drain()
    unique([o for o in range(2, len(old.rows)) if not o2n[o]], [n for n in range(2, len(new.rows)) if not n2o[n]],
           _PARENT_CHANGE_PASSES)  # a parent change: out of a removed row or into an added one too
    drain()

    in_place: set[int] = {1}  # the root, and rows that kept their parent and their order among the rows that did too
    for p in range(1, len(new.rows)):
        if n2o[p] and new.kids[p]:
            stayed = [c for c in new.kids[p] if n2o[c] and old.parent[n2o[c]] == n2o[p]]
            in_place |= _increasing(stayed, [old.pos[n2o[c]] for c in stayed])

    def under(p: int) -> dict[str, int]:
        return {"was": n2o[p]} if n2o[p] else {"id": p}

    def twins(read: _Read, row: int) -> dict[str, int]:
        count = sum(1 for s in read.kids[read.parent[row]] if read.full[s] == read.full[row])
        return {"one_of": count} if count > 1 else {}

    changes: list[dict[str, Any]] = []
    for o in range(2, len(old.rows)):
        if not o2n[o] and o2n[old.parent[o]]:
            rows, stack = 0, [o]
            while stack:
                rows += 1
                stack.extend(c for c in old.kids[stack.pop()] if not o2n[c])
            changes.append({"op": "remove", "was": o, **_describe(old.rows[o]), "rows": rows, **twins(old, o)})
    for n in range(1, len(new.rows)):
        o = n2o[n]
        if not o:  # flat, whatever the depth: no nesting to recurse into or encode
            changes.append({"op": "add", "id": n, "under": under(new.parent[n]), "index": new.pos[n], **twins(new, n),
                            **new.rows[n]})
            continue
        before, after = old.rows[o], new.rows[n]
        set_ = {k: v for k, v in after.items() if not (type(before.get(k, _MISSING)) is type(v) and before[k] == v)}
        unset = [k for k in before if k not in after]
        if n in in_place:
            if not (set_ or unset):
                continue
            entry: dict[str, Any] = {"op": "update", "was": o, "id": n}
        else:
            entry = {"op": "move", "was": o, "id": n, "under": under(new.parent[n]), "index": new.pos[n], **twins(new, n)}
        entry.update(_describe(after, skip=set(set_) | set(unset)))
        if set_:
            entry["set"] = set_
        if unset:
            entry["unset"] = unset
        changes.append(entry)
    return changes


def _identity(tree: dict[str, Any], root: dict[str, Any]) -> tuple[Any, ...]:
    """What the read is of: the window server's id when known, else the root's own name."""
    who = (tree.get("pid"), tree.get("root") == "AXFocusedUIElement")
    if tree.get("window_id") is not None:
        return (*who, "window", tree["window_id"], root.get("role"))
    return (*who, "root", tuple(root.get(k) for k in _NAME))


def _full(tree: Any, reason: str, revision: str = "", why: list[str] | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"view": "full"}
    if revision:
        out["revision"] = revision
    out["full_because"] = reason
    if why:
        out["incomplete"] = why
    out.update(tree if isinstance(tree, dict) else {"read": tree})
    return out


class TreeHistory:
    """One held session's latest complete read and the presentation of each new read against it (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: tuple[str, str, tuple[Any, ...], _Read] | None = None

    def present(self, tree: Any, *, base: str = "", shape: Any = ()) -> dict[str, Any]:
        why = incomplete(tree)
        if why:  # never a base, never compared: the latest complete read stays the base
            return _full(tree, "partial", why=why)
        read = _Read(tree["nodes"])
        shape_key, identity = _dump(shape), _identity(tree, read.rows[1])
        revision = secrets.token_urlsafe(16)
        with self._lock:
            latest, self._latest = self._latest, (revision, shape_key, identity, read)
        if not base:
            reason = "no_base"
        elif latest is None or base != latest[0]:
            reason = "base_unavailable"
        elif shape_key != latest[1]:
            reason = "shape_changed"
        elif identity != latest[2]:
            reason = "incomparable"
        else:
            changes = sorted(_changes(latest[3], read), key=lambda e: (e["op"] != "remove", e["was"] if e["op"] == "remove" else e["id"]))
            facts = {k: v for k, v in tree.items() if k not in ("nodes", "marks")}
            focus = [{"id": n, **_describe(read.rows[n])} for n in range(1, len(read.rows)) if read.rows[n].get("focused") is True]
            view = {"view": "changes", "revision": revision, "base": base, **facts, "focus": focus, "changes": changes}
            full = _full(tree, "changes_not_smaller", revision=revision)
            return view if len(_dump(view).encode()) < len(_dump(full).encode()) else full
        return _full(tree, reason, revision=revision)
