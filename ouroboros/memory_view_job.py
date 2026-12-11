"""The canonical frames of a captured memory view, and the one instance a plan holds.

A plan's readers have always read the capture as its canonical JSON gives it back (``memory_view.snapshot_json``:
plain data, sorted, tuples as lists). ``frames`` cuts that JSON at the view's fields and at the elements of its tuple
fields. ``view_of`` makes the held instance and its fingerprint from the frames as they pass, so no text of the whole
view is built: at a long history that text is the largest object of a start, and one astral character anywhere in it
widens all of it to four bytes a character.
"""
from __future__ import annotations

import hashlib
import json
from typing import Iterable, Iterator, Optional, Tuple

from ouroboros import memory_view as mv

# ``(field, its canonical JSON)``; a tuple field is ``(field, None)``, then one frame an element, in order.
Frame = Tuple[str, Optional[str]]


def frames(snapshot: mv.MemoryViewSnapshot) -> Iterator[Frame]:
    top = mv.canonical_fields(snapshot)
    for name in sorted(top):
        if name in mv._TUPLES:
            yield name, None
            for element in top[name]:
                yield name, mv.canonical_json(element)
        else:
            yield name, mv.canonical_json(top[name])


def joined(framed: Iterable[Frame]) -> Iterator[str]:
    """The pieces whose concatenation is ``snapshot_json`` of the framed view, byte for byte."""
    listed, elements, fields = None, 0, 0
    for name, text in framed:
        if name == listed and text is not None:
            yield ("," if elements else "") + text
            elements += 1
            continue
        head = ("]" if listed is not None else "") + ("," if fields else "{") + json.dumps(name) + ":"
        listed, elements, fields = (name if text is None else None), 0, fields + 1
        yield head + ("[" if text is None else text)
    yield ("]" if listed is not None else "") + ("}" if fields else "{}")


def view_of(framed: Iterable[Frame], sequence: Optional[int] = None) -> mv.MemoryViewSnapshot:
    """The view these frames hold, as their JSON reads, with its fingerprint (``view_sha256``) taken on the way.
    ``sequence`` is the capture's journal boundary, which rides beside the view and is in no frame."""
    data: dict = {}

    def taken() -> Iterator[Frame]:
        for name, text in framed:
            if text is None:
                data[name] = []
            elif name in mv._TUPLES:
                data[name].append(json.loads(text))
            else:
                data[name] = json.loads(text)
            yield name, text

    digest = hashlib.sha256()
    for piece in joined(taken()):
        digest.update(piece.encode("utf-8"))
    view = mv.view_from_plain(data, sequence)
    object.__setattr__(view, "_sha256", digest.hexdigest())  # a non-field attribute, as the view's prices are
    return view


def canonical_view(snapshot: mv.MemoryViewSnapshot) -> mv.MemoryViewSnapshot:
    """The instance a plan holds of a captured view (``ContextCore.memory_view``)."""
    return view_of(frames(snapshot), snapshot.chronicle_sequence)


def view_sha256(snapshot: mv.MemoryViewSnapshot) -> str:
    """sha256 of the view's canonical JSON as UTF-8, taken once for this snapshot object."""
    held = snapshot.__dict__.get("_sha256")
    if held is None:
        digest = hashlib.sha256()
        for piece in joined(frames(snapshot)):
            digest.update(piece.encode("utf-8"))
        held = digest.hexdigest()
        object.__setattr__(snapshot, "_sha256", held)
    return held


def core_fingerprint(payload: dict, snapshot: Optional[mv.MemoryViewSnapshot]) -> str:
    """sha256 of a context core's payload with the view's canonical JSON as its ``memory_view_json`` string ("" without
    a view): the value ``json.dumps`` of that whole payload hashes to, the view passed through the string escape piece
    by piece instead of built."""
    hole = '"memory_view_json": '
    head, tail = json.dumps({**payload, "memory_view_json": ""}, ensure_ascii=False, sort_keys=True).split(hole + '""')
    digest = hashlib.sha256((head + hole + '"').encode("utf-8"))
    for piece in joined(frames(snapshot)) if snapshot is not None else ():
        digest.update(json.encoder.encode_basestring(piece)[1:-1].encode("utf-8"))
    digest.update(('"' + tail).encode("utf-8"))
    return digest.hexdigest()

