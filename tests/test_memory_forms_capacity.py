"""The physical floor keeps the capacity and readers of 87bf33574e (v7 R11).

Ceilings and reader fingerprints are measured in the detached baseline with
these exact synthetic bytes, not in the candidate branch. No owner data.
One text joined every view since 13.11.2026: Main's chat id in its room
heading, which every reader of its rows names. Where it stands it
is credited at its own measured price (``identity_price``), never by moving a
ceiling; every other growth still fails. One case has another form since
31.12.2026: each of my human's 594 messages elsewhere stood by an address of its
own, 18,771 tokens in all; one line now counts them and names the list that reads
each (``owner``). Its ceiling and its readers are measured in that form.
"""
import hashlib
import re

import pytest

from ouroboros import memory_floor as mf, memory_view as mv
from tests import _memory_view_synthetic as syn


def capacity_case(name):
    if name in ("owner", "read-people"):
        groups = [syn.conversation(i, owner=name == "owner", words=6, word_chars=1500) for i in range(99)]
        for group in groups:
            room = group["rooms"][0]
            if name == "read-people":
                for word in room["words"]:
                    word["rank"] = 1
            room["facts"].update(rows=6, people=6, mine=0, task_facts=0, chars=9000,
                                 earliest=room["words"][0]["ts"], latest=room["words"][-1]["ts"])
            group["latest"] = room["facts"]["latest"]
        snap = syn.snapshot(room_facts=syn.room("1"), conversations=groups)
    elif name.startswith("replies"):
        rows = [syn.spoken(i, "ouroboros", 6000) for i in range(1 if name.endswith("one") else 100)]
        snap = syn.snapshot(room_facts=syn.room("1", lane1=rows))
    else:
        pages = syn.pages(1 if name.endswith("one") else 80, 6000)
        for page in pages:
            page["text"] = syn.prose(6000)  # an unmarked first sentence is an emergency opening
        snap = syn.snapshot(room_facts=syn.room("1"), story=pages)
    return snap, dict(mode="low", owner_mode="max", window_tokens=200_000, known_window=True,
                      output_reserve=10_000, ratio=1.0, non_memory_tokens=150_000)


def readers(text):
    """Every exact reader the view prints. The reader's syntax stated once for a block's row addresses
    (``memory_view_work.row_reader()``, a template naming no room or row) is how they read, not one of them."""
    from ouroboros.memory_view_work import row_reader

    found = set(re.findall(r"row:\d+@[^\s;'\])]+#[a-f0-9]+|memory_read\([^\n]*?\)", text))
    return sorted(found - set(re.findall(r"memory_read\([^\n]*?\)", row_reader())))


NAMED, BASELINE_HEADING = "## This room (Main [chat_id=1]) ", "## This room (Main) "


def identity_price(room):
    """What Main's chat id in the room heading costs this view (its 12 characters), 0 where it does not stand."""
    if not ("\n" + room).count("\n" + NAMED):
        return 0
    return mf.view_tokens(room) - mf.view_tokens(room.replace(NAMED, BASELINE_HEADING, 1))


def fingerprint(items):
    return hashlib.sha256("\n".join(items).encode()).hexdigest()


# Snapshot hashes: detached 89c7ded33216 plus Z on known UTC minutes only.
# Removing those markers recovered every original snapshot byte. Capacity ceilings and readers are unchanged, but for ``owner``.
BASELINE = {
    "owner": {"snapshot": "b7271e32b57187b6cf969929cd6e4016a1ef20d4e4831e71100b0844111a56f9", "tokens": 499,
              "readers": "c3ccab0e04b2166da580f086710ea4e7bc882f7112e49a2d66ba41a0a467ae96"},
    "read-people": {"snapshot": "dd20f284cc3439ea45fb1a4ccfd0248c09d6d041227df9b18b947a03139e9ce5", "tokens": 486,
                    "readers": "ca54eb34a3a6cbf517646706f45dd8f05d45471a7490c5e0db1345b549a897b4"},
    "replies-one": {"snapshot": "ee2c10f36545d7e7c967af0a7ccc808a0c3069b537179bac68e9252214c153b6", "tokens": 303,
                    "readers": "1a7e15e2a43df8abc06ec27b06f44a3bdd8d67b56566ed2fe2beb4a3b634cdbd"},
    "replies-many": {"snapshot": "c5ac1000f439ba1e37905cc6dcd0ee09ce7bd3dad65e3ab44e1fffa88f95824a", "tokens": 357,
                     "readers": "902a6267da74588ff5106fac2e2e9df67dffe8a7e0a0444d9ca72933b3d84f2d"},
    "story-one": {"snapshot": "b2ce1db7df67cb266b99d9c1e393fda1bbe819caacf7efea3f24093007534c9e", "tokens": 270,
                  "readers": "77e5f47672af9461c401f40520cade332e89214c7c17cc72c669d8d1376a4c20"},
    "story-many": {"snapshot": "7c2e3ab7a9493fab37c9c167e4df13d98aea6e182ad9a1a75c5efc85c4d75ebe", "tokens": 311,
                   "readers": "41b604b7807b05c71bf72f03083ec05f5456df3e19aeddcb1e4075ed548abe3c"},
}


@pytest.mark.parametrize("name", list(BASELINE))
def test_physical_floor_preserves_baseline_capacity_and_readers(name):
    snap, frame = capacity_case(name)
    baseline = BASELINE[name]
    assert hashlib.sha256(mv.snapshot_json(snap).encode()).hexdigest() == baseline["snapshot"]
    shown = mf.render_view_for_mode(snap, **frame, shortest=True)
    credit = identity_price(shown.room)  # the id's 12 characters when its heading stands, by construction no more
    assert mf.view_tokens(shown.story) + mf.view_tokens(shown.room) <= baseline["tokens"] + credit
    assert fingerprint(readers(shown.story + "\n" + shown.room)) == baseline["readers"]
    assert [many for many, *_rest in syn.one_number(shown.room)] == [594] * (name == "owner")  # the line counts every one of them
