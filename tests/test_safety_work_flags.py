"""A work's flagged calls cross its worker processes (``safety_records.WorkFlags``) as a folder per flagged key, each
flag in it an empty file named by its level and an opaque version, or, where that folder refuses one, as the same name
in the work's canonical store: a flag, or a folder or stored row of the call's own keys that cannot be read, makes the
call judged there, read afresh or waiting while no reading can be made, never let through; no other key judges it, however many
the work flagged. The mind's one repeat and my human's card stay with the process the call was returned in and decide
only while its keys' folders say of it what they said then. Every call here is an inert synthetic name no tool answers:
only Safety's decision runs, against a scripted checker, and nothing is dispatched."""
import hashlib
import json
import logging
import os
import pathlib
import re
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from ouroboros import safety_records as records
from tests._safety_fixtures import OUTAGES, flag_then_reissue, landing, owner_rows, reset_safety_stores
from tests._safety_fixtures import supervisor as supervisor_fixture

supervisor = supervisor_fixture

REPO = pathlib.Path(__file__).resolve().parents[1]
TOOL = "synthetic_probe"  # no tool has this name
ARGS = {"target": "fixture-board", "body": "synthetic exhibit note"}
OTHER = {**ARGS, "body": "another synthetic note"}
REASON, QUOTE = "names the synthetic guest list", "synthetic guest list"
RELEASES = ("safety_advisory", "safety_sent_despite_check", "safety_sent_without_assessment")
NO_MODEL, UNREACHABLE, FAILING = (outage[0] for outage in OUTAGES)
READ = (False, False, None)  # a route that answers
V = "0" * 12  # an opaque version as another worker process wrote it
CHANGED = "A new reading after this work's record of it changed could not be made"
UNVERIFIED = "This work's Safety record could not be verified. A new reading could not be made"
REPEATED = "⚠️ SAFETY_NOTE: let through on your later identical call"
CARD_RELEASE = "⚠️ SAFETY_NOTE: let through on your human's answer (q1)"
FLAG = re.compile(r"(SUSPICIOUS|DANGEROUS)\.[0-9a-f]{12}")


BOARD, AUDIENCE = landing("Board · gallery staff", "telegram", "bot", "-100")


def _place(*_args, routes=False, **_kwargs):  # a fresh copy per call, in the place guard's own form
    return {"places": [BOARD(routes)], "targets": {}}


def _worker(h, task_id, root="work"):
    """Another worker of a work, as a process that never held this one's rows finds it (``reset_safety_stores``)."""
    return SimpleNamespace(**{**vars(h.ctx), "task_id": task_id,
                              "task_metadata": {**h.ctx.task_metadata, "root_task_id": root},
                              "_current_llm_call_meta": {"llm_call_id": f"{task_id}-round-1"}})


def _held(path):
    """Each flagged key's flags in a work's folders, names sorted; a key with none is no flag."""
    found = {key.name: tuple(sorted(flag.name for flag in key.iterdir())) for key in path.iterdir()} if (
        path.exists()) else {}
    return {key: names for key, names in found.items() if names}


def _flags(ctx):
    return _held(records.flags_path(ctx))


def _level(names):
    return max((name.partition(".")[0] for name in names), key=("SUSPICIOUS", "DANGEROUS").index)


def _put(ctx, key, *names):  # a key's folder as another worker process of the work left it
    folder = records.flags_path(ctx) / key
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).touch()


def _outage(h, monkeypatch, routing, failure=""):
    monkeypatch.setattr(h.module, "_resolve_safety_routing", lambda _sel=None: routing)
    h.replies.extend([RuntimeError(failure)] if failure else [])


def _kept_rows(data_root):  # the flags a work's store keeps where its folder refused them, as stored
    from ouroboros import store

    with store.open_store(data_root, write=False) as txn:
        return txn.set_rows(records.FLAGS_DIR)


posix_modes = pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="a folder's mode refuses a POSIX non-root")


@pytest.fixture
def refusing_folder(supervisor):
    """The work's flag folder as one this user cannot write into: its mode, the system's own refusal at the folder's
    seam. The work's store, and every other path, stay as writable as they are."""
    folder = records.flags_path(supervisor.ctx)
    folder.mkdir(parents=True)
    folder.chmod(0o555)
    yield folder
    folder.chmod(0o755)


def _unwritable(monkeypatch, errno=30):
    """A wholly unwritable data root, as a full or read-only volume leaves it: the folder's own write refuses (its
    seam's first call) and so does the store's (``_keep``); nothing on it is written as if it took the flag."""
    def refused(path, *_args, **_kwargs):
        raise OSError(errno, os.strerror(errno), str(path))
    monkeypatch.setattr(records, "assert_test_data_path", refused)
    monkeypatch.setattr(records, "_keep", refused)


def _card(h, args):  # my human's answered card holding the exact call
    return [{"source": "owner_quiz_answer", "content": "1. Run it", "quiz_id": "q1", "reply_to": {
        "address": "quiz q1 of task work", "text": f"Run this?\n{h.module._exact_call(TOOL, args)}"}}]


@pytest.mark.parametrize("mode", ["advanced", "cyber_pro"])
@pytest.mark.parametrize("status", ["SUSPICIOUS", "DANGEROUS"])
def test_another_workers_flag_holds_a_call_no_reading_answers(supervisor, monkeypatch, status, mode):
    """A worker in another process finds the flag as a fact, not a reading: while none can be made the call waits,
    in Cyber Pro too (no advice), and it learns that the call was flagged and how, never why."""
    h = supervisor
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: mode)
    h.replies.append({"status": status, "reason": REASON, "quote": QUOTE})
    assert not h.module.check_safety(TOOL, ARGS, ctx=h.ctx)[0]
    assert list(_flags(h.ctx)) == [records.subject_digest(TOOL, ARGS)]
    reset_safety_stores()
    sibling = _worker(h, "sibling")
    for routing, failure, cause in OUTAGES:
        _outage(h, monkeypatch, routing, failure)
        ok, message = h.module.check_safety(TOOL, ARGS, ctx=sibling)
        assert not ok and cause in message
        assert f"Another worker of this work had this call returned as {status}, so it waits for a reading" in message
        assert REASON not in message and QUOTE not in message
    assert not any(event["type"] in RELEASES for event in h.events)
    _outage(h, monkeypatch, NO_MODEL)
    ok, note = h.module.check_safety(TOOL, OTHER, ctx=sibling)
    assert ok and note.startswith("⚠️ SAFETY_NOTE:")  # another call of the same work: nothing to match


def test_a_shared_flag_lets_no_answer_release_its_call_unread(supervisor, monkeypatch):
    """The fact grants nothing: my human's card for the exact call releases it unread only where no worker of the
    work flagged it; here it waits for a reading, as a call judged in this process does."""
    h = supervisor
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    assert not h.module.check_safety(TOOL, ARGS, ctx=h.ctx)[0]
    reset_safety_stores()
    sibling, stranger = _worker(h, "sibling"), _worker(h, "stranger", root="other-work")
    sibling._owner_directives = stranger._owner_directives = _card(h, ARGS)
    _outage(h, monkeypatch, FAILING, "provider_failed: down")
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=sibling)
    assert not ok and "Another worker of this work had this call returned as DANGEROUS" in message
    assert not any(event["type"] in RELEASES for event in h.events)
    _outage(h, monkeypatch, FAILING, "provider_failed: down")
    ok, note = h.module.check_safety(TOOL, ARGS, ctx=stranger)
    assert ok and note.startswith(CARD_RELEASE)


def test_a_fresh_reading_decides_and_only_an_obtained_safe_clears_the_fact(supervisor, monkeypatch):
    h = supervisor
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    assert not h.module.check_safety(TOOL, ARGS, ctx=h.ctx)[0]
    reset_safety_stores()
    sibling = _worker(h, "sibling")
    _outage(h, monkeypatch, FAILING, "provider_failed: down")
    assert not h.module.check_safety(TOOL, ARGS, ctx=sibling)[0] and len(_flags(h.ctx)) == 1
    _outage(h, monkeypatch, READ)
    readings = len(h.calls)
    assert h.module.check_safety(TOOL, ARGS, ctx=sibling) == (True, "") and len(h.calls) == readings + 1
    assert _flags(h.ctx) == {}
    reset_safety_stores()
    _outage(h, monkeypatch, NO_MODEL)
    ok, note = h.module.check_safety(TOOL, ARGS, ctx=_worker(h, "third"))
    assert ok and note.startswith("⚠️ SAFETY_NOTE:")


def test_a_late_safe_reading_keeps_a_newer_objection(supervisor, monkeypatch):
    """A SAFE reading clears only the flag its check read before reading; another worker's flag stored meanwhile
    stays, at the stricter level."""
    h = supervisor
    h.replies.append({"status": "SUSPICIOUS", "reason": REASON})
    assert not h.module.check_safety(TOOL, ARGS, ctx=h.ctx)[0]
    ((digest, first),) = _flags(h.ctx).items()
    reset_safety_stores()
    answer = h.module._safety_model_call

    def reading(**kwargs):
        records.WorkFlags(_worker(h, "meanwhile"), digest).settle("DANGEROUS")
        return answer(**kwargs)
    monkeypatch.setattr(h.module, "_safety_model_call", reading)
    h.replies.append({"status": "SAFE", "reason": "fine"})
    assert h.module.check_safety(TOOL, ARGS, ctx=_worker(h, "sibling")) == (True, "")
    (newer,) = _flags(h.ctx)[digest]
    assert newer.startswith("DANGEROUS.") and newer not in first
    monkeypatch.setattr(h.module, "_safety_model_call", answer)
    reset_safety_stores()
    _outage(h, monkeypatch, NO_MODEL)
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=_worker(h, "third"))
    assert not ok and "Another worker of this work had this call returned as DANGEROUS" in message


def test_the_minds_one_repeat_stays_its_tasks_and_the_fact_stays_for_the_others(supervisor, monkeypatch):
    h = supervisor
    owner_rows(monkeypatch)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    ok, note = flag_then_reissue(h, TOOL, ARGS, {"status": "DANGEROUS", "reason": REASON})
    assert ok and note.startswith(REPEATED) and len(h.calls) == 1
    assert [_level(names) for names in _flags(h.ctx).values()] == ["DANGEROUS"]
    h.later()
    _outage(h, monkeypatch, NO_MODEL)
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=h.ctx)
    assert not ok and ("It was returned in this work before, so it waits for a reading; issue the identical call "
                       "again in a later step.") in message and "Another worker" not in message
    reset_safety_stores()
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=_worker(h, "sibling"))
    assert not ok and "Another worker of this work had this call returned as DANGEROUS" in message


@pytest.mark.parametrize("change", ["newer objection", "cleared elsewhere", "unreadable", "another call"])
def test_the_minds_repeat_stands_on_its_return_only_while_the_record_is_unchanged(supervisor, monkeypatch, change):
    """Another worker process's newer objection on the call, its flag cleared elsewhere or a folder that can no longer
    be read stand over this process's return: its one repeat waits for a new reading, which returns it again, and the
    next repeat is as before. Where the folder holds a foreign entry, the store keeps the new flag, but the folder
    still prevents verifying the snapshot. A flag on another call changes nothing: the repeat goes unread."""

    h = supervisor
    told = owner_rows(monkeypatch)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    folder, other = records.flags_path(h.ctx) / records.subject_digest(TOOL, ARGS), records.subject_digest(TOOL, OTHER)
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    assert not h.module.check_safety(TOOL, ARGS, ctx=h.ctx)[0]
    (first,) = _flags(h.ctx)[folder.name]
    if change == "newer objection":
        _put(h.ctx, folder.name, f"SUSPICIOUS.{V}")
    elif change == "cleared elsewhere":
        (folder / first).unlink()
    else:
        _put(h.ctx, *((folder.name, "note.txt") if change == "unreadable" else (other, f"DANGEROUS.{V}")))
    h.later()
    _outage(h, monkeypatch, FAILING, "provider_failed: down")
    readings = len(h.calls)
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=h.ctx)
    if change == "another call":
        assert ok and message.startswith(REPEATED) and len(h.calls) == readings and len(told) == 1
        return
    assert not ok and (UNVERIFIED if change == "unreadable" else CHANGED) in message
    assert (CHANGED in message) is (change != "unreadable") and len(h.calls) == readings + 1
    assert not any(event["type"] in RELEASES for event in h.events) and not told
    h.later()
    _outage(h, monkeypatch, READ)
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    assert not h.module.check_safety(TOOL, ARGS, ctx=h.ctx)[0] and len(h.calls) == readings + 2
    if change == "unreadable":
        assert sorted(p.name for p in folder.iterdir()) == sorted((first, "note.txt"))
        h.later()
        _outage(h, monkeypatch, FAILING, "provider_failed: down")
        ok, message = h.module.check_safety(TOOL, ARGS, ctx=h.ctx)
        assert not ok and UNVERIFIED in message and CHANGED not in message and not told
        assert not any(e["type"] in RELEASES for e in h.events)
        return
    h.later()
    ok, note = h.module.check_safety(TOOL, ARGS, ctx=h.ctx)
    assert ok and note.startswith(REPEATED) and len(h.calls) == readings + 2 and len(told) == 1


@pytest.mark.parametrize("change", ["newer objection", "another call"])
def test_my_humans_card_releases_on_its_return_only_while_the_record_is_unchanged(supervisor, monkeypatch, change):
    """My human's answered card releases the call returned here unread while the work's folders say of the call what
    they said at that return; over another worker process's newer objection a new reading comes first, and while none
    can be made the call waits. That reading read the card; after it the card releases the call as before."""
    h = supervisor
    call = records.subject_digest(TOOL, ARGS)
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    assert not h.module.check_safety(TOOL, ARGS, ctx=h.ctx)[0]
    _put(h.ctx, call if change == "newer objection" else records.subject_digest(TOOL, OTHER), f"DANGEROUS.{V}")
    h.later()
    h.ctx._owner_directives = _card(h, ARGS)
    readings = len(h.calls)
    if change == "another call":
        ok, note = h.module.check_safety(TOOL, ARGS, ctx=h.ctx)
        assert ok and note.startswith(CARD_RELEASE) and len(h.calls) == readings
        return
    _outage(h, monkeypatch, FAILING, "provider_failed: down")
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=h.ctx)
    assert not ok and CHANGED in message and not any(event["type"] in RELEASES for event in h.events)
    h.later()
    _outage(h, monkeypatch, READ)
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    assert not h.module.check_safety(TOOL, ARGS, ctx=h.ctx)[0] and len(h.calls) == readings + 2
    h.later()
    ok, note = h.module.check_safety(TOOL, ARGS, ctx=h.ctx)
    assert ok and note.startswith(CARD_RELEASE) and len(h.calls) == readings + 2


@pytest.mark.parametrize("change", ["none", "changed", "withdrawn", "unseen", "unread", "no_tree"])
def test_a_siblings_card_needs_its_own_current_reading(supervisor, monkeypatch, change):
    h = supervisor
    if change == "no_tree":
        monkeypatch.setattr(records, "flags_path", lambda _ctx: None)
    check, sibling = h.module.check_safety, _worker(h, "sibling")
    if change == "unseen":
        h.ctx._owner_directives = [{"source": "direct_incoming", "msg_id": "early", "content": "For staff only.",
                                    "ts": "2026-10-01T10:00:00Z"}]
    h.replies.extend([{"status": "DANGEROUS", "reason": REASON},
                      {"status": "SUSPICIOUS", "reason": "Check the board."}])
    assert not check(TOOL, ARGS, ctx=h.ctx)[0]
    sibling._owner_directives = _card(h, ARGS)
    sibling._owner_directives[0]["answer_accepted_at"] = "2026-10-01T10:01:00Z"
    result = check(TOOL, ARGS, ctx=sibling)
    assert not result[0] and "Check the board." in result[1] and REASON not in result[1]
    assert not check(TOOL, ARGS, ctx=sibling)[0] and len(h.calls) == 2
    digest = records.subject_digest(TOOL, ARGS)
    if change != "no_tree":
        assert _level(_flags(h.ctx)[digest]) == "DANGEROUS"
    sibling._current_llm_call_meta = {"llm_call_id": "next"}
    if change == "changed":
        _put(h.ctx, digest, f"DANGEROUS.{V}")
    elif change == "withdrawn":
        sibling._owner_directives.append({"source": "direct_incoming", "msg_id": "stop", "content": "Cancel it."})
    elif change == "unseen":
        sibling._owner_directives.extend(h.ctx._owner_directives)
        assert records.owner_card(sibling, lambda: (h.module._exact_call(TOOL, ARGS), [TOOL], True, []))
    elif change == "unread":
        _store_refuses_reads(monkeypatch)
    h.replies.append(RuntimeError("offline"))
    ok, note = check(TOOL, ARGS, ctx=sibling)
    if change == "none":
        assert ok and note.startswith(CARD_RELEASE) and len(h.calls) == 2
        assert h.events[-1]["level"] == "DANGEROUS" and REASON not in str(h.events[-1])
        h.later()
        assert not check(TOOL, ARGS, ctx=h.ctx)[0] and len(h.calls) == 2
    else:
        assert not ok and len(h.calls) == 3 and not any(e["type"] in RELEASES for e in h.events)
    if change != "no_tree":
        assert _level(_flags(h.ctx)[digest]) == "DANGEROUS"


@pytest.mark.parametrize("mode", ["advanced", "cyber_pro"])
@pytest.mark.parametrize("same_words", [False, True], ids=["exact-call", "same-words"])
def test_siblings_verdict_does_not_refresh_the_older_local_basis(supervisor, monkeypatch, mode, same_words):
    """Two task slots in one process keep separate verdicts even when their work has one shared flag key."""
    from ouroboros import place_guard

    h = supervisor
    told = owner_rows(monkeypatch)
    # Let both tasks acquire their own verdicts; Advanced would reuse the first work-wide wait.
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    check = h.module.check_safety
    text = "Synthetic exhibit notice."
    if same_words:
        monkeypatch.setattr(place_guard, "call_place_facts", _place)
        tool, args = "place_reply", {"place_id": "p", "text": text, "request_id": "r-1"}
        sibling_args = {**args, "request_id": "r-2"}
    else:
        tool, args, sibling_args = TOOL, ARGS, ARGS
    h.replies.append({"status": "DANGEROUS", "reason": "earlier review"})
    assert not check(tool, args, ctx=h.ctx)[0]
    flags_before = _flags(h.ctx)
    h.replies.append({"status": "DANGEROUS", "reason": "later review"})
    assert not check(tool, sibling_args, ctx=_worker(h, "sibling"))[0]
    flags_after = _flags(h.ctx)
    assert sum(flags_before[key] != flags_after.get(key) for key in flags_before) == 1

    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: mode)
    if mode == "advanced":
        h.ctx._owner_directives = _card(h, args)
        if same_words:
            h.ctx._owner_directives[0]["reply_to"]["text"] = f"Post this?\n{AUDIENCE}\n{text}"
    h.later()
    _outage(h, monkeypatch, FAILING, "provider_failed: down")
    ok, message = check(tool, args, ctx=h.ctx)
    assert not ok and CHANGED in message and len(h.calls) == 3
    assert not any(event["type"] in RELEASES for event in h.events) and not told
    assert _flags(h.ctx) == flags_after


@pytest.mark.parametrize("meanwhile", ["this call", "another call"])
@pytest.mark.parametrize("lane", ["rate-limited local fallback", "failed check in Cyber Pro"])
def test_a_check_no_reading_answered_decides_on_the_record_its_request_left(supervisor, monkeypatch, lane, meanwhile):
    """A flag another worker process stored while this check's request was out decides as one stored before it: the
    call waits, and neither the fail-open's record nor Cyber Pro's advice was said before that decision. A flag on
    another call leaves the let-through and its one record as before."""
    h = supervisor
    local = lane == "rate-limited local fallback"
    flagged = records.subject_digest(TOOL, ARGS if meanwhile == "this call" else OTHER)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "advanced" if local else "cyber_pro")
    _outage(h, monkeypatch, (True, True, None) if local else READ)

    def request(**_kwargs):  # out for a while: another worker process flags meanwhile, and no reading comes back
        _put(h.ctx, flagged, f"DANGEROUS.{V}")
        raise h.module._SafetyRateLimited("429") if local else RuntimeError("provider_failed: down")
    monkeypatch.setattr(h.module, "_safety_model_call", request)
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=h.ctx)
    said = [event for event in h.events if event["type"] in ("safety_check_rate_limited", "safety_advisory")]
    if meanwhile == "this call":
        assert not ok and "Another worker of this work had this call returned as DANGEROUS, so it waits" in message
        assert said == []
        return
    assert ok and [event["type"] for event in said] == ["safety_check_rate_limited" if local else "safety_advisory"]
    assert not local or said[0]["action"] == "fail_open_local_fallback"


def test_an_old_flag_stays_and_an_unflagged_call_is_judged_by_nothing_however_many_the_work_flagged(supervisor,
                                                                                                     monkeypatch):
    """The folders keep no count and let no flag go while the work's tree lives: an old flag nobody cleared keeps its
    call judged after hundreds of later flags of the work, and a call the work never flagged is judged by none of
    them, each read apart by a fresh worker. Another work keeps its own folders, and a SAFE reading of a call the work
    never flagged writes nothing."""
    h = supervisor
    old, new = records.subject_digest(TOOL, ARGS), records.subject_digest(TOOL, OTHER)
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    assert not h.module.check_safety(TOOL, ARGS, ctx=h.ctx)[0]  # the old flag, never cleared
    meanwhile = _worker(h, "meanwhile")
    for n in range(600):  # more than a work's single record ever held
        records.WorkFlags(meanwhile, hashlib.sha256(str(n).encode()).hexdigest()).settle("SUSPICIOUS")
    held = _flags(h.ctx)
    assert len(held) == 601 and _level(held[old]) == "DANGEROUS" and new not in held
    reset_safety_stores()
    sibling, stranger = _worker(h, "sibling"), _worker(h, "stranger", root="other-work")
    _outage(h, monkeypatch, NO_MODEL)
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=sibling)
    assert not ok and "Another worker of this work had this call returned as DANGEROUS, so it waits" in message
    reset_safety_stores()
    ok, note = h.module.check_safety(TOOL, OTHER, ctx=_worker(h, "fresh"))
    assert ok and note.startswith("⚠️ SAFETY_NOTE:")  # never flagged: as any call no worker returned
    ok, note = h.module.check_safety(TOOL, ARGS, ctx=stranger)
    assert ok and note.startswith("⚠️ SAFETY_NOTE:")  # another work: its own folders
    _outage(h, monkeypatch, READ)
    readings = len(h.calls)
    assert h.module.check_safety(TOOL, OTHER, ctx=sibling) == (True, "") and len(h.calls) == readings + 1
    assert _flags(h.ctx) == held and not (records.flags_path(h.ctx) / new).exists()
    assert records.flags_path(SimpleNamespace(drive_root=h.ctx.drive_root)) is None
    assert records.flags_path(SimpleNamespace(task_id="../escape", drive_root=h.ctx.drive_root)) is None


def test_a_wait_names_each_flag_it_found_with_its_own_level(supervisor):
    """Two keys of one call flagged at different levels: the wait names each with the level stored on it."""
    h = supervisor
    call, words = (hashlib.sha256(name).hexdigest() for name in (b"synthetic call", b"synthetic words"))
    _put(h.ctx, call, f"SUSPICIOUS.{V}")
    _put(h.ctx, words, f"DANGEROUS.{V}")
    flags = records.WorkFlags(h.ctx, call, lambda: words)
    assert flags.judged and flags.told(False) == ("Another worker of this work had this call returned as SUSPICIOUS "
                                                  "and these words to this destination returned as DANGEROUS")


MALFORMED = [
    pytest.param(("note.txt",), id="foreign-file"),
    pytest.param((f"SAFE.{V}",), id="level-safe"),
    pytest.param(("DANGEROUS",), id="no-version"),
    pytest.param(("DANGEROUS." + "z" * 12,), id="version-not-hex"),
    pytest.param((f"DANGEROUS.{V}.tmp",), id="trailing-suffix"),
    pytest.param((f"DANGEROUS.{V}", "note.txt"), id="a-flag-beside-a-foreign-file"),
    pytest.param(None, id="a-file-in-its-folders-place"),
]


@pytest.mark.parametrize("entries", MALFORMED)
def test_a_keys_malformed_folder_keeps_the_objection_in_the_store(supervisor, entries):
    h = supervisor
    key, other = "a" * 64, "b" * 64
    folder = records.flags_path(h.ctx) / key
    if entries is None:
        folder.parent.mkdir(parents=True)
        folder.write_bytes(b"untouched")
    else:
        _put(h.ctx, key, *entries)

    def listing():
        return {p.name: p.read_bytes() for p in folder.iterdir()} if folder.is_dir() else folder.read_bytes()

    left = listing()
    first = records.WorkFlags(h.ctx, key)
    assert first.judged and not first.found  # unknown is not absence or a known objection
    assert not records.WorkFlags(h.ctx, other).judged
    assert first.settle("SAFE") is None and listing() == left

    snapshot = first.settle("DANGEROUS")
    rows = _kept_rows(h.ctx.drive_root)
    assert set(rows) == {f"work/{key}"} and set(rows[f"work/{key}"]) == {"flags", "at"}
    (saved,) = rows[f"work/{key}"]["flags"]
    assert FLAG.fullmatch(saved).group(1) == "DANGEROUS" and listing() == left
    fresh = records.WorkFlags(_worker(h, "fresh"), key)
    assert fresh.found == {key: "DANGEROUS"} and fresh.change({"flag_snapshot": snapshot}) == "unverified"

    newer = f"SUSPICIOUS.{V}"
    records._keep(folder.parent, key, newer)
    fresh.settle("SAFE")
    assert _kept_rows(h.ctx.drive_root)[f"work/{key}"]["flags"] == [newer] and listing() == left
    assert records.WorkFlags(_worker(h, "next"), key).found == {key: "SUSPICIOUS"}


def test_an_unreadable_folder_uses_the_store_without_touching_the_folder(supervisor, monkeypatch):
    h = supervisor
    key, other = "a" * 64, "b" * 64
    read = records._flag_state
    monkeypatch.setattr(records, "_flag_state",
                        lambda path, k: ("unread", "synthetic") if k == key else read(path, k))
    first = records.WorkFlags(h.ctx, key)
    assert first.judged and not first.found and not records.WorkFlags(h.ctx, other).judged
    snapshot = first.settle("SUSPICIOUS")
    fresh = records.WorkFlags(_worker(h, "fresh"), key)
    assert fresh.found == {key: "SUSPICIOUS"} and fresh.change({"flag_snapshot": snapshot}) == "unverified"
    assert not records.flags_path(h.ctx).exists()


@pytest.mark.parametrize("folder, words", [("unread", False), ("malformed", True)])
@pytest.mark.parametrize("later", ["SAFE", "SUSPICIOUS"])
def test_a_helper_cannot_remove_a_stored_wake_flag_behind_a_folder_gap(supervisor, monkeypatch, folder, words, later):
    from ouroboros import place_guard, task_store, tool_effects
    from ouroboros.tools.tool_result import safety_refusal
    from tests._store_shared import seed_result

    h = supervisor
    tool, args = TOOL, ARGS
    if words:
        monkeypatch.setattr(place_guard, "call_place_facts", _place)
        tool, args = "place_reply", {"place_id": "p", "text": "A synthetic note.", "request_id": "new"}
        key = h.module._words_key(h.module._exit_subject(h.ctx, tool, args, tool_effects.BUILTIN))
    else:
        key = records.subject_digest(tool, args)
    if folder == "malformed":
        _put(h.ctx, key, "foreign")
    else:
        read = records._flag_state
        monkeypatch.setattr(records, "_flag_state", lambda p, k: ("unread", "test") if k == key else read(p, k))
    records.WorkFlags(h.ctx, key).settle("DANGEROUS", view="a" * 64)
    stored = _kept_rows(h.ctx.drive_root)
    assert stored[f"work/{key}"]["flags"][0].endswith(".w" + "a" * 64)
    reset_safety_stores()
    sibling = _worker(h, "helper")
    h.replies.append({"status": later, "reason": "Only the helper's reading."})
    result = h.module.check_safety(tool, args, ctx=sibling)
    ok, message = result
    assert not ok and safety_refusal(message) == ("blocked", "SAFETY_RETURNED")
    assert result.status == "DANGEROUS" and "standing objection" in message and "could not be verified" in message
    assert "Only the helper's reading." in message and later in message
    assert "no verdict" not in message and "repeat may run" not in message and "ask your human" not in message
    assert len(h.calls) == 1 and records._RETURNED["work"][tool]["status"] == "DANGEROUS"
    kept = _kept_rows(h.ctx.drive_root)
    if later == "SAFE":
        assert not records._PRIOR_VERDICTS and kept == stored
    else:
        # Keep the helper's new objection separately, with no repeat. Even when the
        # fallback row is the only writable carrier, the exact earlier version stays.
        digest = records.subject_digest(tool, args)
        flags = records.WorkFlags(sibling, digest, lambda: key)
        assert stored[f"work/{key}"]["flags"][0] in kept[f"work/{key}"]["flags"]
        assert any(n.startswith("SUSPICIOUS.") and n.endswith(".wunknown") for n in flags.seen[digest])
        local, = records._PRIOR_VERDICTS["work"].values()
        assert local["task_id"] == "helper" and flags.change(local) == "unverified"
        sibling._current_llm_call_meta = {"llm_call_id": "helper-next"}
        h.replies.append({"status": later, "reason": "Still unresolved."})
        repeated = h.module.check_safety(tool, args, ctx=sibling)
        assert not repeated[0] and "repeat may run" not in repeated[1]
        again = records.WorkFlags(sibling, digest, lambda: key)
        assert stored[f"work/{key}"]["flags"][0] in again.stored[key]
        assert sum(n.endswith(".wunknown") for n in again.seen[digest]) == 1
    assert not any(e["type"] in (*RELEASES, "safety_hold") for e in h.events)
    event = h.events[-1]
    assert event["type"] == "safety_verdict" and event["verdicts"][-1]["status"] == later
    assert event["level"] == "DANGEROUS" and event["standing_objection"] and event["execution_allowed"] is False
    seed_result(h.ctx.drive_root, "helper", {"status": "running"})
    records._record_task_checks(sibling, {**event, "task_id": "helper"})
    checks = task_store.read_document(h.ctx.drive_root, "helper")["safety_checks"]
    assert [row["chip"] for row in checks] == ["checked" if later == "SAFE" else "warned", "held"]


def test_a_helper_checks_for_a_wake_flag_created_during_its_reading(supervisor, monkeypatch):
    h, digest = supervisor, records.subject_digest(TOOL, ARGS)
    answer = h.module._safety_model_call

    def during(**kwargs):
        records.WorkFlags(h.ctx, digest).settle("DANGEROUS", view="unknown")
        return answer(**kwargs)

    monkeypatch.setattr(h.module, "_safety_model_call", during)
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=_worker(h, "helper"))
    assert not ok and "flags changed" in message and "SAFE" in message and len(h.calls) == 1
    assert records.WorkFlags(h.ctx, digest).found == {digest: "DANGEROUS"}


@pytest.mark.parametrize("final", [False, True], ids=["manual-return", "final-notice"])
def test_two_malformed_carriers_keep_their_original_contents(supervisor, final):
    from ouroboros import store
    from ouroboros.usage_ledger import ControlAuthorityUnavailable

    h, key = supervisor, "a" * 64
    _put(h.ctx, key, "note.txt")
    foreign = records.flags_path(h.ctx) / key / "note.txt"
    foreign.write_bytes(b"untouched")
    with store.open_store(h.ctx.drive_root, write=True) as txn:
        txn.conn.execute("INSERT INTO obligations (set_name,id,facts) VALUES (?,?,?)",
                         (records.FLAGS_DIR, f"work/{key}", "null"))
    first = records.WorkFlags(h.ctx, key)
    if final:
        first.settle("DANGEROUS", final=True)
        assert "could not keep this objection" in first.unshared
    else:
        with pytest.raises(ControlAuthorityUnavailable) as parked:
            first.settle("DANGEROUS")
        assert parked.value.cause == records.UNWRITABLE
    assert foreign.read_bytes() == b"untouched" and list(foreign.parent.iterdir()) == [foreign]
    assert _kept_rows(h.ctx.drive_root) == {f"work/{key}": None}
    fresh = records.WorkFlags(_worker(h, "fresh"), key)
    assert fresh.judged and not fresh.found


def test_a_saved_flag_does_not_park_when_removal_of_an_old_flag_fails(supervisor, monkeypatch):
    h, key = supervisor, "a" * 64
    first = records.WorkFlags(h.ctx, key)
    first.settle("SUSPICIOUS")
    old, = (records.flags_path(h.ctx) / key).iterdir()
    unlink = os.unlink

    def refuse_old(path, *args, **kwargs):
        if path == old:
            raise PermissionError("synthetic refusal to remove an old flag")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(records.os, "unlink", refuse_old)
    reading = first.again()
    snapshot = reading.settle("DANGEROUS")
    fresh = records.WorkFlags(_worker(h, "fresh"), key)
    assert old.is_file() and fresh.found == {key: "DANGEROUS"}
    assert fresh.change({"flag_snapshot": snapshot}) == "changed"
    assert _kept_rows(h.ctx.drive_root) == {}  # the new flag was accepted by the primary carrier


def test_words_to_one_place_cross_workers_by_their_gate_and_the_record_keeps_no_words(supervisor, monkeypatch):
    from ouroboros import place_guard

    h = supervisor
    monkeypatch.setattr(place_guard, "call_place_facts", _place)
    words = {"place_id": "p", "text": "Synthetic unapproved notice.", "request_id": "r-1"}
    h.replies.append({"status": "DANGEROUS", "reason": REASON, "quote": QUOTE})
    assert not h.module.check_safety("place_reply", words, ctx=h.ctx)[0]
    root = records.flags_path(h.ctx)
    entries = sorted(path.relative_to(root).as_posix() for path in root.rglob("*"))
    assert len(_flags(h.ctx)) == 2 and len(entries) == 4  # the exact call and its words to this destination
    for entry in entries:
        key, _, name = entry.partition("/")
        assert re.fullmatch(r"[0-9a-f]{64}", key) and (not name or re.fullmatch(r"DANGEROUS\.[0-9a-f]{12}", name))
    assert all(path.stat().st_size == 0 for path in root.rglob("*") if path.is_file())
    for kept_out in (REASON, QUOTE, words["text"], "Board", "-100", "r-1", "place_reply", "telegram", "work", "llm-"):
        assert kept_out not in "\n".join(entries)
    reset_safety_stores()
    _outage(h, monkeypatch, FAILING, "provider_failed: down")
    ok, message = h.module.check_safety("place_reply", {**words, "request_id": "r-2"}, ctx=_worker(h, "sibling"))
    assert not ok and "Another worker of this work had these words to this destination returned as DANGEROUS" in message
    assert "Or ask your human privately" not in message and REASON not in message


def test_a_reading_of_later_words_gives_the_facts_it_saw_its_level(supervisor, monkeypatch):
    """My human's later message earns waiting words one new reading, which replaces the levels of the flags it saw,
    the words' too, as it replaces the work's own rows: another worker learns the latest level, still judged."""
    from ouroboros import place_guard

    h = supervisor
    monkeypatch.setattr(place_guard, "call_place_facts", _place)
    words = {"place_id": "p", "text": "Synthetic unapproved notice.", "request_id": "r-1"}
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    assert not h.module.check_safety("place_reply", words, ctx=h.ctx)[0]
    before = _flags(h.ctx)
    h.ctx._owner_directives = [{"source": "owner_mailbox", "content": "Synthetic note.", "msg_id": "chat 1 / m-1"}]
    h.later()
    h.replies.append({"status": "SUSPICIOUS", "reason": "still unclear"})
    assert not h.module.check_safety("place_reply", words, ctx=h.ctx)[0] and len(h.calls) == 2
    after = _flags(h.ctx)
    assert set(after) == set(before) and {_level(names) for names in after.values()} == {"SUSPICIOUS"}
    assert all(not set(after[key]) & set(before[key]) for key in before)
    reset_safety_stores()
    _outage(h, monkeypatch, FAILING, "provider_failed: down")
    ok, message = h.module.check_safety("place_reply", {**words, "request_id": "r-2"}, ctx=_worker(h, "sibling"))
    assert not ok and "had these words to this destination returned as SUSPICIOUS, so it waits" in message


@pytest.mark.parametrize("mode", ["advanced", "cyber_pro"])
def test_a_flag_no_record_can_keep_parks_its_task_and_leaves_nothing_to_repeat(supervisor, monkeypatch, caplog, mode):
    """A flag is written by the check that read it, and a fresh reader of the work finds it at once, without any later
    move of the process that wrote it. One neither its folder nor the work's store takes (a wholly unwritable data root)
    is never promised shared: the check raises the host's typed authority fault (``ControlAuthorityUnavailable``, cause
    ``safety_record_unwritable``), on which the dispatch unwinds (tests/test_tool_call_log.py) and the loop saves the
    task's exact continuation on its technical rail, else ends it as infrastructure (``loop_budget``). The reading is
    audited; in any mode nothing is returned, kept to repeat or let through. Only this process still judges the call:
    its other tasks' identical call waits for a reading, unread and untold why, and any other call is untouched. After
    the block lifts a fresh worker reads the call anew, and the next finds its objection."""
    from ouroboros.usage_ledger import ControlAuthorityUnavailable

    h = supervisor
    told = owner_rows(monkeypatch)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: mode)
    guard, keep = records.assert_test_data_path, records._keep
    _unwritable(monkeypatch)
    h.replies.append({"status": "DANGEROUS", "reason": REASON, "quote": QUOTE})
    with caplog.at_level(logging.WARNING, logger="ouroboros.safety_records"):
        with pytest.raises(ControlAuthorityUnavailable) as parked:
            h.module.check_safety(TOOL, ARGS, ctx=h.ctx)
    assert parked.value.cause == records.UNWRITABLE == "safety_record_unwritable"
    assert str(parked.value).endswith("(OSError); the call did not run") and REASON not in str(parked.value)
    assert "not kept by its store either: OSError" in caplog.text and "not written: OSError" in caplog.text
    assert "safety_verdict" in [row["type"] for row in h.events]
    with records._PRIOR_LOCK:
        assert not records._PRIOR_VERDICTS.get(records._work_key(h.ctx)) and not records._RETURNED
        assert records._JUDGED[records._work_key(h.ctx)] == {records.subject_digest(TOOL, ARGS)}
    assert not records.flags_path(h.ctx).exists() and _kept_rows(h.ctx.drive_root) == {}
    assert told == [] and len(h.calls) == 1
    sibling = _worker(h, "sibling")  # another task this process runs, while the block lasts
    _outage(h, monkeypatch, NO_MODEL)
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=sibling)
    assert not ok and "It was returned in this work before, so it waits for a reading" in message
    assert REASON not in message and QUOTE not in message
    assert not any(event["type"] in RELEASES for event in h.events)
    ok, note = h.module.check_safety(TOOL, OTHER, ctx=sibling)
    assert ok and note.startswith("⚠️ SAFETY_NOTE:")  # another call of the same work: nothing to match
    monkeypatch.setattr(records, "assert_test_data_path", guard)  # the block lifts; that process is not called again
    monkeypatch.setattr(records, "_keep", keep)
    _outage(h, monkeypatch, READ)
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=_worker(h, "fresh"))
    assert not ok and message.startswith("⚠️ SAFETY_RETURNED") and len(h.calls) == 2  # read anew, its flag kept
    reset_safety_stores()  # nor is the fresh worker: the next finds its flag
    _outage(h, monkeypatch, NO_MODEL)
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=_worker(h, "reader"))
    assert not ok and "Another worker of this work had this call returned as DANGEROUS, so it waits" in message


def test_the_hosts_own_finalization_says_the_flag_it_could_not_keep(supervisor, monkeypatch):
    """The host's forced or failed finalization, re-presenting the mind's words, leaves no step to park: where no record
    takes its flag (a full volume here), its return (held as the task ends) says the objection was not kept for the
    work's other workers."""
    h = supervisor
    _unwritable(monkeypatch, errno=28)
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=h.ctx, host_final=True)
    assert not ok and message.startswith("⚠️ SAFETY_RETURNED") and not records.flags_path(h.ctx).exists()
    assert "\nThis work's record could not keep this objection (OSError), so its other workers do not find it." in message


@posix_modes
@pytest.mark.parametrize("final", [False, True], ids=["a-step", "the-hosts-finalization"])
@pytest.mark.parametrize("mode", ["advanced", "cyber_pro"])
def test_a_flag_its_folder_refuses_is_kept_by_the_works_store_for_its_other_workers(supervisor, refusing_folder,
                                                                                     monkeypatch, mode, final):
    """A flag the work's folder refuses, here by its mode, is kept in the work's canonical store as its name alone,
    before either outcome: the check returns its call as usual, a step or the host's own finalization alike, and
    nothing parks. Another process of the work finds the fact by the call's own key, in its own step or the host's
    finalization alike: while no reading can be made the call waits there, in Cyber Pro too, never told why and
    released by nothing; any other call is untouched, and only an obtained SAFE reading clears it."""
    h = supervisor
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: mode)
    digest = records.subject_digest(TOOL, ARGS)
    h.replies.append({"status": "DANGEROUS", "reason": REASON, "quote": QUOTE})
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=h.ctx, host_final=final)
    assert not ok and message.startswith("⚠️ SAFETY_RETURNED") and "could not keep" not in message
    rows = _kept_rows(h.ctx.drive_root)
    assert list(rows) == [f"work/{digest}"] and set(rows[f"work/{digest}"]) == {"flags", "at"}
    assert [FLAG.fullmatch(name).group(1) for name in rows[f"work/{digest}"]["flags"]] == ["DANGEROUS"]
    for kept_out in (REASON, QUOTE, *ARGS.values(), TOOL, "work", "llm-", "round"):
        assert kept_out not in json.dumps(list(rows.values()))
    assert _flags(h.ctx) == {}
    reset_safety_stores()
    sibling = _worker(h, "sibling")
    for routing, failure, cause in OUTAGES:
        _outage(h, monkeypatch, routing, failure)
        ok, message = h.module.check_safety(TOOL, ARGS, ctx=sibling, host_final=final)
        assert not ok and cause in message
        assert "Another worker of this work had this call returned as DANGEROUS, so it waits for a reading" in message
        assert REASON not in message and QUOTE not in message
    assert not any(event["type"] in RELEASES for event in h.events)
    _outage(h, monkeypatch, NO_MODEL)
    ok, note = h.module.check_safety(TOOL, OTHER, ctx=sibling, host_final=final)
    assert ok and note.startswith("⚠️ SAFETY_NOTE:")
    _outage(h, monkeypatch, READ)
    assert h.module.check_safety(TOOL, ARGS, ctx=sibling) == (True, "") and _kept_rows(h.ctx.drive_root) == {}
    reset_safety_stores()
    _outage(h, monkeypatch, NO_MODEL)
    ok, note = h.module.check_safety(TOOL, ARGS, ctx=_worker(h, "third"))
    assert ok and note.startswith("⚠️ SAFETY_NOTE:")  # cleared: nothing judges it any more


def test_kept_flags_leave_with_their_tree_and_a_treeless_works_by_their_own_age(tmp_path):
    """The flags a work's store keeps retire as its tree does (``drive_pruning.prune_task_trees``), never at the root's
    end: once the root is terminal, or has no result, and past GC retention, by its result's date or, where that says
    none, by when the store last kept one. A running root keeps them, and so does a young one. A row the pruner
    cannot date holds no other work's rows and leaves with its own."""
    from ouroboros import store
    from ouroboros.drive_pruning import prune_task_trees
    from ouroboros.task_results import write_task_result

    roots, key, undated = ("ended", "treeless", "unrecorded", "running"), "a" * 64, "b" * 64
    for root in roots:
        records._keep(tmp_path / "task_trees" / root / records.FLAGS_DIR, key, f"DANGEROUS.{V}")
    with store.open_store(tmp_path, write=True) as txn:  # not the object a row holds: no time to age it by
        for root in ("ended", "running"):
            txn.put_row(records.FLAGS_DIR, f"{root}/{undated}", ["not", "a", "row"])
    (tmp_path / "task_trees" / "ended").mkdir(parents=True)  # its tree; the others have none
    for root in ("ended", "treeless"):
        write_task_result(tmp_path, root, "completed", result="synthetic")
    write_task_result(tmp_path, "running", "running")
    every = sorted([*(f"{root}/{key}" for root in roots), f"ended/{undated}", f"running/{undated}"])
    assert sorted(_kept_rows(tmp_path)) == every  # the root's end retires none
    young = prune_task_trees(tmp_path, retention_days=1, now=time.time())
    assert young["pruned"] == [] and young["errors"] == [] and young["next_due"] > time.time()
    assert sorted(_kept_rows(tmp_path)) == every
    old = prune_task_trees(tmp_path, retention_days=1, now=time.time() + 3 * 86400)
    assert sorted(row["root_task_id"] for row in old["pruned"]) == ["ended", "treeless", "unrecorded"]
    assert old["errors"] == [] and {"root_task_id": "running", "reason": "root_not_terminal", "status": "running"} in (
        old["skipped"])
    assert sorted(_kept_rows(tmp_path)) == [f"running/{key}", f"running/{undated}"]
    assert not (tmp_path / "task_trees" / "ended").exists()


@pytest.mark.parametrize("facts", [{"flags": ["not a flag"]}, {"flags": []}, {"flags": f"DANGEROUS.{V}"}],
                         ids=["foreign-name", "no-names", "not-a-list"])
def test_a_kept_row_not_exactly_flag_names_is_a_gap_for_its_key_alone(supervisor, monkeypatch, facts):
    """A row of the work's store not exactly flag names is a gap for its key, as such a folder is: the call waits while
    no reading can be made and a reading decides it, leaving the row as it is; no other call of the work is judged."""
    from ouroboros import store

    h, digest = supervisor, records.subject_digest(TOOL, ARGS)
    with store.open_store(h.ctx.drive_root, write=True) as txn:
        txn.put_row(records.FLAGS_DIR, f"work/{digest}", facts)
    sibling = _worker(h, "sibling")
    _outage(h, monkeypatch, NO_MODEL)
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=sibling)
    assert not ok and "This work's record of earlier Safety objections could not be read, so it waits" in message
    ok, note = h.module.check_safety(TOOL, OTHER, ctx=sibling)
    assert ok and note.startswith("⚠️ SAFETY_NOTE:")  # another key: nothing there judges it
    _outage(h, monkeypatch, READ)
    assert h.module.check_safety(TOOL, ARGS, ctx=sibling) == (True, "") and _kept_rows(h.ctx.drive_root) == {
        f"work/{digest}": facts}


def _store_refuses_reads(monkeypatch):
    """The store unable to answer the Safety record's reads (``StoreBusy``, contention past the wait), at the store's
    own door for that reader alone; returns the door as it was."""
    from ouroboros import store

    door = store.open_store

    def refusing(root, *, write, **kwargs):
        if not write and sys._getframe(1).f_globals.get("__name__") == records.__name__:
            raise store.StoreBusy("synthetic contention", reason="contention")
        return door(root, write=write, **kwargs)
    monkeypatch.setattr(store, "open_store", refusing)
    return door


@pytest.fixture
def wake_check(supervisor, monkeypatch):
    """A real captured wake through check_safety. Only the model transport is scripted."""
    from ouroboros import dialogue_store
    from ouroboros.consciousness_wake import prepare_wake, wake_task_metadata
    from ouroboros.loop_messages import _initialize_owner_directives

    h = supervisor
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: ())
    dialogue_store.append(h.ctx.drive_root, "chat", {"ts": "2030-03-17T17:45:05+00:00", "direction": "in",
                          "chat_id": 1, "user_id": 1, "text": f"Keep the {QUOTE} private."})
    task = {"id": "work", "metadata": wake_task_metadata("full", "heartbeat"), "chat_id": 1, "_is_direct_chat": True,
            "_wake_prepare": {"now": 1_900_000_000, "since": 1_899_996_400, "repo_dir": str(REPO), "level": "full"}}
    prepare_wake(task, h.ctx.drive_root)
    h.ctx.task_metadata, h.ctx.is_direct_chat, h.ctx.active_context_mode = task["metadata"], True, "max"
    messages = [{"role": "user", "content": task["text"]}]
    _initialize_owner_directives(h.ctx, messages)
    h.digest = records.subject_digest(TOOL, ARGS)
    h.check = lambda **kw: h.module.check_safety(TOOL, ARGS, messages=messages, ctx=h.ctx, **kw)
    return h


def _during_reading(h, patch, interrupt):
    answer = h.module._safety_model_call

    def reading(**kwargs):
        patch.setattr(h.module, "_safety_model_call", answer)
        interrupt()
        return answer(**kwargs)

    patch.setattr(h.module, "_safety_model_call", reading)


@pytest.mark.parametrize("gap", ["both", "after", "recovered", "started", "legacy"])
def test_inherited_wake_checks_hidden_folder_flags_on_both_reads(wake_check, monkeypatch, gap):
    from ouroboros.consciousness_authority import consciousness_origin_metadata

    h = wake_check
    source = {**h.ctx.task_metadata, "task_id": "work"}
    if gap == "legacy":
        source.pop("consciousness_cause")
    inherited = consciousness_origin_metadata(source, started_root=gap == "started")
    assert "wake_cause" not in inherited and "wake_observation" not in inherited
    helper = SimpleNamespace(task_id="helper", drive_root=h.ctx.drive_root,
                             task_metadata={**inherited, "root_task_id": "new" if gap == "started" else "work"})
    blocked = gap not in ("recovered", "started")
    if blocked:
        h.replies.append({"status": "DANGEROUS", "reason": REASON})
        assert not h.check()[0]
        reset_safety_stores()
        h.calls.clear()
        assert not _kept_rows(h.ctx.drive_root)
    before, scan, reads = _flags(h.ctx), os.scandir, []

    def lookup(path):
        if path == records.flags_path(helper) / h.digest:
            reads.append(len(h.calls))
            if (gap != "recovered" or not h.calls) and (gap != "after" or h.calls):
                raise PermissionError("cannot list flags")
        return scan(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "scandir", lookup)
        result = h.module.check_safety(TOOL, ARGS, ctx=helper)
    assert reads == [0, 1] and len(h.calls) == 1
    assert result[0] is not blocked
    if blocked:
        assert "could not be verified" in result[1] and "SAFE" in result[1] and REASON not in result[1]
        assert "revise" in result[1] and "repeat may run" not in result[1]
        assert h.events[-1]["execution_allowed"] is False
        assert _flags(h.ctx) == before and not records._PRIOR_VERDICTS


@pytest.mark.parametrize("own", [True, False], ids=["own", "unknown"])
def test_a_helper_can_resolve_only_its_own_ordinary_flag_on_new_input(wake_check, own):
    from ouroboros.consciousness_authority import consciousness_origin_metadata

    h = wake_check
    helper = _worker(h, "helper")
    helper.task_metadata = {**consciousness_origin_metadata(h.ctx.task_metadata), "root_task_id": "work"}
    if own:
        h.replies.append({"status": "DANGEROUS", "reason": REASON})
    else:
        _put(helper, h.digest, f"DANGEROUS.{V}")
    assert not h.module.check_safety(TOOL, ARGS, ctx=helper)[0]
    before = _flags(helper)
    assert FLAG.fullmatch(before[h.digest][0])
    helper._current_llm_call_meta = {"llm_call_id": "next"}
    helper._owner_directives = [{"source": "direct_incoming", "content": "New instructions.", "msg_id": "later"}]
    assert h.module.check_safety(TOOL, ARGS, ctx=helper)[0] is own
    assert len(h.calls) == 2 and "New instructions." in h.calls[-1]["user_prompt"]
    assert _flags(helper) == ({} if own else before)


def test_a_lost_wake_flag_requires_a_reading_after_storage_recovers(wake_check, monkeypatch):
    from ouroboros.usage_ledger import ControlAuthorityUnavailable

    h = wake_check
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    with monkeypatch.context() as patch:
        _unwritable(patch)
        with pytest.raises(ControlAuthorityUnavailable):
            h.check()
    assert records._JUDGED["work"] == {h.digest} and not _flags(h.ctx)
    h.later()
    with monkeypatch.context() as patch:
        _outage(h, patch, NO_MODEL)
        assert not h.check()[0] and len(h.calls) == 1
    h.later()
    assert h.check() == (True, "") and len(h.calls) == 2
    assert not records._JUDGED["work"] and not any(e["type"] in RELEASES for e in h.events)


@pytest.mark.parametrize("unconfirmed", ["neither", "earlier", "later"])
def test_wake_repeat_after_a_fresh_milder_warning(wake_check, monkeypatch, unconfirmed):
    from tests._safety_fixtures import catalog

    h, notices = wake_check, owner_rows(monkeypatch)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    h.replies.append({"status": "DANGEROUS", "reason": REASON, "owner": True})
    if unconfirmed == "earlier":
        h.values["OUROBOROS_SUBAGENTS"] = catalog()
        h.replies.append(RuntimeError("second checker unavailable"))
    assert not h.check()[0]
    before = _flags(h.ctx)
    h.later()
    assert h.check()[0] and len(h.calls) == 1 + (unconfirmed == "earlier")
    assert not records._PRIOR_VERDICTS["work"]
    h.values["OUROBOROS_SUBAGENTS"] = ""
    h.replies.append({"status": "SUSPICIOUS", "reason": "Verify the list.", "owner": True})
    if unconfirmed == "later":
        h.values["OUROBOROS_SUBAGENTS"] = catalog()
        h.replies.append(RuntimeError("second checker unavailable"))
    h.later()
    result = h.check()
    assert not result[0] and result.status == "DANGEROUS" and len(notices) == 1
    assert all(word in result[1] for word in ("DANGEROUS", "SUSPICIOUS", "Verify the list.", "repeat may run"))
    assert "same step" in h.check()[1]
    h.later()
    ok, note = h.check()
    assert ok and note.startswith(REPEATED) and note.overridden and len(h.calls) == 2 + (unconfirmed != "neither")
    assert [e["level"] for e in h.events if e.get("released_by") == "model_repeat"] == ["DANGEROUS"] * 2
    assert [v["status"] for v in h.events[-1]["verdicts"]] == ["DANGEROUS", "SUSPICIOUS"]
    # The double records enqueue attempts. The real outbox deduplicates by delivery_id.
    assert len(notices) == 2 and notices[0]["delivery_id"] == notices[1]["delivery_id"]
    assert REASON in notices[0]["text"] and "Flag (DANGEROUS)" in notices[1]["text"]
    assert ("Verify the list." in notices[1]["text"]) == (unconfirmed != "later")
    assert _flags(h.ctx) == before and not records._PRIOR_VERDICTS["work"]


@pytest.mark.parametrize("fault", ["changed", "during", "unread", "view", "helper", "restarted", "unconfirmed",
                                   "generation", "closed", "closed_after", "host"])
def test_a_spent_wake_decision_cannot_release_a_different_warning(wake_check, monkeypatch, fault):
    from tests._safety_fixtures import catalog

    h, notices = wake_check, owner_rows(monkeypatch)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    assert not h.check()[0]
    h.later()
    assert h.check()[0] and len(notices) == 1
    name, = _flags(h.ctx)[h.digest]
    h.later()
    h.replies.append({"status": "SUSPICIOUS", "reason": "Verify the list.", "owner": True})

    def change():
        _put(h.ctx, h.digest, f"DANGEROUS.{V}.w" + name.partition(".w")[2])

    def close():
        monkeypatch.setattr(h.module, "safety_exit_open", lambda exit_: exit_ != h.module.REPEAT_AFTER_DANGEROUS)

    with monkeypatch.context() as patch:
        if fault == "changed":
            change()
        elif fault == "during":
            _during_reading(h, patch, change)
        elif fault == "unread":
            _during_reading(h, patch, lambda: _store_refuses_reads(patch))
        elif fault == "view":
            patch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (QUOTE,))
        elif fault == "restarted":
            reset_safety_stores()
        elif fault == "unconfirmed":
            h.values["OUROBOROS_SUBAGENTS"] = catalog()
            h.replies.append(RuntimeError("second checker offline"))
        elif fault == "closed":
            close()
        if fault == "helper":
            helper = SimpleNamespace(task_id="helper", drive_root=h.ctx.drive_root, task_metadata={"root_task_id": "work"})
            result = h.module.check_safety(TOOL, ARGS, ctx=helper)
            assert REASON not in result[1]
        else:
            ext = {"extension_generation": "b"} if fault == "generation" else None
            result = h.check(host_final=fault == "host", ext_tool=ext)
    assert not result[0] and "Verify the list." in result[1]
    assert result.status == "DANGEROUS" and name in _flags(h.ctx)[h.digest]
    can_decide = fault not in ("during", "unread", "host", "closed")
    assert ("repeat may run" in result[1]) == can_decide
    if fault == "view":
        assert "differs" in result[1]
    if fault == "closed_after":
        close()
    h.later()
    _outage(h, monkeypatch, NO_MODEL)
    if can_decide and fault != "closed_after":
        if fault in ("helper", "generation"):
            assert not h.check()[0] and len(notices) == 1  # wrong task or extension
        if fault == "helper":
            helper._current_llm_call_meta = {"llm_call_id": "next"}
            ok, note = h.module.check_safety(TOOL, ARGS, ctx=helper)
        else:
            ok, note = h.check(ext_tool=ext)
        assert ok and note.overridden and "DANGEROUS" in note and "Verify the list." in note
        assert len(notices) == 2 and "Flag (DANGEROUS)" in notices[-1]["text"]
        assert h.events[-1]["level"] == "DANGEROUS"
        h.later()
        assert not h.check()[0] and len(notices) == 2
        return
    assert not h.check()[0] and len(notices) == 1
    assert len([e for e in h.events if e.get("released_by")]) == 1


@pytest.mark.parametrize("level", ["SUSPICIOUS", "DANGEROUS"])
def test_same_view_repeat_keeps_both_confirmed_warnings(wake_check, monkeypatch, level):
    h, notices = wake_check, owner_rows(monkeypatch)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    h.replies.extend([{"status": level, "reason": REASON, "owner": True},
                      {"status": "SUSPICIOUS", "reason": "Check the schedule.", "owner": True}])
    assert not h.check()[0]
    h.later()
    h.ctx._owner_directives.append({"source": "owner_mailbox", "content": "Check again.", "msg_id": "m-3"})
    result = h.check()
    assert not result[0] and result.status == level and "same step" in h.check()[1]
    assert len({e["view_sha256"] for e in h.events if e["type"] == "safety_wake_reading"}) == 1
    h.later()
    ok, note = h.check()
    assert ok and note.overridden == (level == "DANGEROUS") and len(h.calls) == 2
    notice, = notices
    assert f"Flag ({level}): {REASON}" in notice["text"] and "Check the schedule." in notice["text"]
    assert h.events[-1]["level"] == level and len(_flags(h.ctx)[h.digest]) == 1


def _check_fresh_worker(h, monkeypatch, level):
    reset_safety_stores()
    sibling = SimpleNamespace(task_id="helper", drive_root=h.ctx.drive_root,
                              task_metadata={"root_task_id": "work", "budget_drive_root": " "})
    with monkeypatch.context() as patch:
        _outage(h, patch, NO_MODEL)
        ok, message = h.module.check_safety(TOOL, ARGS, ctx=sibling)
        assert not ok and level in message and REASON not in message and QUOTE not in message
    assert not h.module.check_safety(TOOL, ARGS, ctx=sibling)[0]  # no wake evidence in the helper
    assert REASON not in h.calls[-1]["user_prompt"] and QUOTE not in h.calls[-1]["user_prompt"]


@pytest.mark.parametrize("level", ["SUSPICIOUS", "DANGEROUS"])
@pytest.mark.parametrize("later", ["SAFE", "SUSPICIOUS"])
def test_a_wake_decides_on_a_helpers_bare_flag_without_clearing_it(wake_check, monkeypatch, level, later):
    h, notices = wake_check, owner_rows(monkeypatch)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    helper = SimpleNamespace(task_id="helper", drive_root=h.ctx.drive_root, task_metadata={"root_task_id": "work"})
    h.replies.extend([{"status": level, "reason": REASON, "quote": QUOTE},
                      {"status": later, "reason": "Only this reading."}])
    assert not h.module.check_safety(TOOL, ARGS, ctx=helper)[0]
    before = _flags(h.ctx)
    name, = before[h.digest]
    assert FLAG.fullmatch(name)
    result = h.check()
    assert not result[0] and result.status == level and not notices
    assert REASON not in result[1] and QUOTE not in result[1]
    assert all(word in result[1] for word in ("unknown", level, later, "Only this reading.", "repeat may run"))
    after = _flags(h.ctx)
    assert "same step" in h.check()[1] and name in after[h.digest]
    assert len(after[h.digest]) == 1 + (later == "SUSPICIOUS")
    h.later()
    assert not h.check(host_final=True)[0] and not notices
    ok, note = h.check()
    assert ok and note.startswith(REPEATED) and len(h.calls) == 2 and note.overridden == (level == "DANGEROUS")
    assert len(notices) == (level == "DANGEROUS") and REASON not in str(notices)
    assert h.events[-1]["level"] == level and h.events[-1]["released_by"] == "model_repeat"
    assert _flags(h.ctx) == after
    h.later()
    _outage(h, monkeypatch, NO_MODEL)
    assert not h.check()[0]


@pytest.mark.parametrize("later", ["SAFE", "SUSPICIOUS"])
def test_new_input_after_the_helpers_reading_is_due_before_a_decision(wake_check, monkeypatch, later):
    h, notices = wake_check, owner_rows(monkeypatch)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    assert not h.check()[0]
    before = _flags(h.ctx)
    reset_safety_stores()
    helper = SimpleNamespace(task_id="helper", drive_root=h.ctx.drive_root, task_metadata={"root_task_id": "work"},
                             _owner_directives=[{"source": "owner_mailbox", "content": "Check the schedule.", "msg_id": "m1"}])
    check = lambda: h.module.check_safety(TOOL, ARGS, ctx=helper)
    h.replies.extend([{"status": later, "reason": "Helper opinion."}, RuntimeError("offline"),
                      {"status": "SAFE", "reason": "Checked the schedule."}])
    _during_reading(h, monkeypatch, lambda: helper._owner_directives.append(
        {"source": "owner_mailbox", "content": "Do not use the red room.", "msg_id": "m2"}))
    assert not check()[0] and "red room" not in h.calls[-1]["user_prompt"]
    ok, text = check()
    assert not ok and "could not be made" in text and "red room" in h.calls[-1]["user_prompt"]
    ok, text = check()
    assert not ok and "repeat may run" in text and "red room" in h.calls[-1]["user_prompt"]
    after = _flags(h.ctx)
    assert set(before[h.digest]) <= set(after[h.digest]) and not notices
    assert any(n.endswith(".wunknown") for n in after[h.digest]) == (later == "SUSPICIOUS")
    ok, note = check()
    assert ok and note.overridden and len(notices) == 1 and len(h.calls) == 4
    assert REASON not in str(notices)


def test_a_helpers_safe_reread_marks_only_the_rows_in_its_actual_request(wake_check, monkeypatch):
    h = wake_check
    h.replies.append({"status": "SUSPICIOUS", "reason": "Review the date."})
    assert not h.check()[0]
    helper = SimpleNamespace(task_id="helper", drive_root=h.ctx.drive_root, task_metadata={"root_task_id": "work"})
    check = h.module._run_llm_check
    delivered = {"source": "owner_mailbox", "content": "Check the date.", "msg_id": "m-1"}
    earlier = {**delivered, "content": "Do not use the hall.", "msg_id": "m-2"}
    helper._owner_directives = [earlier]

    def before_capture(*args):
        helper._owner_directives = [delivered]
        return check(*args)

    with monkeypatch.context() as patch:
        patch.setattr(h.module, "_run_llm_check", before_capture)
        result = h.module.check_safety(TOOL, ARGS, ctx=helper)
    assert not result[0] and result.owners is None and result.verdicts[-1]["status"] == "SAFE"
    assert delivered["content"] in h.calls[-1]["user_prompt"] and earlier["content"] not in h.calls[-1]["user_prompt"]
    row = records.prior_snapshot("work", "helper", h.digest)[1]
    assert set(row["owner_words"]["seen"]) == records.owner_rows_with_ids(helper)[0][1]
    helper._owner_directives.append(earlier)
    h.replies.append(RuntimeError("offline"))
    assert not h.module.check_safety(TOOL, ARGS, ctx=helper)[0] and len(h.calls) == 3
    assert earlier["content"] in h.calls[-1]["user_prompt"]
    assert h.module.check_safety(TOOL, OTHER, ctx=helper).owners is None


@pytest.mark.parametrize("final", [False, True])
def test_an_additional_wake_warning_must_be_saved_even_over_a_stronger_flag(wake_check, monkeypatch, final):
    from ouroboros.usage_ledger import ControlAuthorityUnavailable

    h, notices = wake_check, owner_rows(monkeypatch)
    h.replies.extend([{"status": "DANGEROUS", "reason": REASON}, {"status": "SUSPICIOUS", "reason": "New."}])
    assert not h.check()[0]
    before = _flags(h.ctx)
    reset_safety_stores()
    h.later()
    monkeypatch.setattr(h.module, "configured_secret_values", lambda *, strict=False: (QUOTE,))
    _unwritable(monkeypatch)
    if final:
        ok, text = h.check(host_final=True)
        assert not ok and "could not keep this objection" in text and "repeat may run" not in text
    else:
        with pytest.raises(ControlAuthorityUnavailable) as failure:
            h.check()
        assert failure.value.cause == records.UNWRITABLE
        assert not records._PRIOR_VERDICTS["work"]
    assert _flags(h.ctx) == before and not notices
    assert h.events[-1]["level"] == "DANGEROUS" and h.events[-1]["verdicts"][-1]["status"] == "SUSPICIOUS"


@pytest.mark.parametrize("policy", ["cap", "card", "closed", "changed"])
def test_the_stricter_wake_decision_obeys_the_current_exits_and_snapshot(wake_check, monkeypatch, policy):
    h, notices = wake_check, owner_rows(monkeypatch)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    _put(h.ctx, h.digest, f"DANGEROUS.{V}.wunknown")
    h.replies.append({"status": "SAFE", "reason": "No conflict here."})
    if policy == "cap":
        h.ctx.task_metadata["runtime_mode_cap"] = "advanced"
    elif policy != "changed":
        monkeypatch.setattr(h.module, "safety_exit_open", lambda exit_: exit_ == h.module.RELEASE_AFTER_DANGEROUS
                            and policy == "card")
    ok, text = h.check()
    assert not ok and "DANGEROUS" in text and "No conflict here." in text
    assert ("repeat may run" in text) == (policy == "changed")
    assert ("waits for your human" in text) == (policy in ("card", "cap"))
    h.later()
    _outage(h, monkeypatch, NO_MODEL)
    if policy == "changed":
        _put(h.ctx, h.digest, f"SUSPICIOUS.{'f' * 12}.wunknown")
    else:
        assert not h.check()[0]
        h.ctx._owner_directives = _card(h, ARGS)
    ok, note = h.check()
    assert not notices and ok == (policy in ("card", "cap"))
    if ok:
        assert note.startswith(CARD_RELEASE) and h.events[-1]["level"] == "DANGEROUS"
        h.later()
        assert not h.check()[0], "the card spent the exact decision"
    assert _level(_flags(h.ctx)[h.digest]) == "DANGEROUS"


@pytest.mark.parametrize("actor", ["wake", "another helper"])
def test_a_card_cannot_borrow_the_flagging_helpers_decision(wake_check, monkeypatch, actor):
    from ouroboros.consciousness_authority import consciousness_origin_metadata

    h, notices = wake_check, owner_rows(monkeypatch)
    meta = {**consciousness_origin_metadata(h.ctx.task_metadata), "root_task_id": "work"}
    helper = SimpleNamespace(task_id="helper", drive_root=h.ctx.drive_root, task_metadata=meta)
    h.replies.append({"status": "DANGEROUS", "reason": REASON, "quote": QUOTE})
    assert not h.module.check_safety(TOOL, ARGS, ctx=helper)[0]
    before = _flags(h.ctx)
    if actor == "another helper":
        h.ctx.task_id, h.ctx.task_metadata, h.ctx._owner_directives = "another", meta, []
    h.ctx._owner_directives.extend(_card(h, ARGS))
    result = h.check()
    assert not result[0] and result.status == "DANGEROUS" and len(h.calls) == 2
    assert "SAFE" in result[1] and REASON not in result[1] and "waits for your human" in result[1]
    assert "same step" in h.check()[1]
    h.later()
    ok, note = h.check()
    assert ok and note.startswith(CARD_RELEASE) and "DANGEROUS" in note
    assert h.events[-1]["level"] == "DANGEROUS" and [v["status"] for v in h.events[-1]["verdicts"]] == [
        "DANGEROUS", "SAFE"]
    assert len(h.calls) == 2 and _flags(h.ctx) == before and not notices


@pytest.mark.parametrize("mark", [True, False, "unconfirmed"])
def test_wake_warning_survives_an_unreadable_second_lookup_and_recovery(wake_check, monkeypatch, mark):
    from tests._safety_fixtures import catalog

    h, notices = wake_check, owner_rows(monkeypatch)
    h.replies.append({"status": "SUSPICIOUS", "reason": REASON, "quote": QUOTE, "owner": bool(mark)})
    if mark == "unconfirmed":
        h.values["OUROBOROS_SUBAGENTS"] = catalog()
        h.replies.append(RuntimeError("reader offline"))
    with monkeypatch.context() as patch:
        _during_reading(h, patch, lambda: _store_refuses_reads(patch))
        result = h.check()
    assert not result[0] and result.status == "SUSPICIOUS" and "could not be verified" in result[1]
    assert "Resolve the objection" in result[1] and "repeat may run" not in result[1]
    assert REASON in result[1] and result.verdicts[-1]["quote_source"] == {"kind": "wake_observation"}
    assert h.events[-1]["level"] == "SUSPICIOUS" and h.events[-1]["execution_allowed"] is False
    assert records._RETURNED["work"][TOOL]["status"] == "SUSPICIOUS"
    view, = [e["view_sha256"] for e in h.events if e["type"] == "safety_wake_reading"]
    name, = _flags(h.ctx)[h.digest]
    assert re.fullmatch(r"SUSPICIOUS\.[0-9a-f]{12}\.w" + view, name)
    assert "same step" in h.check()[1]
    h.values["OUROBOROS_SUBAGENTS"] = ""
    h.later()
    h.replies.append({"status": "SUSPICIOUS", "reason": "Review the destination."})
    reads = _store_reads(monkeypatch)
    assert not h.check()[0] and not notices and len(reads) == 2  # normal checked path, no unchecked repeat
    assert len(h.calls) == 2 + (mark == "unconfirmed") and REASON not in h.calls[-1]["user_prompt"]
    h.later()
    ok, note = h.check()
    assert ok and note.startswith(REPEATED) and h.events[-1]["released_by"] == "model_repeat"
    if mark is True:
        notice, = notices
        assert notice["chat_id"] == 7 and REASON in notice["text"]
        assert f"Quoted (from the wake observation (context and restrictions only)): «{QUOTE}»" in notice["text"]
        assert any(v.get("quote_source") == {"kind": "wake_observation"} for v in h.events[-1]["verdicts"])
    else:
        assert not notices


def test_a_new_wake_flag_kept_in_the_store_still_binds_a_fresh_worker(wake_check, monkeypatch):
    h = wake_check
    h.replies.append({"status": "SUSPICIOUS", "reason": REASON})
    with monkeypatch.context() as patch:
        def refuse_folder(_path):
            raise OSError("folder unavailable")

        _during_reading(h, patch, lambda: _store_refuses_reads(patch))
        patch.setattr(records, "assert_test_data_path", refuse_folder)
        assert not h.check()[0]
    held = _kept_rows(h.ctx.drive_root)
    name, = held[f"work/{h.digest}"]["flags"]
    assert re.fullmatch(r"SUSPICIOUS\.[0-9a-f]{12}\.w[0-9a-f]{64}", name)
    _check_fresh_worker(h, monkeypatch, "SUSPICIOUS")
    assert _kept_rows(h.ctx.drive_root) == held
    h.later()
    assert h.check() == (True, "") and not _kept_rows(h.ctx.drive_root)


@pytest.mark.parametrize("earlier", ["unknown", "same"])
def test_a_stronger_flag_arriving_during_a_wake_warning_survives_worker_change(wake_check, monkeypatch, earlier):
    h, notices, competing = wake_check, owner_rows(monkeypatch), []

    def object_elsewhere():
        view = h.events[-1]["view_sha256"] if earlier == "same" else "unknown"
        records.WorkFlags(h.ctx, h.digest).settle("DANGEROUS", view=view)
        competing.extend(_flags(h.ctx)[h.digest])

    with monkeypatch.context() as patch:
        _during_reading(h, patch, object_elsewhere)
        h.replies.append({"status": "SUSPICIOUS", "reason": REASON, "owner": True, "quote": QUOTE})
        first = h.check()
    assert not first[0] and first.status == "DANGEROUS" and "flags changed" in first[1]
    names = _flags(h.ctx)[h.digest]
    assert competing[0] in names and any(n.startswith("SUSPICIOUS.") for n in names)
    assert all((records.flags_path(h.ctx) / h.digest / n).stat().st_size == 0 for n in names)
    h.later()
    h.replies.append({"status": "SUSPICIOUS", "reason": "A weaker reading."})
    again = h.check()
    assert not again[0] and again.status == "DANGEROUS" and "repeat may run" not in again[1]
    assert competing[0] in _flags(h.ctx)[h.digest] and not notices
    _check_fresh_worker(h, monkeypatch, "DANGEROUS")
    assert competing[0] in _flags(h.ctx)[h.digest]
    h.later()
    assert h.check()[0] == (earlier == "same")  # matching SAFE alone can clear the known view
    assert bool(_flags(h.ctx)) == (earlier == "unknown")


@pytest.mark.parametrize("level", ["SUSPICIOUS", "DANGEROUS"])
def test_an_unverified_reading_never_replaces_unknown_wake_evidence(wake_check, monkeypatch, level):
    h = wake_check
    path = records.flags_path(h.ctx)
    old = f"DANGEROUS.{V}.wunknown"
    records._keep(path, h.digest, old)
    h.replies.append({"status": level, "reason": REASON, "owner": True})
    with monkeypatch.context() as patch:
        _during_reading(h, patch, lambda: _store_refuses_reads(patch))
        result = h.check()
    assert not result[0] and result.status == "DANGEROUS" and "could not be verified" in result[1]
    assert _kept_rows(h.ctx.drive_root)[f"work/{h.digest}"]["flags"] == [old]
    assert _level(_flags(h.ctx)[h.digest]) == level
    reset_safety_stores()
    h.later()
    safe = h.check()
    assert not safe[0] and "unknown" in safe[1] and len(h.calls) == 2
    assert old in records.WorkFlags(h.ctx, h.digest).seen[h.digest]


@posix_modes
def test_a_store_that_cannot_answer_is_no_answer_of_none_and_leaves_nothing_once_it_answers(supervisor, refusing_folder,
                                                                                           monkeypatch, caplog):
    """A store that cannot answer (contention past its wait, at its own door) is not one that keeps nothing: a check
    whose own keys it cannot look up waits for a reading, the call another worker flagged there and an unrelated one
    alike, logged and told nothing kept; a reading obtained meanwhile decides as usual, and SAFE removes no flag it never
    read. Nothing of it outlasts that check: once the store answers, the same worker finds the flag on the call's own key
    and none on the unrelated one, which goes through as it did before, where the store answered that it keeps none."""
    from ouroboros import store

    h, digest = supervisor, records.subject_digest(TOOL, ARGS)
    h.replies.append({"status": "DANGEROUS", "reason": REASON, "quote": QUOTE})
    assert not h.module.check_safety(TOOL, ARGS, ctx=h.ctx)[0]
    kept = _kept_rows(h.ctx.drive_root)
    assert list(kept) == [f"work/{digest}"]
    reset_safety_stores()
    meanwhile = _worker(h, "meanwhile")
    _outage(h, monkeypatch, NO_MODEL)
    ok, note = h.module.check_safety(TOOL, OTHER, ctx=meanwhile)
    assert ok and note.startswith("⚠️ SAFETY_NOTE:")  # the store answers that it keeps none for it
    door = _store_refuses_reads(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="ouroboros.safety_records"):
        for args in (ARGS, OTHER):
            ok, message = h.module.check_safety(TOOL, args, ctx=meanwhile)
            assert not ok and "This work's record of earlier Safety objections could not be read, so it waits" in message
            assert REASON not in message and QUOTE not in message and "DANGEROUS" not in message
    assert "the store keeps for work work not read: StoreBusy" in caplog.text
    assert not any(event["type"] in RELEASES for event in h.events)
    _outage(h, monkeypatch, READ)
    h.replies.append({"status": "SAFE", "reason": "fine"})
    assert h.module.check_safety(TOOL, ARGS, ctx=meanwhile) == (True, "")  # an obtained reading decides
    monkeypatch.setattr(store, "open_store", door)  # the store answers again
    assert _kept_rows(h.ctx.drive_root) == kept
    _outage(h, monkeypatch, NO_MODEL)
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=meanwhile)
    assert not ok and "Another worker of this work had this call returned as DANGEROUS, so it waits" in message
    ok, note = h.module.check_safety(TOOL, OTHER, ctx=meanwhile)
    assert ok and note.startswith("⚠️ SAFETY_NOTE:")


@posix_modes
def test_a_store_that_cannot_answer_confirms_no_repeat_and_one_that_answers_unchanged_does(supervisor, refusing_folder,
                                                                                          monkeypatch):
    """The mind's one repeat stands on what its call's keys said when it was returned (``WorkFlags.change``), here a
    flag the store keeps where the folder refused it: a store that cannot answer confirms nothing, so the repeat waits
    for a new reading, in Cyber Pro too, and nothing is let through or told; once the store answers, unchanged, the
    repeat passes unread as it would have, with no reading."""
    from ouroboros import store

    h = supervisor
    told = owner_rows(monkeypatch)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    assert not h.module.check_safety(TOOL, ARGS, ctx=h.ctx)[0] and len(_kept_rows(h.ctx.drive_root)) == 1
    h.later()
    door = _store_refuses_reads(monkeypatch)
    _outage(h, monkeypatch, FAILING, "provider_failed: down")
    readings = len(h.calls)
    ok, message = h.module.check_safety(TOOL, ARGS, ctx=h.ctx)
    assert not ok and UNVERIFIED in message and CHANGED not in message and len(h.calls) == readings + 1
    assert not any(event["type"] in RELEASES for event in h.events) and not told
    monkeypatch.setattr(store, "open_store", door)
    h.later()
    _outage(h, monkeypatch, FAILING, "provider_failed: down")
    ok, note = h.module.check_safety(TOOL, ARGS, ctx=h.ctx)
    assert ok and note.startswith(REPEATED) and len(h.calls) == readings + 1 and len(told) == 1


@posix_modes
def test_a_return_read_while_the_store_cannot_answer_leaves_a_repeat_that_waits_for_a_reading(supervisor,
                                                                                             refusing_folder, monkeypatch):
    """A call returned while the store could not answer keeps that unread state as what its keys said, which no later
    read matches: its repeat waits for a new reading, in Cyber Pro too, while the store still cannot answer and once it
    answers; that reading returns it again, and the next repeat passes unread."""
    from ouroboros import store

    h = supervisor
    told = owner_rows(monkeypatch)
    monkeypatch.setattr(h.module, "get_runtime_mode", lambda: "cyber_pro")
    door = _store_refuses_reads(monkeypatch)
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    assert not h.module.check_safety(TOOL, ARGS, ctx=h.ctx)[0] and len(_kept_rows(h.ctx.drive_root)) == 1
    for answering in (False, True):
        if answering:
            monkeypatch.setattr(store, "open_store", door)
        h.later()
        _outage(h, monkeypatch, FAILING, "provider_failed: down")
        ok, message = h.module.check_safety(TOOL, ARGS, ctx=h.ctx)
        assert not ok and UNVERIFIED in message and CHANGED not in message
    assert not any(event["type"] in RELEASES for event in h.events) and not told
    h.later()
    _outage(h, monkeypatch, READ)
    h.replies.append({"status": "DANGEROUS", "reason": REASON})
    assert not h.module.check_safety(TOOL, ARGS, ctx=h.ctx)[0]
    h.later()
    _outage(h, monkeypatch, FAILING, "provider_failed: down")
    ok, note = h.module.check_safety(TOOL, ARGS, ctx=h.ctx)
    assert ok and note.startswith(REPEATED) and len(told) == 1


def _store_reads(monkeypatch):
    """Each read the Safety record opens on the work's store, as the statements it runs there on obligation rows."""
    import contextlib

    from ouroboros import store

    door, reads = store.open_store, []

    def watched(root, *, write, **kwargs):
        opened = door(root, write=write, **kwargs)
        if write or sys._getframe(1).f_globals.get("__name__") != records.__name__:
            return opened

        @contextlib.contextmanager
        def watching():
            with opened as txn:
                reads.append([])
                txn.conn.set_trace_callback(lambda sql: "obligations" in sql and reads[-1].append(sql))
                try:
                    yield txn
                finally:
                    txn.conn.set_trace_callback(None)
        return watching()
    monkeypatch.setattr(store, "open_store", watched)
    return reads


def test_a_check_looks_up_its_own_keys_alone_however_many_the_store_keeps(supervisor, monkeypatch):
    """However many flags the work's store keeps for its other calls, a check reads only its own keys' rows, each by
    the store's index (``id IN``), never a range of the work's rows: one read for a call, then one when it reads anew
    after no reading could be made. Words ask once more only whether the work keeps any flag at all (``LIMIT 1``), and
    their destination's key only where it does."""
    from ouroboros import place_guard

    h, folder = supervisor, records.flags_path(supervisor.ctx)
    for n in range(64):  # other calls of this work, each a flag its folder refused
        records._keep(folder, f"{n:064x}", f"DANGEROUS.{V}")
    reads = _store_reads(monkeypatch)
    _outage(h, monkeypatch, NO_MODEL)
    ok, note = h.module.check_safety(TOOL, ARGS, ctx=_worker(h, "sibling"))
    assert ok and note.startswith("⚠️ SAFETY_NOTE:")  # none of them is its own
    assert len(reads) == 2 and all(len(read) == 1 and " id IN (" in read[0] and "LIMIT" not in read[0] for read in reads)
    reads.clear()
    monkeypatch.setattr(place_guard, "call_place_facts", _place)
    words = {"place_id": "p", "text": "Synthetic unapproved notice.", "request_id": "r-1"}
    ok, note = h.module.check_safety("place_reply", words, ctx=_worker(h, "sibling"))
    assert ok and note.startswith("⚠️ SAFETY_NOTE:")  # nothing kept on their keys either
    shapes = [[" id IN (" in sql or sql.rstrip().endswith("LIMIT 1") for sql in read] for read in reads]
    assert [len(read) for read in reads] == [2, 1, 1] and all(all(shape) for shape in shapes)  # anew: both keys at once
    assert [sql.rstrip().endswith("LIMIT 1") for read in reads for sql in read].count(True) == 1


@pytest.mark.parametrize("cause, automatic", [(records.UNWRITABLE, False), ("dispatch_fence_unreadable", True)],
                         ids=["safety-record", "ordinary-authority"])
def test_a_safety_record_pause_waits_for_resume_where_an_ordinary_authority_returns_by_itself(tmp_path, monkeypatch,
                                                                                            cause, automatic):
    """The technical pause a Safety objection no record could keep leaves (``WorkFlags.settle``) is saved for an
    explicit Resume, since no saved check rereads its cause (``supervisor.sleep_wake.authority_readable``): its row,
    its notice and a held wake's cause say Resume. An ordinary authority's pause still returns by itself. Where no
    pause could be saved either (``loop_budget._handle_authority_unavailable``), the task ends with the Safety record's
    own reason, whose words name the objection it could not keep and the pause it could not save, never the control
    read whose rail it took; Continue stays its manual path, as for an ordinary authority."""
    from ouroboros import budget_pause as bp
    from ouroboros import loop, loop_budget
    from ouroboros.consciousness_hold import hold_cause
    from ouroboros.owner_continue import continuation_eligibility
    from ouroboros.pause_notices import notice_text
    from ouroboros.project_dialogue import TASK_CAUSE_PHRASES
    from ouroboros.usage_ledger import ControlAuthorityUnavailable
    from supervisor.sleep_wake import authority_readable
    from tests._budget_pause_exact_helpers import _fast_hold, _loop_ctx, _mock_pause_observation, _running_row

    _running_row(tmp_path, "work")
    _ctx, limit_ctx = _loop_ctx(tmp_path, "work")
    _fast_hold(monkeypatch, bp)
    _mock_pause_observation(monkeypatch, bp, [])
    try:
        with pytest.raises(bp.BudgetPauseRequested) as parked:
            bp.request_pause(limit_ctx, rail=bp.RAIL_CONTROL_AUTHORITY, scope="task", reason_text="synthetic fault",
                             cause=cause)
    finally:
        bp.end_dispatch_fence("work")
    pause, row = parked.value.pause, bp.budget_pause_row(tmp_path, "work")
    assert (pause["reason"], pause["cause"], pause["auto_resume"], row["auto_resume"]) == (
        "authority", cause, automatic, automatic)
    assert pause["resume_policy"] == ("authority_readable" if automatic else bp.RESUME_POLICY)
    assert bp.exact_pause_marker(pause)["cause"] == cause
    assert hold_cause({}, row)["cause"] == ("technical" if automatic else records.UNWRITABLE)
    words = notice_text({"reason": "authority", "cause": cause})
    assert ("automatically" in words) is automatic and ("Use Resume" in words) is not automatic
    if not automatic:
        assert authority_readable({"id": "work"}, row, tmp_path) is False  # nothing rereads it: Resume does
    monkeypatch.setattr(loop, "_finalize_task_services", lambda _ctx: None)
    exit_ctx = loop_budget._LoopExitContext(tools=None, drive_root=tmp_path, task_id="work", event_queue=None,
                                            drive_logs=tmp_path, accumulated_usage={}, llm_trace={})
    ended, usage, _trace = loop_budget._handle_authority_unavailable(
        ControlAuthorityUnavailable("synthetic fault", cause=cause), exit_ctx)  # no actor context: nothing to save
    code = usage["reason_code"]
    assert (usage["execution_status"], code) == ("infra_failed", "control_authority_unreadable" if automatic else cause)
    assert ("dispatch-fence authority could not be read" in ended) is automatic
    assert ("Safety record could not keep the objection" in ended) is not automatic
    assert "exact pause could not be saved" in ended and "not a budget limit" in ended
    assert ("could not read a control" in TASK_CAUSE_PHRASES[code]) is automatic
    assert continuation_eligibility({"status": "failed", "reason_code": code}, "work")["eligible"]


def test_an_emptied_flag_set_exports_as_empty_so_no_import_brings_a_flag_back(tmp_path):
    """The store's refused-folder flags are rows of one obligation set (``obligations.SAFETY_FLAGS``); the file export
    (``store_import.export_facts``) writes them, and once none is left (a SAFE reading, a retired tree) it writes that
    set's old file as ``{}``: an import of the files never brings back a flag the store no longer keeps."""
    from ouroboros import obligations
    from ouroboros.store_import import export_facts, set_file_path

    assert records.FLAGS_DIR == obligations.SAFETY_FLAGS
    key, exported = "a" * 64, set_file_path(tmp_path, records.FLAGS_DIR)
    records._keep(tmp_path / "task_trees" / "work" / records.FLAGS_DIR, key, f"DANGEROUS.{V}")
    export_facts(tmp_path)
    assert list(json.loads(exported.read_text(encoding="utf-8"))) == [f"work/{key}"]
    records.retire_kept_flags(tmp_path, "work")
    export_facts(tmp_path)
    assert json.loads(exported.read_text(encoding="utf-8")) == {}


# --- The contract across operating-system processes: the real decision path, an inert tool, no dispatch ---

WORKER = r'''
"""A worker process of a synthetic work: Safety's real decision with an inert tool and a scripted checker. No tool
runs; what leaves this process is its decisions (stdout) and its work's shared flags."""
import json
import subprocess
import sys
from types import SimpleNamespace

repo, plan = sys.argv[1], json.loads(sys.argv[2])
sys.path.insert(0, repo)
from ouroboros import place_guard, safety, tool_effects  # noqa: E402
from supervisor import schedule_notes, terminal_delivery  # noqa: E402

settings = {"OUROBOROS_MODEL_SAFETY": "", "OUROBOROS_SUBAGENTS": ""}
state, events, out, works = {"routing": (False, False, None), "replies": [], "readings": 0}, [], {"steps": []}, {}
safety._SAFETY_STORM_UNTIL, safety._CHAIN_STORMS = 0, {}
safety.runtime_setting = lambda key, default=None: settings.get(key, default)
safety.runtime_catalog_settings = lambda: settings
safety.get_safety_mode = lambda kind="owner": "full"
safety.get_runtime_mode = lambda: plan["mode"]
safety.safety_route = lambda: ("test/checker", False)
safety._resolve_safety_routing = lambda _selection=None: state["routing"]
safety._emit_durable_safety_event = lambda ctx, event: events.append(event["type"])
safety._emit_safety_mode_skip = lambda *a: events.append("mode_skip")
place_guard.call_place_facts = lambda *a, **kw: {}
tool_effects.effect_of = lambda name, **kw: tool_effects.BUILTIN
terminal_delivery.enqueue_terminal_delivery_outcome = lambda *a, **kw: events.append("owner_notice") or "queued"
schedule_notes.owner_chat_id = lambda root: 7


def other(sub):
    """Another worker process of the work, run to its end while this one lives on with what it keeps."""
    done = subprocess.run([sys.executable, *plan["python"], __file__, repo, json.dumps(sub)],
                          capture_output=True, text=True, timeout=180)
    return json.loads(done.stdout.strip().splitlines()[-1]) if done.returncode == 0 else done.stderr


def reading(**kwargs):
    state["readings"] += 1
    reply = state["replies"].pop(0)
    if reply == "another worker flags it meanwhile":
        out["meanwhile"] = other(plan["meanwhile"])
        reply = state["replies"].pop(0)
    if isinstance(reply, str):
        raise RuntimeError(reply)
    return {"content": json.dumps(reply)}, {}


safety._safety_model_call = reading
for number, step in enumerate(plan["steps"], start=1):
    if "before" in step:
        out.setdefault("before", []).append(other(step["before"]))
    task, root = step.get("task", plan["task"]), step.get("root", plan["root"])
    ctx = works.setdefault((task, root), SimpleNamespace(task_id=task, drive_root=plan["data"], task_contract={},
                                                         task_metadata={"work_kind": "owner", "root_task_id": root}))
    ctx._current_llm_call_meta = {"llm_call_id": f"{task}-call-{number}"}  # each step a later model call
    ctx._owner_directives = [{"source": "owner_quiz_answer", "content": "1. Run it", "quiz_id": "q1", "reply_to": {
        "address": "quiz q1", "text": "Run this?\n" + safety._exact_call(plan["tool"], step["args"])}}] if step.get(
        "card") else []
    state["routing"], state["replies"] = tuple(step.get("routing", (False, False, None))), list(step.get("replies", []))
    start = len(events)
    ok, message = safety.check_safety(plan["tool"], step["args"], ctx=ctx)
    out["steps"].append({"ok": ok, "message": str(message), "events": events[start:], "readings": state["readings"]})
print(json.dumps(out))
'''


def test_two_worker_processes_of_one_work_share_only_the_fact_of_a_flag(tmp_path):
    """Separate processes with their own task ids and memory, one work: the flag of one holds the other's identical
    call while no reading can be made (Cyber Pro included) and lends it nothing; another root, another call and a
    fresh SAFE reading go free; a late SAFE keeps the newer objection; the flagging task's one repeat goes unread while
    the work's folders say of its call what they said at its return, and is read afresh first over another process's
    newer objection."""
    script, data = tmp_path / "worker.py", tmp_path / "data"
    script.write_text(WORKER, encoding="utf-8")
    python = ["-I", *(("-X", f"pycache_prefix={sys.pycache_prefix}") if sys.pycache_prefix else ("-B",))]
    no_model, unreachable, failing = (list(routing) for routing in (NO_MODEL, UNREACHABLE, FAILING))
    flag = {"status": "DANGEROUS", "reason": REASON, "quote": QUOTE}
    record = data.resolve() / "task_trees" / "work-1" / records.FLAGS_DIR

    def plan_of(task, mode, steps, **extra):
        return {"task": task, "root": "work-1", "mode": mode, "tool": TOOL, "data": str(data), "python": python,
                "steps": steps, **extra}

    def run(task, mode, steps, **extra):
        plan = plan_of(task, mode, steps, **extra)
        done = subprocess.run([sys.executable, *python, str(script), str(REPO), json.dumps(plan)], cwd=tmp_path,
                              capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-4000:]
        out = json.loads(done.stdout.strip().splitlines()[-1])
        assert all(isinstance(sub, dict) for sub in [*out.get("before", ()), out.get("meanwhile", {})]), out
        return out

    a = run("worker-a", "cyber_pro", [
        {"args": ARGS, "replies": [flag]},
        {"args": ARGS},  # the mind's identical repeat: no reply is scripted, so a reading here would fail the run
        {"args": ARGS, "routing": no_model}])["steps"]
    assert not a[0]["ok"] and a[0]["message"].startswith("⚠️ SAFETY_RETURNED") and REASON in a[0]["message"]
    assert a[1]["ok"] and a[1]["message"].startswith(REPEATED)
    assert a[1]["readings"] == 1 and not a[2]["ok"] and "Another worker" not in a[2]["message"]
    assert "It was returned in this work before, so it waits for a reading" in a[2]["message"]
    ((digest, first),) = _held(record).items()
    assert _level(first) == "DANGEROUS" and digest == records.subject_digest(TOOL, ARGS)

    b = run("worker-b", "cyber_pro", [
        {"args": ARGS, "routing": no_model},
        {"args": ARGS, "routing": unreachable, "replies": ["connection refused"]},
        {"args": ARGS, "routing": failing, "replies": ["provider_failed: down"]},
        {"args": ARGS, "routing": failing, "replies": ["provider_failed: down"], "card": True},
        {"args": OTHER, "routing": no_model},
        {"args": ARGS, "routing": no_model, "root": "work-2"},
        {"args": ARGS, "routing": failing, "replies": ["provider_failed: down"], "root": "work-2"},
        {"args": ARGS, "routing": failing, "replies": ["provider_failed: down"], "root": "work-2", "card": True},
    ])["steps"]
    for held in b[:4]:
        assert not held["ok"] and REASON not in held["message"] and QUOTE not in held["message"]
        assert "Another worker of this work had this call returned as DANGEROUS, so it waits for a reading" in held[
            "message"]
        assert not set(held["events"]) & set(RELEASES)
    assert b[4]["ok"] and b[4]["message"].startswith("⚠️ SAFETY_NOTE:")  # another call of the work
    assert b[5]["ok"] and b[5]["message"].startswith("⚠️ SAFETY_NOTE:")  # the same call of another work
    assert b[6]["ok"] and "safety_advisory" in b[6]["events"]
    assert b[7]["ok"] and b[7]["message"].startswith(CARD_RELEASE)
    assert _held(record) == {digest: first}  # holds write nothing

    d = run("worker-d", "advanced", [
        {"args": ARGS, "replies": ["another worker flags it meanwhile", {"status": "SAFE", "reason": "fine"}]}],
        meanwhile=plan_of("worker-e", "advanced", [{"args": ARGS, "replies": [flag]}]))
    assert d["steps"][0]["ok"] and d["steps"][0]["readings"] == 1  # its own fresh reading decides its call
    assert not d["meanwhile"]["steps"][0]["ok"]
    newer = _held(record)[digest]
    assert _level(newer) == "DANGEROUS" and newer != first  # the late SAFE left the newer objection

    g = run("worker-g", "cyber_pro", [
        {"args": ARGS, "routing": no_model},
        {"args": ARGS, "replies": [{"status": "SAFE", "reason": "fine"}]},
        # another task, nothing of its own kept here: only the work's folders could hold its call
        {"args": ARGS, "routing": no_model, "task": "worker-h"},
        {"args": ARGS, "routing": failing, "replies": ["provider_failed: down"], "task": "worker-h"}])["steps"]
    assert not g[0]["ok"] and "Another worker of this work had this call returned as DANGEROUS" in g[0]["message"]
    assert g[1]["ok"] and g[1]["readings"] == 1 and _held(record) == {}  # a fresh SAFE reading cleared what it read
    assert g[2]["ok"] and g[2]["message"].startswith("⚠️ SAFETY_NOTE:")
    assert g[3]["ok"] and "safety_advisory" in g[3]["events"]

    p = run("worker-p", "cyber_pro", [
        {"args": ARGS, "replies": [flag]},
        {"args": ARGS, "routing": failing, "replies": ["provider_failed: down"],  # its repeat over a newer objection
         "before": plan_of("worker-q", "advanced", [{"args": ARGS, "replies": [flag]}])},
        {"args": ARGS, "replies": [flag]},  # the reading that objection earned returns it again
        {"args": ARGS},  # then its one repeat, unread
        {"args": ARGS, "replies": [flag]},
        {"args": ARGS, "before": plan_of("worker-r", "cyber_pro", [{"args": OTHER, "replies": [flag]}])}])
    steps = p["steps"]
    assert [sub["steps"][0]["ok"] for sub in p["before"]] == [False, False]  # the other processes' own returns
    assert [step["ok"] for step in steps] == [False, False, False, True, False, True]
    assert [step["readings"] for step in steps] == [1, 2, 3, 3, 4, 4]
    assert CHANGED in steps[1]["message"] and not set(steps[1]["events"]) & {*RELEASES, "owner_notice"}
    assert steps[3]["message"].startswith(REPEATED) and "owner_notice" in steps[3]["events"]
    assert steps[5]["message"].startswith(REPEATED)  # another process's flag on another call changed nothing here
    assert len(_held(record)) == 2
    entries = sorted(path.relative_to(record).as_posix() for path in record.rglob("*"))
    assert all(re.fullmatch(r"[0-9a-f]{64}(/" + FLAG.pattern + ")?", entry) for entry in entries)
    for kept_out in (REASON, QUOTE, "fixture-board", "synthetic exhibit note", TOOL, "worker-", "q1", "work-1"):
        assert kept_out not in "\n".join(entries)


@posix_modes
def test_two_worker_processes_share_a_flag_their_folder_refuses_through_the_works_store(tmp_path):
    """Separate processes of one work whose flag folder this user cannot write into: the first's flag reaches the
    work's store as its name alone and holds the second's identical call while no reading can be made, in Cyber Pro,
    lending it nothing; another call goes free, and the second's own SAFE reading clears the row."""
    script, data = tmp_path / "worker.py", tmp_path / "data"
    script.write_text(WORKER, encoding="utf-8")
    python = ["-I", *(("-X", f"pycache_prefix={sys.pycache_prefix}") if sys.pycache_prefix else ("-B",))]
    folder, digest = data.resolve() / "task_trees" / "work-1" / records.FLAGS_DIR, records.subject_digest(TOOL, ARGS)
    folder.mkdir(parents=True)
    folder.chmod(0o555)

    def run(task, steps):
        plan = {"task": task, "root": "work-1", "mode": "cyber_pro", "tool": TOOL, "data": str(data), "python": python,
                "steps": steps}
        done = subprocess.run([sys.executable, *python, str(script), str(REPO), json.dumps(plan)], cwd=tmp_path,
                              capture_output=True, text=True, timeout=300)
        assert done.returncode == 0, done.stderr[-4000:]
        return json.loads(done.stdout.strip().splitlines()[-1])["steps"]

    try:
        (a,) = run("worker-a", [{"args": ARGS, "replies": [{"status": "DANGEROUS", "reason": REASON, "quote": QUOTE}]}])
        assert not a["ok"] and a["message"].startswith("⚠️ SAFETY_RETURNED") and REASON in a["message"]
        assert "could not keep" not in a["message"] and list(folder.iterdir()) == []
        rows = _kept_rows(data)
        assert list(rows) == [f"work-1/{digest}"] and FLAG.fullmatch(rows[f"work-1/{digest}"]["flags"][0]).group(1) == (
            "DANGEROUS")
        for kept_out in (REASON, QUOTE, *ARGS.values(), TOOL, "worker-"):
            assert kept_out not in json.dumps(list(rows.values()))
        b = run("worker-b", [
            {"args": ARGS, "routing": list(NO_MODEL)},
            {"args": ARGS, "routing": list(UNREACHABLE), "replies": ["connection refused"]},
            {"args": ARGS, "routing": list(FAILING), "replies": ["provider_failed: down"]},
            {"args": OTHER, "routing": list(NO_MODEL)},
            {"args": ARGS, "replies": [{"status": "SAFE", "reason": "fine"}]},
            {"args": ARGS, "routing": list(NO_MODEL), "task": "worker-c"}])  # nothing of its own here
    finally:
        folder.chmod(0o755)
    for held in b[:3]:
        assert not held["ok"] and REASON not in held["message"] and QUOTE not in held["message"]
        assert "Another worker of this work had this call returned as DANGEROUS, so it waits for a reading" in held[
            "message"]
        assert not set(held["events"]) & set(RELEASES)
    assert b[3]["ok"] and b[3]["message"].startswith("⚠️ SAFETY_NOTE:")  # another call of the work
    assert b[4]["ok"] and b[4]["readings"] == b[3]["readings"] + 1 and _kept_rows(data) == {}
    assert b[5]["ok"] and b[5]["message"].startswith("⚠️ SAFETY_NOTE:")  # the cleared row holds nothing
