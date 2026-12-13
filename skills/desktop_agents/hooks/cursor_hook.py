#!/usr/bin/env python3
"""Cursor global hook for Ouroboros next-turn delivery (installed by desktop_agent_connect or at first need).

Cursor runs it only for ``stop``, with the event as JSON on stdin; argv[1] is the skill's state
directory. It never posts anywhere: it hands a waiting letter to the chat and records what the chat did, and the
skill's watcher decides whether that is the letter's answer.

* ``stop`` of a completed turn (below Cursor's follow-up limit) asks the running Ouroboros watcher to grant the chat's
  waiting letter (its ``corr_id`` and authority epoch, ``fence.granted``); only then it claims the letter by an atomic
  rename and returns it as ``followup_message``; the claim records the generation and ``loop_count`` it came from.
  No live grant (Ouroboros stopped, Panic, the skill off, the work that wrote it stopped or paused, a letter from
  before a restart) leaves the chat alone. Cursor runs the follow-up as a new generation whose own ``stop`` carries
  ``loop_count`` one higher.
* After a claim only the first later generation's ``stop`` is kept, once, in ``<chat>.obs.json`` (``generation``,
  ``loop``, ``status``). No words of any turn are kept: the watcher reads the answer from the chat's own store, as the
  turn whose input is exactly the letter.

A ``conversation_id`` that is not exactly a safe file name is no chat of ours (never normalised into another's).
The event is read as UTF-8 bytes, with or without the BOM a Windows PowerShell pipe adds. Stdlib only; any failure
prints ``{}``, so Cursor's own turn is never blocked by Ouroboros.
"""
import json
import os
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fence import granted  # noqa: E402

MAX_LOOPS = 3


def _safe(value):
    return "".join(ch for ch in str(value) if ch.isalnum() or ch in "-_")[:128] or "unknown"


def _write(path, data):
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{time.time_ns()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(data, ensure_ascii=False))
    os.replace(tmp, path)


def _waiting(inbox, conv):
    try:
        record = json.loads((inbox / f"{conv}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) and record.get("corr_id") and record.get("epoch") else None


def _claim(inbox, conv, generation, loop, corr_id):
    source, taken = inbox / f"{conv}.json", inbox / f"{conv}.taken.json"
    try:
        os.replace(source, taken)
        record = json.loads(taken.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if record.get("corr_id") != corr_id:  # replaced since the grant: put it back untouched
        try:
            os.replace(taken, source)
        except OSError:
            pass
        return None
    if float(record.get("expires_at") or 0) < time.time() or not record.get("text"):
        taken.unlink(missing_ok=True)  # past the promised window: never started late
        return None
    record.update(claim_generation=generation, claim_loop=loop, claimed_at=time.time())
    _write(taken, {k: v for k, v in record.items() if k != "text"})
    try:
        (inbox / f"{conv}.obs.json").unlink()  # an earlier letter's stop never stands for this one
    except OSError:
        pass
    return record


def _read(path):
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _observe(inbox, conv, generation, event):
    """The first stop after the claim, kept once: whether that generation was our follow-up and how it ended."""
    path = inbox / f"{conv}.obs.json"
    if _read(path) is None:
        _write(path, {"generation": generation, "loop": int(event.get("loop_count") or 0),
                      "status": str(event.get("status"))})


def main():
    try:
        event = json.loads(sys.stdin.buffer.read().decode("utf-8-sig") or "{}")
        state_dir = pathlib.Path(sys.argv[1])
        inbox = state_dir / "cursor_inbox"
        conv = str(event.get("conversation_id") or "")
        if not conv or _safe(conv) != conv:
            raise ValueError("not a chat id this skill writes")
        generation = str(event.get("generation_id") or "")
        if (event.get("hook_event_name") or "") != "stop" or not generation:
            raise ValueError("only a generation's stop is handled")
        claim = _read(inbox / f"{conv}.taken.json")
        if claim is not None:
            if generation != claim.get("claim_generation"):
                _observe(inbox, conv, generation, event)
        elif event.get("status") == "completed" \
                and int(event.get("loop_count") or 0) < MAX_LOOPS:
            waiting = _waiting(inbox, conv)
            record = waiting and granted(state_dir, {"kind": "cursor", "session_id": conv,
                                                     "corr_id": waiting["corr_id"], "epoch": waiting["epoch"]}) \
                and _claim(inbox, conv, generation, int(event.get("loop_count") or 0), waiting["corr_id"])
            if record:
                print(json.dumps({"followup_message": record["text"]}))
                return
    except Exception:
        pass
    print("{}")


if __name__ == "__main__":
    main()
