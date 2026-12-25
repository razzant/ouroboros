"""Regression tests for PR-A: event/state robustness + temp cleanup.

  * #10/#13 — supervisor.state.update_state exists (toggle-consciousness import no
    longer crashes) and is an ATOMIC read-modify-write under a single lock.
  * #12     — dispatch_event surfaces handler exceptions / unknown events at
    WARNING (with traceback) instead of silently burying them.
  * #32     — sweep_stale_temp_files reaps orphaned atomic-write temp files.
"""

from __future__ import annotations

import logging
import os
import pathlib
import time
from types import SimpleNamespace


# ───────────────────────── #10 / #13: atomic update_state ────────────────────

def test_update_state_is_exported_and_atomic(tmp_path):
    # The exact import that crashed toggling background consciousness (#10).
    from supervisor.state import update_state  # noqa: F401
    from supervisor import state

    state.init(tmp_path)
    state.save_state({})  # an initialized install: only explicit init creates state (#1307)
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "locks").mkdir(parents=True, exist_ok=True)

    out = state.update_state(lambda st: st.__setitem__("bg_consciousness_enabled", True))
    assert out.get("bg_consciousness_enabled") is True
    assert state.load_state().get("bg_consciousness_enabled") is True

    # A second RMW preserves the first write (load+mutate+save is one critical
    # section, so updates can't clobber each other).
    state.update_state(lambda st: st.__setitem__("marker", 42))
    reloaded = state.load_state()
    assert reloaded.get("bg_consciousness_enabled") is True
    assert reloaded.get("marker") == 42


# ───────────────────────── #12: handler-failure visibility ───────────────────

def test_dispatch_event_logs_handler_exception(tmp_path, caplog):
    from supervisor import events

    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)

    def _boom(evt, ctx):
        raise RuntimeError("kaboom")

    events.EVENT_HANDLERS["__test_boom__"] = _boom
    try:
        ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, append_jsonl=lambda p, o: None)
        with caplog.at_level(logging.WARNING, logger="supervisor.events"):
            events.dispatch_event({"type": "__test_boom__"}, ctx)
        msgs = " ".join(r.getMessage() for r in caplog.records)
        assert "__test_boom__" in msgs and "kaboom" in msgs
    finally:
        events.EVENT_HANDLERS.pop("__test_boom__", None)


def test_dispatch_event_logs_unknown_event(tmp_path, caplog):
    from supervisor import events

    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, append_jsonl=lambda p, o: None)
    with caplog.at_level(logging.WARNING, logger="supervisor.events"):
        events.dispatch_event({"type": "__never_registered_handler__"}, ctx)
    assert any("__never_registered_handler__" in r.getMessage() for r in caplog.records)


# ───────────────────────── #32: stale temp sweep ─────────────────────────────

def test_sweep_stale_temp_files(tmp_path):
    from ouroboros.temp_sweep import sweep_stale_temp_files

    sub = tmp_path / "state"
    sub.mkdir()
    old = sub / ".state.json.tmp.123.456.abcd1234"
    old.write_text("x", encoding="utf-8")
    fresh = sub / ".other.json.tmp.999.111.deadbeef"
    fresh.write_text("y", encoding="utf-8")
    real = sub / "state.json"
    real.write_text("real", encoding="utf-8")
    # A legitimate user dotfile that merely contains ".tmp." — must NOT be deleted
    # even when old (its suffix "backup" is not the atomic hex/dot signature).
    userfile = sub / ".config.tmp.backup"
    userfile.write_text("keep me", encoding="utf-8")
    # Nor one whose suffix is all digits, such as a result saved as ``.report.tmp.2026``: no writer's form.
    dated = tmp_path / "task_results" / "artifacts" / "t1" / ".report.tmp.2026"
    dated.parent.mkdir(parents=True)
    dated.write_text("a published result", encoding="utf-8")

    aged = time.time() - 7200
    os.utime(old, (aged, aged))
    os.utime(userfile, (aged, aged))
    os.utime(dated, (aged, aged))

    # Project shelves an owner Reset set aside are the owner's record: nothing in them is swept,
    # while the same leftover beside a live shelf still is. The custody trash is being deleted whole: never walked.
    kept = tmp_path / "projects/.before-reset-20260101-0123abcd/room/.workpad.md.tmp.123.456.abcd1234"
    live = tmp_path / "projects/room/.workpad.md.tmp.123.456.abcd1234"
    trashed = tmp_path / "state/custody_trash/skill-copy-1/.state.json.tmp.123.456.abcd1234"
    # Beside the documents opened from chat it is a copy cut short; inside a document's own folder all is the person's.
    cut, theirs = tmp_path / "opened_files/.a.docx.tmp.123.456.abcd1234", tmp_path / "opened_files/a.docx-0123456789ab/.a.docx.tmp.123.456.abcd1234"
    for leftover in (kept, live, trashed, theirs, cut):
        leftover.parent.mkdir(parents=True, exist_ok=True)
        leftover.write_text("an invented leftover", encoding="utf-8")
        os.utime(leftover, (aged, aged))

    removed = sweep_stale_temp_files(tmp_path, min_age_sec=3600)
    assert removed == 3
    assert kept.exists() and trashed.exists() and theirs.exists() and not live.exists() and not cut.exists()
    assert not old.exists()      # stale atomic temp reaped
    assert fresh.exists()        # too young — kept (may be an in-flight write)
    assert real.exists()         # not a temp file — untouched
    assert userfile.exists()     # non-atomic-signature dotfile — never deleted
    assert dated.exists()        # nor a published file merely named like one

    # missing dir is a no-op, never raises
    assert sweep_stale_temp_files(tmp_path / "does-not-exist") == 0


def test_the_atomic_signature_is_each_writer_s_form_and_no_other_name():
    """``is_atomic_temp`` names what the writers make (``.{name}.tmp.`` and pid, tid and an 8-hex uuid, pid and an
    8-hex uuid, pid and a 32-hex uuid, or a 32-hex uuid alone; a hex uuid may be all digits), so the sweep reaps each
    one's orphan and an artifact listing hides each one's write in flight; a name any writer could not have made,
    such as a result saved as ``.report.tmp.2026``, is a file like any other."""
    import threading
    import uuid

    from ouroboros.artifact_storage import compression_sibling
    from ouroboros.temp_sweep import atomic_temp_path, is_atomic_temp

    pid, tid, made = os.getpid(), threading.get_ident(), uuid.uuid4().hex
    writers = [atomic_temp_path(pathlib.Path("state.json")).name, compression_sibling(pathlib.Path("out.log")).name,
               f".usage.jsonl.tmp.{pid}.{tid}.{made[:8]}",  # utils, usage_journal, evidence_packs
               f".events.jsonl.tmp.{pid}.{made[:8]}",  # observability
               f".betterleaks.tmp.{pid}.{made}",  # betterleaks_runtime, verified_download
               f".chat.jsonl.tmp.{made}",  # chat_annotations, source_retention
               f".token.json.tmp.{made}",  # peer_link_store
               ".state.json.tmp.1.2.12345678"]  # a uuid of digits alone
    others = [".report.tmp.2026", ".report.tmp.20261205", ".report.tmp.2026.12.05", ".config.tmp.backup",
              ".state.json.tmp.", ".state.json.tmp.1.2.abcdef123", ".state.json.tmp.1.2.ABCDEF12",
              "state.json.tmp.1.2.abcdef12", ".state.json.tmp.1.2.abc"]
    assert [name for name in writers if not is_atomic_temp(name)] == []
    assert [name for name in others if is_atomic_temp(name)] == []


def test_sweep_covers_the_tmp_scripts_fallback(tmp_path):
    """CPL4-C20: hard-kill orphans in the data-root tmp_scripts fallback are
    swept; young scripts, foreign names, and task-drive copies (owned by the
    drive prune) are not."""
    from ouroboros.temp_sweep import sweep_stale_temp_files

    fallback = tmp_path / "tmp_scripts"
    fallback.mkdir()
    aged = time.time() - 7200
    orphan = fallback / f"script_{'5' * 32}.py"
    orphan.write_text("echo orphan", encoding="utf-8")
    os.utime(orphan, (aged, aged))
    young = fallback / f"script_{'b' * 32}.sh"
    young.write_text("echo young", encoding="utf-8")
    foreign = fallback / "script_notes.txt"
    foreign.write_text("keep", encoding="utf-8")
    os.utime(foreign, (aged, aged))
    drive_copy = tmp_path / "task_drives" / "t1" / "tmp_scripts" / orphan.name
    drive_copy.parent.mkdir(parents=True)
    drive_copy.write_text("echo drive", encoding="utf-8")
    os.utime(drive_copy, (aged, aged))

    removed = sweep_stale_temp_files(tmp_path, min_age_sec=3600)

    assert removed == 1
    assert not orphan.exists()
    assert young.exists() and foreign.exists()
    assert drive_copy.exists()  # transitively owned by the task-drive GC prune


def test_linked_script_fallback_is_not_swept(tmp_path):
    import pytest

    from ouroboros.temp_sweep import sweep_stale_temp_files

    owner, other = tmp_path / "owner", tmp_path / "other"
    owner.mkdir()
    other.mkdir()
    retained = other / f"script_{'5' * 32}.py"
    retained.write_text("a different directory's data", encoding="utf-8")
    os.utime(retained, (1, 1))
    try:
        (owner / "tmp_scripts").symlink_to(other, target_is_directory=True)
    except (NotImplementedError, OSError):
        pytest.skip("creating a directory link is not allowed here")
    assert sweep_stale_temp_files(owner, atomic_temps=False) == 0
    assert retained.read_text(encoding="utf-8") == "a different directory's data"
