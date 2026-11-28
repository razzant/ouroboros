"""The way home of a remote session's host copy beyond its patch (``ouroboros.remote_returns``), against an in-memory
host: the transport seam ``remote_returns.host_step`` answers each step from a small model of the host copy, so no
SSH, shell, Git or other process runs, and every file here is ordinary data. The host's words are checked, never
taken: what comes back is a regular file of the listed size under a name that was asked for, names are the copy's Git
root's and plain on this computer, every listed name not brought back is a named debt whichever step stopped, a
folder walked whole and a file returned verified are different proofs, and one budget counts what stayed."""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import pathlib
import stat
import tarfile
from types import SimpleNamespace

import pytest

from ouroboros import remote_collector as collector
from ouroboros import remote_returns as returns
from ouroboros.gateways.claudexor import ClaudexorUnavailable

BASELINE, IDENTITY = "a" * 40, "b" * 64
WAY = ("/srv/runs", ["inst", "inv", "work"])
SHORT_DISK = ("no_room_here", "mac_free_space_floor", "no room on this computer")


class Room:
    """A budget with a fixed room instead of this Mac's disk."""

    def __init__(self, room: int) -> None:
        self.left, self.spent = room, 0

    def room(self) -> int:
        return self.left - self.spent

    def fits(self, size: int, *, where=None) -> bool:
        return self.spent + size <= self.left

    def short(self, *, size=None):
        return SHORT_DISK

    def spend(self, size: int) -> None:
        self.spent += size


class Host:
    """An in-memory host copy, by Git-root names: what its collector lists, its regular files, and what each step was
    asked. ``gone`` files leave between the walk and the read, ``changed`` ones are read with other bytes, ``extra``
    ones ride in the stream unasked, ``skip`` entries get no walk at all, a step in ``fail`` does not answer, and one
    in ``lost`` stops answering right after the record naming its name (the next record arrives cut short)."""

    def __init__(self, entries, files, patch=b"", *, postimage_bytes=0):
        self.entries, self.files, self.patch = list(entries), dict(files), patch
        self.postimage_bytes = postimage_bytes
        self.gone, self.changed, self.extra, self.skip, self.fail, self.lost = set(), {}, {}, set(), set(), {}
        self.steps, self.asked = [], {}

    def step(self, host, script, sink, what, feed=None):
        self.steps.append((what, script))
        names = []
        if feed is not None:
            stdin = io.BytesIO()
            feed(stdin)
            names = [raw.decode("utf-8") for raw in stdin.getvalue().split(b"\0") if raw]
        self.asked[what] = names
        if what in self.fail:
            raise ClaudexorUnavailable("remote_ssh_failed", f"{what}: ssh failed")
        data = b""
        if what == "Listing the run's outputs":
            data = b"".join(entry.encode() + b"\0" for entry in self.entries)
        elif what == "Sizing the run's ignored outputs":
            for entry in names:
                if entry in self.skip:
                    continue
                data += b"E\t0\t" + entry.encode() + b"\0"
                for path, content in sorted(self.files.items()):
                    if path == entry or path.startswith(entry + "/"):
                        data += b"f\t%d\t%s\0" % (len(content), path.encode())
            data += b"Z\t0\t\0"
        elif what == "Reading the run's ignored outputs":
            stream = io.BytesIO()
            with tarfile.open(fileobj=stream, mode="w") as bundle:
                for name, content in [*((n, self.changed.get(n, self.files[n])) for n in names if n not in self.gone),
                                      *self.extra.items()]:
                    info = tarfile.TarInfo("./" + name)
                    info.size, info.mode = len(content), 0o644
                    bundle.addfile(info, io.BytesIO(content))
            data = stream.getvalue()
        elif what == "Reading the run's result":
            data = f'{self.postimage_bytes:016d}\n'.encode() + self.patch
        if what in self.lost:
            end = data.index(self.lost[what].encode() + b"\0") + len(self.lost[what]) + 1
            sink.write(data[:end + 4])
            raise ClaudexorUnavailable("remote_ssh_failed", f"{what}: the connection was lost")
        sink.write(data)
        return SimpleNamespace(code=0, stdout=b"", stderr=b"")


@pytest.fixture
def holds(tmp_path, monkeypatch):
    """Each test keeps its own debt records."""
    folder = tmp_path / "holds"
    monkeypatch.setattr(returns, "_hold_path", lambda invocation, root=None: folder / f"{invocation}.json")
    return folder


def _bring(host, top, tmp_path, monkeypatch, room=1 << 20, held=()):
    monkeypatch.setattr(returns, "host_step", host.step)
    return returns.return_ignored({"ssh_host": "u@h", "connection": "vps"}, WAY, top, tmp_path / "capture",
                                  host.entries, Room(room), held)


def _tar(path, members):
    """An ordinary tar file of ``(name, kind, data_or_link)`` members."""
    with tarfile.open(path, mode="w") as bundle:
        for name, kind, value in members:
            info = tarfile.TarInfo(name)
            if kind == "f":
                info.size, info.mode = len(value), 0o644
                bundle.addfile(info, io.BytesIO(value))
            else:
                info.type = {"d": tarfile.DIRTYPE, "l": tarfile.SYMTYPE, "h": tarfile.LNKTYPE}[kind]
                info.linkname = value
                bundle.addfile(info)
    return path


def test_an_ordinary_file_comes_back_verified_and_a_missing_one_is_a_named_debt(tmp_path, monkeypatch, holds):
    top = tmp_path / "copy"
    top.mkdir()
    host = Host(["build/", "node_modules/"], {"build/report.html": b"<p>the result</p>", "build/gone.txt": b"later",
                                              "node_modules/pkg/index.js": b"cache"})
    host.gone.add("build/gone.txt")  # listed by the walk, absent from the stream
    back = _bring(host, top, tmp_path, monkeypatch)
    assert back["state"] == "returned" and back["returned"] == ["build/report.html"], back
    assert (top / "build" / "report.html").read_bytes() == b"<p>the result</p>"
    assert back["unreturned"] == [returns.owed("build/gone.txt", 5, "not read from the host: it changed, became "
                                               "unreadable or a link came on its way")]
    assert back["kept_by_rule"][0]["path"] == "node_modules/" and not (top / "node_modules").exists()
    assert host.asked["Sizing the run's ignored outputs"] == ["build"]  # a folder the rules keep is never asked for
    assert host.asked["Reading the run's ignored outputs"] == ["build/gone.txt", "build/report.html"]
    assert set(back["settled"]) == {"build/", "build/report.html"}  # the folder walked whole, the file returned
    assert not [path for path in top.rglob("*") if path.name.endswith(".tmp")]  # nothing half-written stays
    assert not list((tmp_path / "capture").iterdir())  # the stream's archive is gone


def test_a_debt_ends_only_by_that_files_verified_return_or_the_owners_release(tmp_path, monkeypatch, holds):
    """A later return whose listing no longer names a waiting file proves nothing about it."""
    top = tmp_path / "copy"
    top.mkdir()
    monkeypatch.setattr(returns, "IGNORED_FILE_MAX", 8)
    big = Host(["build/"], {"build/big.bin": b"123456789"})
    first = _bring(big, top, tmp_path, monkeypatch)
    assert first["unreturned"] == [returns.owed("build/big.bin", 9, "larger than 5 MiB")]
    assert "Reading the run's ignored outputs" not in big.asked  # nothing to read: nothing is asked for
    returns.record_unreturned("inv", first["unreturned"], settled=first["settled"])
    assert returns.hold("inv") == "files_not_returned"
    quiet = _bring(Host([], {}), top, tmp_path, monkeypatch)  # the file is no longer listed at all
    returns.record_unreturned("inv", quiet["unreturned"], settled=quiet["settled"])
    assert [item["path"] for item in returns.unreturned("inv")] == ["build/big.bin"]  # still owed
    monkeypatch.setattr(returns, "IGNORED_FILE_MAX", 64)
    again = _bring(Host(["build/"], {"build/big.bin": b"123456789"}), top, tmp_path, monkeypatch)
    assert again["returned"] == ["build/big.bin"]
    returns.record_unreturned("inv", again["unreturned"], settled=again["settled"])
    assert returns.hold("inv") == "" and returns.unreturned("inv") == []
    returns.record_unreturned("inv", [returns.owed("a", 1, "no room on this computer")])
    returns.record_unreturned("inv", [returns.owed("b", None, "a link: none is made here")])
    assert [(item["path"], item["bytes"]) for item in returns.unreturned("inv")] == [("a", 1), ("b", None)]
    assert returns.release("inv") == 2 and returns.hold("inv") == ""


def test_an_unreadable_debt_record_is_never_rewritten_and_stops_a_return_with_names_to_keep(
        tmp_path, monkeypatch, holds):
    """A record that cannot be read keeps holding and is never rewritten. A return with a name to record or settle
    cannot keep it there, so it raises as an unwritable record does; at the end of a return that is
    ``holds_unrecorded`` with every name it knows, the patch neither read nor applied."""
    holds.mkdir()
    (holds / "inv.json").write_text("not json")
    with pytest.raises(returns.UnreadableHold):
        returns.record_unreturned("inv", [returns.owed("x", 1, "no room on this computer")], settled=["x"])
    returns.record_unreturned("inv", [])  # nothing to record or settle: nothing is done
    assert (holds / "inv.json").read_text() == "not json"
    assert returns.hold("inv") == "files_not_returned"
    assert returns.unreturned("inv") == [returns.owed("", None, "the record of the files still there could not be read")]
    with pytest.raises(returns.UnreadableHold):  # earlier decisions may be in it: the press lets nothing go
        returns.release("inv")
    assert (holds / "inv.json").read_text() == "not json"
    malformed = json.dumps({"files": [returns.owed("a", 1, "no room on this computer"), 7]})
    (holds / "inv.json").write_text(malformed)  # a list holding what is not a file record: never read as fewer debts
    with pytest.raises(returns.UnreadableHold):
        returns.record_unreturned("inv", [], settled=["a"])
    assert (holds / "inv.json").read_text() == malformed and returns.hold("inv") == "files_not_returned"
    host = Host(["build/"], {"build/a.txt": b"aa", "build/big.bin": b"bbb"}, patch=b"diff --git a/x b/x\n")
    _top, _local, noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    (holds / "inv-nested.json").write_text(malformed)
    monkeypatch.setattr(returns, "IGNORED_FILE_MAX", 2)  # build/a.txt comes back, build/big.bin waits
    stopped = mirror()
    assert stopped["state"] == "holds_unrecorded" and stopped["code"] == "UnreadableHold"
    assert stopped["retry"] == "transient" and stopped["patch_state"] == "not_applied" and stopped["returned_here"] == 1
    assert stopped["unreturned"] == returns.unreturned("inv-nested") == [
        returns.owed("", None, "the record of the files still there could not be read")]
    assert stopped["unrecorded"] == [returns.owed("build/big.bin", 3, "larger than 5 MiB")]
    assert returns.hold("inv-nested") == "files_not_returned"
    assert "Reading the run's result" not in host.asked and not noted
    assert (holds / "inv-nested.json").read_text() == malformed


def test_a_size_changed_since_the_listing_and_a_short_budget_are_named(tmp_path, monkeypatch, holds):
    top = tmp_path / "copy"
    top.mkdir()
    host = Host(["out/"], {"out/a.txt": b"aaaa", "out/b.txt": b"bbbb"})
    host.changed["out/a.txt"] = b"aaaaaa"  # read with other bytes than the walk listed
    back = _bring(host, top, tmp_path, monkeypatch)
    assert back["returned"] == ["out/b.txt"] and not (top / "out" / "a.txt").exists()
    assert back["unreturned"] == [returns.owed("out/a.txt", 4, "changed on the host while it was read")]
    short = Host(["out/"], {"out/a.txt": b"aaaa"})
    starved = _bring(short, tmp_path / "other", tmp_path, monkeypatch, room=100)
    assert starved["unreturned"] == [returns.owed("out/a.txt", 4, "no room on this computer")]
    assert "Reading the run's ignored outputs" not in short.asked and starved["state"] == "returned"


def test_a_stream_holding_a_name_not_asked_for_is_refused_and_every_asked_name_stays_owed(tmp_path, monkeypatch, holds):
    top = tmp_path / "copy"
    top.mkdir()
    host = Host(["out/"], {"out/a.txt": b"aaaa"})
    host.extra["out/unasked.txt"] = b"extra"
    back = _bring(host, top, tmp_path, monkeypatch)
    assert back["state"] == "refused" and back["code"] == "ignored_member_unexpected"
    assert back["returned"] == [] and not (top / "out").exists()
    assert back["unreturned"] == [returns.owed("out/a.txt", 4, "the host's stream held what was not asked for")]


def test_a_local_failure_midway_keeps_what_came_back_and_owes_the_rest(tmp_path, monkeypatch, holds):
    """Partial effects are never reported as none: the first file is here, the second and every later one wait."""
    top = tmp_path / "copy"
    top.mkdir()
    real, calls = returns._place, []

    def place(*args):
        calls.append(args[1])
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        return real(*args)

    monkeypatch.setattr(returns, "_place", place)
    host = Host(["out/"], {"out/a.txt": b"aaaa", "out/b.txt": b"bbbb", "out/c.txt": b"cc"})
    back = _bring(host, top, tmp_path, monkeypatch)
    assert back["state"] == "local_write_failed" and back["code"] == "ENOSPC"
    assert returns.retry_for(back["state"], back["code"]) == "transient"
    assert back["returned"] == ["out/a.txt"] and (top / "out" / "a.txt").read_bytes() == b"aaaa"
    assert back["unreturned"] == [returns.owed("out/b.txt", 4, "not written here (ENOSPC)"),
                                  returns.owed("out/c.txt", 2, "not written here (ENOSPC)")]


def test_a_walk_cut_short_names_each_folder_it_did_not_finish(tmp_path, monkeypatch, holds):
    """The walk's names stop at 40 bytes, before its end marker: each file named whole still comes back, and the
    folder whose walk was cut stays a debt until a later walk lists it whole."""
    top = tmp_path / "copy"
    top.mkdir()
    monkeypatch.setattr(returns, "LISTING_MAX", 40)
    back = _bring(Host(["a/", "b/"], {"a/one.txt": b"1", "b/two.txt": b"2"}), top, tmp_path, monkeypatch)
    waiting = {item["path"]: item for item in back["unreturned"]}
    assert list(waiting) == ["b/"] and waiting["b/"]["reason"].startswith("too many files to list")
    assert waiting["b/"]["bytes"] is None and "b/" not in back["settled"] and "a/" in back["settled"]
    assert back["returned"] == ["a/one.txt", "b/two.txt"] and (top / "b" / "two.txt").read_bytes() == b"2"


def test_an_end_marker_never_closes_a_listed_entry_the_walk_skipped(tmp_path, monkeypatch, holds):
    top = tmp_path / "copy"
    top.mkdir()
    host = Host(["a/", "b/", "c.log"], {"a/one.txt": b"1", "b/two.txt": b"2", "c.log": b"log"})
    host.skip.update({"b", "c.log"})  # the walk ends with its marker, but never named these
    back = _bring(host, top, tmp_path, monkeypatch)
    waiting = {item["path"]: item for item in back["unreturned"]}
    assert waiting == {"b/": returns.owed("b/", None, "not walked by the host"),
                       "c.log": returns.owed("c.log", None, "not walked by the host")}
    assert back["settled"] == ["a/", "a/one.txt"] and back["returned"] == ["a/one.txt"]


def test_a_failure_at_the_walk_or_the_read_keeps_every_listed_name_owed(tmp_path, monkeypatch, holds):
    """A folder walked whole and a file returned verified are different proofs: when the read fails after a whole
    walk, the folder's own debt ends but each of its files, and a listed file, stays owed with its size."""
    top = tmp_path / "copy"
    top.mkdir()
    unwalked = Host(["build/", "out.log"], {"build/a.txt": b"aa", "out.log": b"log"})
    unwalked.fail.add("Sizing the run's ignored outputs")
    walk = _bring(unwalked, top, tmp_path, monkeypatch)
    assert walk["state"] == "unreachable" and walk["settled"] == [] and walk["returned"] == []
    assert walk["unreturned"] == [returns.owed("build/", None, "not listed on the host (remote_ssh_failed)"),
                                  returns.owed("out.log", None, "not listed on the host (remote_ssh_failed)")]
    returns.record_unreturned("inv", [returns.owed("out.log", 3, "larger than 5 MiB")])  # an earlier debt
    unread = Host(["build/", "out.log"], {"build/a.txt": b"aa", "out.log": b"log"})
    unread.fail.add("Reading the run's ignored outputs")
    read = _bring(unread, top, tmp_path, monkeypatch)
    assert read["state"] == "unreachable" and read["returned"] == [] and read["settled"] == ["build/"]
    assert read["unreturned"] == [returns.owed("build/a.txt", 2, "not read from the host (remote_ssh_failed)"),
                                  returns.owed("out.log", 3, "not read from the host (remote_ssh_failed)")]
    returns.record_unreturned("inv", read["unreturned"], settled=read["settled"])
    assert {item["path"] for item in returns.unreturned("inv")} == {"build/a.txt", "out.log"}


def test_a_name_that_is_not_plain_here_is_never_sent_to_the_host(tmp_path, monkeypatch, holds):
    from ouroboros import confined_files

    top = tmp_path / "copy"
    top.mkdir()
    host = Host(["ok/", "../up/"], {"ok/a.txt": b"a"})
    back = _bring(host, top, tmp_path, monkeypatch)
    assert host.asked["Sizing the run's ignored outputs"] == ["ok"] and back["returned"] == ["ok/a.txt"]
    assert back["unreturned"] == [returns.owed("../up/", None, "its name is not a plain path here")]
    monkeypatch.setattr(confined_files, "IS_WINDOWS", True)  # the rules of a Windows computer, by name only
    windows = Host(["con.txt", "a:b/", "ok/"], {"ok/aux.txt": b"x", "ok/fine.txt": b"y"})
    seen = _bring(windows, tmp_path / "win", tmp_path, monkeypatch)
    assert windows.asked["Sizing the run's ignored outputs"] == ["ok"]
    assert windows.asked["Reading the run's ignored outputs"] == ["ok/fine.txt"]
    assert {item["path"] for item in seen["unreturned"]} == {"con.txt", "a:b/", "ok/aux.txt"}


@pytest.mark.parametrize("name", ["../x", "/x", "a//b", "./a", ".git/config", "a/.GIT/x", "GIT~1/x", "a\\b", ""])
def test_a_host_name_outside_a_plain_path_of_the_copy_is_never_written(tmp_path, name):
    assert returns.local_path_problem(tmp_path, name) == "its name is not a plain path here"


def test_a_local_file_on_a_folders_way_or_a_folder_in_a_files_place_is_named(tmp_path):
    (tmp_path / "build").write_text("a file where a folder would be")
    (tmp_path / "out" / "x").mkdir(parents=True)
    assert returns.local_path_problem(tmp_path, "build/x") == "the local copy has a link or a file on its way"
    assert returns.local_path_problem(tmp_path, "out/x") == "the local copy has a link, folder or other entry in its place"
    assert returns.local_path_problem(tmp_path, "out/y") == "" and returns.local_path_problem(tmp_path, "new/z") == ""


def test_a_redirecting_entry_is_refused_whatever_folder_or_file_its_mode_says(tmp_path, monkeypatch):
    """A Windows junction or other reparse point has a folder's (or a file's) mode, so its attribute refuses it. Plain
    data only: an ordinary folder's and file's facts are given that attribute; no link or junction is made."""
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / "f.txt").write_text("ordinary")
    real, redirected = os.lstat, set()

    def lstat(path, *args, **kwargs):
        info = real(path, *args, **kwargs)
        if pathlib.Path(path).name not in redirected:
            return info
        return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)

    monkeypatch.setattr(returns.os, "lstat", lstat)
    assert returns.local_path_problem(tmp_path, "out/x") == returns.local_path_problem(tmp_path, "out/f.txt") == ""
    redirected.add("out")  # a folder on the way
    assert returns.local_path_problem(tmp_path, "out/x") == "the local copy has a link or a file on its way"
    redirected.symmetric_difference_update({"out", "f.txt"})  # the file's own place
    in_place = "the local copy has a link, folder or other entry in its place"
    assert returns.local_path_problem(tmp_path, "out/f.txt") == in_place


def test_a_sink_keeps_its_limit_and_its_own_write_failure_and_never_raises():
    kept = returns.CappedSink(io.BytesIO(), 4)
    assert kept.write(b"abcdef") == 6 and kept.write(b"gh") == 2
    assert kept.sink.getvalue() == b"abcd" and kept.over and kept.written == 8 and not kept.error

    class Full:
        def write(self, chunk):
            raise OSError(28, "No space left on device")

    failing = returns.CappedSink(Full(), 10)
    assert failing.write(b"abc") == 3 and failing.error == "ENOSPC" and not failing.over


def test_the_collector_and_the_staging_run_git_with_nothing_of_the_host_or_the_session():
    """Script text only: nothing here runs it."""
    from ouroboros import remote_workspace

    script = collector.host_way(*WAY) + collector.collector_git(BASELINE, ("-c", "core.autocrlf=false"))
    for setting in ("env -i PATH=\"$PATH\" HOME=\"$H\" XDG_CONFIG_HOME=\"$H\"", "GIT_CONFIG_NOSYSTEM=1",
                    "GIT_CONFIG_SYSTEM=/dev/null", "GIT_CONFIG_GLOBAL=/dev/null", "core.hooksPath=/dev/null",
                    "core.fsmonitor=false", "-c core.autocrlf=false", "--template="):
        assert setting in script, setting
    assert "printf '%s\\n' ../../base.git/objects > \"$g/objects/info/alternates\"" in script
    assert "[ -d ../base.git ] && [ ! -L ../base.git ]" in script and f"read-tree {BASELINE}" in script
    assert "g=$(mktemp -d ../.collect.XXXXXX)" in script and script.count("rm -rf") == 1  # only the step's own folder
    assert "[ -d \"$c\" ] && [ ! -L \"$c\" ] && cd -- \"$c\"" in script and "'inst' 'inv' 'work'" not in script
    assert "for c in inst inv work;" in script and "pwd -P" not in script
    assert ".git/objects\"" not in script.replace("../base.git/objects", "") and ".git/config" not in script
    with pytest.raises(ValueError):
        collector.collector_git("HEAD; true")
    staged = remote_workspace._stage_script("/srv/runs/inst/inv", [])
    for step in ("ng -c init.defaultObjectFormat=sha1 init -q", "ng --literal-pathspecs add -f", "ng ls-files -s -z",
                 "ng -c user.name=Ouroboros", "GIT_CONFIG_NOSYSTEM=1", "mv \"$tmp/base.git\" /srv/runs/inst/inv/base.git",
                 "ng clone -q --bare --local --no-hardlinks --template="):  # base.git's objects its own, never links
        assert step in staged, step


def test_one_budget_counts_what_stayed_and_names_which_limit_is_short(tmp_path, monkeypatch):
    budget = returns.ReturnBudget(tmp_path)
    gib = 1024 * 1024 * 1024
    monkeypatch.setattr(returns.shutil, "disk_usage", lambda _where: SimpleNamespace(free=returns.MAC_FREE_FLOOR + 6 * gib))
    assert budget.room() == returns.TOTAL_MAX and budget.short()[0] == "over_budget"
    budget.spend(returns.TOTAL_MAX - 10)
    assert budget.room() == 10 and budget.fits(10) and not budget.fits(11)
    monkeypatch.setattr(returns.shutil, "disk_usage", lambda _where: SimpleNamespace(free=returns.MAC_FREE_FLOOR + 6))
    assert budget.room() == 3 and returns.ReturnBudget(tmp_path).room() == 3
    assert returns.ReturnBudget(tmp_path).short() == SHORT_DISK and not returns.ReturnBudget(tmp_path).fits(7)


def test_result_header_is_not_kept_with_the_patch():
    out = io.BytesIO()
    sink = returns.PatchSink(out, 4)
    header = b'0000000000000012\n'
    sink.write(header[:3])
    assert sink.postimage_bytes is None and not out.getvalue()
    sink.write(header[3:] + b'note')
    assert sink.postimage_bytes == 12 and out.getvalue() == b'note' and not sink.over


def test_retry_classes_separate_a_short_disk_or_failed_write_from_changed_input():
    transient = [("unreachable", ""), ("no_room_here", "mac_free_space_floor"), ("local_write_failed", "ENOSPC"),
                 ("local_write_failed", "EIO"), ("holds_unrecorded", "ENOSPC")]
    changed = [("over_budget", "remote_result_over_budget"), ("local_write_failed", "EACCES"), ("refused", ""),
               ("holds_unrecorded", "EROFS"), ("conflict", ""), ("unlisted", ""), ("staged_copy_unproven", "")]
    assert {returns.retry_for(*case) for case in transient} == {"transient"}
    assert {returns.retry_for(*case) for case in changed} == {"changed_input"}


def test_scan_reads_members_one_at_a_time_and_types_each(tmp_path, monkeypatch):
    archive = _tar(tmp_path / "s.tar", [("d", "d", ""), ("d/a", "f", b"aaa"), ("d/l", "l", "a"), ("d/h", "h", "d/a")])
    records, cut = returns.scan_tar(archive)
    assert not cut and [(name, kind, size) for name, kind, size, *_ in records] == [
        ("d", "d", 0), ("d/a", "f", 3), ("d/l", "l", 0), ("d/h", "h", 0)]
    with open(archive, "rb") as data:
        name, _kind, size, _mode, offset, _link = records[1]
        data.seek(offset)
        assert data.read(size) == b"aaa"
    cut_short = tmp_path / "cut.tar"  # the stream stops inside d/a's bytes: its header was whole, nothing after it
    cut_short.write_bytes(archive.read_bytes()[:records[1][4] + 1])
    assert returns.scan_tar(cut_short) == (records[:2], "ReadError")
    monkeypatch.setattr(returns, "LISTING_MAX", 4)
    assert returns.scan_tar(archive) == (records[:2], "names")


def test_evidence_is_placed_file_by_file_and_every_gap_and_the_rest_stay_owed(tmp_path, monkeypatch):
    archive = _tar(tmp_path / "e.tar", [(".review-evidence", "d", ""), (".review-evidence/a.md", "f", b"first"),
                                         (".review-evidence/b.md", "f", b"second"), (".review-evidence/latest", "l", "a.md")])
    local = tmp_path / "copy"
    local.mkdir()
    budget = Room(5)
    placed = returns.place_evidence(archive, local, ".review-evidence", budget)
    assert placed["state"] == "returned" and placed["returned"] == [".review-evidence/a.md"] and placed["files"] == 1
    assert (local / ".review-evidence" / "a.md").read_bytes() == b"first" and budget.spent == 5 and placed["whole"]
    assert placed["gaps"] == [returns.owed(".review-evidence/latest", None, "evidence_symlink")]
    assert placed["unreturned"] == [returns.owed(".review-evidence/latest", None, "evidence_symlink"),
                                    returns.owed(".review-evidence/b.md", 6, "no room on this computer")]
    real = returns._place
    monkeypatch.setattr(returns, "_place", lambda top, rel, *rest: real(top, rel, *rest) if rel.endswith("a.md")
                        else (_ for _ in ()).throw(OSError(28, "No space left on device")))
    failed = returns.place_evidence(archive, tmp_path / "other", ".review-evidence", Room(1 << 20))
    assert failed["state"] == "local_write_failed" and failed["code"] == "ENOSPC"
    assert failed["returned"] == [".review-evidence/a.md"]
    assert returns.owed(".review-evidence/b.md", 6, "not written here (ENOSPC)") in failed["unreturned"]


def test_patch_facts_count_files_across_read_pieces(tmp_path):
    first = b"diff --git a/x b/x\n"
    body = first + b"y" * (1024 * 1024 - 3 - len(first)) + b"\ndiff --git a/z b/z\n" + b"tail\n"
    patch = tmp_path / "result.patch"
    patch.write_bytes(body)
    assert returns.patch_facts(patch) == (hashlib.sha256(body).hexdigest(), len(body), 2)
    assert returns.file_digest(patch) == hashlib.sha256(body).hexdigest()


def test_a_listing_cut_short_or_missing_a_folder_is_unknown_never_none(monkeypatch):
    host = {"ssh_host": "u@h", "connection": "vps"}
    many = Host([f"out-{index}/" for index in range(20)], {})
    monkeypatch.setattr(returns, "host_step", many.step)
    monkeypatch.setattr(returns, "LISTING_MAX", 50)
    cut = returns.list_ignored(host, WAY, BASELINE)
    assert cut["state"] == "unlisted" and cut["code"] == "remote_listing_too_long" and cut["entries"][0] == "out-0/"
    monkeypatch.setattr(returns, "host_step", lambda *_a, **_k: SimpleNamespace(
        code=0, stdout=b"", stderr=b"warning: could not open directory 'locked/': Permission denied\n"))
    assert returns.list_ignored(host, WAY, BASELINE)["state"] == "unlisted"
    moved = returns.host_failure(SimpleNamespace(code=collector.COPY_MOVED_EXIT, stderr=b""), "Listing")
    gone = returns.host_failure(SimpleNamespace(code=collector.BASELINE_GONE_EXIT, stderr=b""), "Listing")
    failed = returns.host_failure(SimpleNamespace(code=collector.COLLECTOR_FAILED_EXIT, stderr=b""), "Listing")
    assert (failed["state"], failed["code"]) == ("refused", "remote_collector_failed")
    assert returns.retry_for(failed["state"], failed["code"]) == "changed_input"
    other = returns.host_failure(SimpleNamespace(code=2, stderr=b"fatal: something"), "Listing")
    assert (moved["state"], moved["code"]) == ("refused", "remote_copy_moved")
    assert (gone["state"], gone["code"]) == ("staged_copy_unproven", "remote_baseline_missing")
    assert (other["state"], other["code"]) == ("unreachable", "remote_command_failed")


def test_evidence_beyond_the_sessions_room_is_its_own_fact_never_an_unreachable_host(tmp_path, monkeypatch):
    from ouroboros import remote_engines, remote_workspace

    if not hasattr(tarfile, "data_filter"):
        pytest.skip("this interpreter has no safe tar filter, so no evidence is unpacked at all (``unsupported``)")
    local, capture = tmp_path / "copy", tmp_path / "capture"
    local.mkdir()
    capture.mkdir()
    monkeypatch.setattr(remote_engines, "run_ssh", lambda *_a, sink=None, **_k: sink.write(b"\0" * 1024))
    result = remote_workspace._return_evidence({"ssh_host": "u@h", "connection": "vps"}, "/remote", local, capture,
                                               Room(16))
    assert result == {"state": "no_room_here", "code": "mac_free_space_floor", "room": 16, "returned": [],
                      "unreturned": [returns.owed(".review-evidence/", None, "not read from the host "
                                                  "(mac_free_space_floor)")]}  # not inventoried: the folder waits
    assert not list(capture.iterdir()) and not (local / ".review-evidence").exists()


def test_a_collection_works_only_as_the_engines_own_user_in_the_root_its_binding_recorded(monkeypatch):
    from ouroboros import remote_engines, remote_workspace

    tunnel = {"connection": "vps", "ssh_host": "u@h", "remote_root": "/chosen/since", "transport_uid": 1000,
              "engine_owner_uid": 1001}
    monkeypatch.setattr(remote_engines, "bound_gateway",
                        lambda ref: SimpleNamespace(tunnel=dict(tunnel), close=lambda: None))
    ref = {"connection": "vps", "remote_root": "/srv/runs"}
    with pytest.raises(ClaudexorUnavailable) as refused:
        remote_workspace._bound_host(ref)
    assert refused.value.code == "remote_user_mismatch"
    assert remote_workspace._bound_host(ref, engine_user=False)["remote_root"] == "/srv/runs"
    tunnel["engine_owner_uid"] = 1000
    assert remote_workspace._bound_host(ref) == {"connection": "vps", "ssh_host": "u@h", "control_path": "",
                                                 "remote_root": "/srv/runs"}


def test_a_filter_configured_here_refuses_staging_before_anything_is_sent(tmp_path, monkeypatch):
    from ouroboros import remote_workspace

    for name in ("a.psd", "b.txt"):
        (tmp_path / name).write_text("ordinary")
    configured = {"filter.lfs.clean": b"git-lfs clean -- %f\n"}

    def git(argv, **_kwargs):
        if "check-attr" in argv:
            return SimpleNamespace(returncode=0, stdout=b"a.psd\0filter\0lfs\0b.txt\0filter\0unspecified\0")
        value = configured.get(argv[-1], b"")
        return SimpleNamespace(returncode=0 if value else 1, stdout=value)

    monkeypatch.setattr(remote_workspace.subprocess, "run", git)
    refusal = remote_workspace._filter_refusal(tmp_path, ["a.psd", "b.txt"])
    assert refusal is not None and refusal.code == "remote_git_filter_unsupported" and "a.psd" in str(refusal)
    configured.clear()  # the attribute names a filter this computer does not run: the bytes are the file's own
    assert remote_workspace._filter_refusal(tmp_path, ["a.psd", "b.txt"]) is None
    # Git could not read its configuration (exit 3): the driver's setting is unread, never "no filter"
    monkeypatch.setattr(remote_workspace.subprocess, "run", lambda argv, **_k: git(argv) if "check-attr" in argv else
                        SimpleNamespace(returncode=3, stdout=b""))
    assert remote_workspace._filter_refusal(tmp_path, ["a.psd", "b.txt"]).code == "remote_stage_unhashed"
    monkeypatch.setattr(remote_workspace.subprocess, "run", lambda *_a, **_k: SimpleNamespace(returncode=128, stdout=b""))
    assert remote_workspace._filter_refusal(tmp_path, ["a.psd"]).code == "remote_stage_unhashed"


def _mirror_stage(tmp_path, monkeypatch, host, *, nested=True, bound=True):
    """``mirror_result`` against the in-memory host: the local copy is ordinary folders, the binding and the marker
    are given, and no evidence is on the host unless ``evidence`` answers otherwise."""
    from ouroboros import remote_deadline, remote_engines, remote_identity, remote_workspace

    top = tmp_path / "copy"
    local = top / "pkg" / "app" if nested else top
    local.mkdir(parents=True)
    noted = []
    monkeypatch.setattr(returns, "host_step", host.step)
    monkeypatch.setattr(returns.ReturnBudget, '_free', lambda self, where=None: 2 << 20)
    monkeypatch.setattr(remote_workspace, "_toplevel", lambda _path: top)
    monkeypatch.setattr(remote_workspace, "_bound_host",
                        lambda _ref, **_k: {"connection": "vps", "ssh_host": "u@h", "remote_root": "/srv/runs"})
    monkeypatch.setattr(remote_identity, "installation_id", lambda: "inst")
    monkeypatch.setattr(remote_workspace, "_read_marker", lambda *_a: f"{BASELINE}\n{IDENTITY}\n".encode())
    monkeypatch.setattr(remote_engines, "run_ssh", lambda *_a, sink=None, **_k: sink.write(b""))  # no evidence
    record = returns.record_full_return

    def note(cap, folder, invocation, facts):
        record(cap, folder, invocation, facts)
        noted.append(returns.card_return_receipt(cap))

    monkeypatch.setattr(returns, "record_full_return", note)
    monkeypatch.setattr(remote_deadline, "note_returned", lambda invocation, facts, **_k: noted.append(facts))
    entry = SimpleNamespace(execution_root=str(local), invocation_id="inv-nested", snapshot_id='snap' if nested else '',
                            request_event={'request_shape': {'prepared_copy': {
                                'copy_root': str(top), 'folder': ['pkg', 'app'], 'snapshot_id': 'snap',
                                'provenance': 'copy'}}}
                            if nested and bound else {})
    return top, local, noted, lambda: remote_workspace.mirror_result(entry, {"kind": "remote", "connection": "vps"},
                                                                       tmp_path / "capture")


def test_a_nested_runs_outputs_come_home_by_the_git_roots_names_and_its_evidence_stays_out(
        tmp_path, monkeypatch, holds):
    """A run in ``pkg/app`` of its copy: the copy's ignored outputs, inside the run's folder and beside it, come home
    by the copy's Git-root names into the run's capture with their manifest, never into the Git copy a capture
    releases; the run's evidence and reviewer views are never asked for as outputs, and the patch holds the run's
    evidence folder out by its full name."""
    host = Host(["build/", "pkg/app/.review-evidence/", "pkg/app/.review-drive/", "pkg/app/dist/", "node_modules/"],
                {"build/notes.txt": b"made beside the run's folder\n", "pkg/app/dist/app.js": b"console.log(1)\n",
                 "pkg/app/.review-evidence/r.md": b"evidence", "node_modules/pkg/index.js": b"cache"})
    top, local, noted, mirror = _mirror_stage(tmp_path, monkeypatch, host)
    result = mirror()
    assert result["state"] == "no_changes" and result["patch_state"] == "empty" and "retry" not in result, result
    assert result["ignored_returned"] == ["build/notes.txt", "pkg/app/dist/app.js"] and result["returned_here"] == 2
    kept = tmp_path / "capture" / returns.RETURNED_DIRNAME  # where the run's readers find them, never the Git copy
    assert (kept / "build" / "notes.txt").read_bytes() == b"made beside the run's folder\n"
    assert (kept / "pkg" / "app" / "dist" / "app.js").read_bytes() == b"console.log(1)\n"
    manifest = json.loads((tmp_path / "capture" / returns.RETURNED_MANIFEST).read_text())
    assert manifest["folder"] == "" and [(row["path"], row["bytes"], row["sha256"]) for row in manifest["files"]] == [
        ("build/notes.txt", 29, hashlib.sha256(b"made beside the run's folder\n").hexdigest()),
        ("pkg/app/dist/app.js", 15, hashlib.sha256(b"console.log(1)\n").hexdigest())]
    assert not (top / "build").exists() and not (top / "pkg" / "app" / "dist").exists()
    assert not (local / "build").exists() and not (top / "node_modules").exists()
    assert host.asked["Sizing the run's ignored outputs"] == ["build", "pkg/app/dist"]
    assert result["ignored_not_retained"] == ["node_modules/"] and result["remote_folder"] == "/srv/runs/inst/inv-nested"
    scripts = dict(host.steps)
    assert "':(exclude)pkg/app/.review-evidence'" in scripts["Reading the run's result"]
    assert "for c in inst inv-nested work;" in scripts["Listing the run's outputs"]
    assert "diff-index --cached -p --binary --full-index --no-color --no-ext-diff --no-textconv" in scripts[
        "Reading the run's result"]
    assert noted and noted[0]["ignored"] == result["ignored_retained"] == len(result["ignored_returned"])
    assert returns.hold("inv-nested") == ""
    assert json.dumps(result)  # the facts stay plain data for the card and the capture record


def test_a_nested_run_without_its_own_binding_never_uses_the_enclosing_snapshot(tmp_path, monkeypatch, holds):
    from ouroboros import subagent_worktrees

    host = Host(["build/"], {"build/notes.txt": b"ordinary output\n"})
    top, _, _, mirror = _mirror_stage(tmp_path, monkeypatch, host, bound=False)
    monkeypatch.setattr(subagent_worktrees, "find_execution_snapshot",
                        lambda sid: {"kind": "delegated_exec", "snapshot_id": sid, "path": str(top)})
    result = mirror()
    assert (result["state"], result["code"]) == ("refused", "local_copy_geometry_unknown")
    assert not host.steps and not (top / "build").exists()


def test_sibling_returns_while_nested_repository_remains_owed(tmp_path, monkeypatch, holds):
    from ouroboros import remote_workspace
    host = Host([], {}, patch=b'ordinary patch', postimage_bytes=3)
    original = host.step
    def step(h, script, sink, what, feed=None):
        if what == 'Listing unrepresentable outputs':
            sink.write(b'g\tinner\0')
            return SimpleNamespace(code=0, stderr=b'')
        return original(h, script, sink, what, feed)
    host.step = step
    top, _, _, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    monkeypatch.setattr(remote_workspace, '_patch_path_error', lambda *_: '')
    def apply(root, patch, *flags):
        assert root == top and patch.read_bytes() == b'ordinary patch'
        if not flags:
            (root / 'sibling.txt').write_bytes(b'ok\n')
        return SimpleNamespace(returncode=0, stderr=b'')
    monkeypatch.setattr(remote_workspace, '_apply', apply)
    result = mirror()
    assert result['state'] == 'applied' and (top / 'sibling.txt').read_bytes() == b'ok\n'
    assert result['unreturned'] == returns.unreturned('inv-nested') == [
        returns.owed('inner', None, 'a nested repository: not copied back')]
    assert returns.hold('inv-nested') == 'files_not_returned'


def test_apply_checks_receiving_disk_and_charges_only_the_write(tmp_path, monkeypatch, holds):
    from ouroboros import remote_workspace

    host = Host([], {}, patch=b'ordinary patch', postimage_bytes=8)
    top, _local, _noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    free, calls, charges = [7], [], []
    monkeypatch.setattr(returns.ReturnBudget, '_free', lambda self, where=None: free[0] if where == top else 2 << 20)
    spend = returns.ReturnBudget.spend

    def charge(self, size):
        charges.append(size)
        spend(self, size)

    def apply(root, _patch, *flags):
        calls.append(flags)
        present = (root / 'note.txt').exists()
        if not flags:
            (root / 'note.txt').write_bytes(b'new note')
        return SimpleNamespace(returncode=int(present and flags == ('--check',)), stderr=b'')

    monkeypatch.setattr(returns.ReturnBudget, 'spend', charge)
    monkeypatch.setattr(remote_workspace, '_patch_path_error', lambda *_: '')
    monkeypatch.setattr(remote_workspace, '_apply', apply)
    refused = mirror()
    assert refused['state'] == 'no_room_here' and refused['postimage_bytes'] == 8
    assert calls == [('--check',)] and not (top / 'note.txt').exists()
    free[0] = 8
    assert mirror()['state'] == 'applied' and calls[-1] == ()
    assert charges == [len(host.patch), len(host.patch), 8]
    free[0] = 0
    assert mirror()['state'] == 'already_applied' and calls[-1] == ('--reverse', '--check')
    assert charges == [len(host.patch), len(host.patch), 8, len(host.patch)]


def test_artifact_and_evidence_share_one_retained_allowance(tmp_path, monkeypatch):
    from ouroboros import delegate_custody, remote_workspace

    monkeypatch.setattr(returns, 'TOTAL_MAX', 5)
    monkeypatch.setattr(returns.ReturnBudget, '_free', lambda *_: 20)
    monkeypatch.setattr(delegate_custody, 'delegated_capture_dir', lambda *_: tmp_path)
    monkeypatch.setattr(delegate_custody, 'capture_key', lambda *_: 'sample')
    monkeypatch.setattr(remote_workspace, '_bound_host', lambda *_a, **_k: {})

    def stream(_run, _path, sink):
        sink.write(b'one')
        return {'size': 3}

    def evidence(_host, _remote, _local, _capture, budget):
        assert budget.spent == 3 and budget.fits(2) and not budget.fits(3)
        return {'state': 'none'}

    monkeypatch.setattr(remote_workspace, '_return_evidence', evidence)
    out = remote_workspace._retain_workspace_returns(
        None, SimpleNamespace(task_id='t', run_id='r'), SimpleNamespace(stream_run_artifact=stream), {},
        {'workProduct': {'path': 'final/note.txt'}})
    assert pathlib.Path(out['work_product']['local']).read_bytes() == b'one'


@pytest.mark.parametrize('outcome', ['whole', 'short', 'different_folder', 'unread_product'])
def test_declared_remote_live_files_keep_verified_bytes_and_do_not_release_unread_results(tmp_path, monkeypatch, outcome):
    from ouroboros import delegate_custody, remote_workspace

    def sha(body):
        return hashlib.sha256(body).hexdigest()

    def file_state(name, body):
        return {'kind': 'file', 'mode': 420, 'sizeBytes': len(body), 'sha256': 'sha256:' + sha(body),
                'artifactPath': 'final/files/' + name}

    first, last = b'ab', b'cd'
    a, b = file_state('a.txt', first), file_state('b.txt', last)
    before = {key: value for key, value in a.items() if key != 'artifactPath'}
    workspace = '/srv/sample/project'
    root = '/srv/sample/other' if outcome == 'different_folder' else workspace
    raw = json.dumps({'version': 1, 'sourceRoot': root, 'executionRoot': root, 'isolation': 'live',
                      'scopePaths': [], 'complete': True, 'entries': [
                          {'path': 'a.txt', 'before': before, 'after': a},
                          {'path': 'also-a.txt', 'before': None, 'after': a},
                          {'path': 'b.txt', 'before': 'unknown', 'after': b}]}).encode()
    manifest_path = 'final/files/manifest.json'
    product = {'kind': 'files', 'files': {'manifest': manifest_path}, 'meta': {'manifest_sha256': 'sha256:' + sha(raw)}}
    artifacts = {manifest_path: raw, a['artifactPath']: first, b['artifactPath']: last}
    ref = {'kind': 'remote', 'connection': 'example', 'workspace': workspace}
    asked, charged, disposed = [], [], []

    def stream(_run, path, sink, *, expected):
        asked.append(path)
        body = artifacts[path]
        sink.write(body)
        assert expected['sha256'].removeprefix('sha256:') == sha(body)
        assert expected.get('sizeBytes', len(body)) == len(body)
        return {'size': len(body), 'sha256': sha(body)}

    def evidence(_host, _remote, _local, _capture, budget):
        charged.append(budget.spent)
        return {'state': 'none'}

    monkeypatch.setattr(returns, 'TOTAL_MAX', len(raw) + len(first) + (0 if outcome == 'short' else len(last)))
    monkeypatch.setattr(returns.ReturnBudget, '_free', lambda *_: 2048)
    monkeypatch.setattr(delegate_custody, 'delegated_capture_dir', lambda *_: tmp_path)
    monkeypatch.setattr(delegate_custody, 'capture_key', lambda *_: 'sample')
    monkeypatch.setattr(delegate_custody, 'record_patch_disposed', lambda *_a, **kw: disposed.append(kw['disposition']))
    monkeypatch.setattr(remote_workspace, '_bound_host', lambda *_a, **_k: {})
    monkeypatch.setattr(remote_workspace, '_return_evidence', evidence)
    monkeypatch.setattr('ouroboros.delegate_registration_policy.evidence_only', lambda _: False)
    detail = {'summary': {'state': 'succeeded', 'workProduct': {'path': 'final/legacy.txt'}},
              'workProduct': None if outcome == 'unread_product' else product,
              'artifacts': [{'path': 'final/work_product.yaml'}]}
    gateway = SimpleNamespace(engine_ref=ref, get_run=lambda _: detail, stream_run_artifact=stream)
    entry = SimpleNamespace(engine_ref=ref, run_id='run', task_id='task', snapshot_id='snapshot', patch_disposed=False,
                            resource_ref={'workspace_kind': 'directory', 'strategy': 'direct', 'scopePaths': []})
    block = remote_workspace.remote_workspace_block(entry, gateway=gateway, drive=tmp_path)
    assert disposed == (['remote_workspace'] if outcome == 'whole' else [])
    if outcome == 'unread_product':
        assert block['status'] == 'failed' and not asked
        return
    kept = block['retained']['work_product']
    if outcome == 'different_folder':
        assert block['status'] == 'failed' and asked == [manifest_path] and charged == [0]
        assert kept['unread'] and not kept['files']
        return
    assert asked == [manifest_path, a['artifactPath'], b['artifactPath']]
    assert charged == [kept['bytes']] == [len(raw) + len(first) + (len(last) if outcome == 'whole' else 0)]
    assert kept['scope_paths'] == [] and kept['manifest_complete'] is True
    same = [row for row in kept['files'] if row.get('source_path') in ('a.txt', 'also-a.txt')]
    assert len(same) == 2 and same[0]['path'] == same[1]['path']
    assert pathlib.Path(same[0]['path']).read_bytes() == first
    if outcome == 'short':
        assert block['status'] == 'failed' and not kept['complete'] and kept['gaps'][0]['path'] == 'b.txt'
        assert not (tmp_path / 'remote_workspace' / 'files' / sha(raw) / 'after-2').exists()
    else:
        assert block['status'] == 'remote_workspace' and kept['complete'] and not kept['gaps']


def test_names_survive_a_failed_evidence_step_and_an_unwritable_debt_record_stops_the_capture(
        tmp_path, monkeypatch, holds):
    """Once the copy is listed, no failure makes its names vanish: the evidence step's failure leaves every eligible
    output a debt and the patch unapplied with nothing returned, said apart; a debt record that cannot be written
    stops the capture before the patch, with its own retry class."""
    from ouroboros import remote_engines, utils

    host = Host(["build/", "node_modules/"], {"build/a.txt": b"aa", "build/big.bin": b"bbb",
                                              "node_modules/x/y.js": b"cache"})
    _top, _local, noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)

    def no_answer(*_a, **_k):
        raise ClaudexorUnavailable("remote_ssh_timeout", "no answer")

    monkeypatch.setattr(remote_engines, "run_ssh", no_answer)
    unread = mirror()
    assert unread["state"] == "evidence_unread" and unread["retry"] == "transient"
    assert unread["patch_state"] == "not_applied" and unread["returned_here"] == 0 and not noted
    assert unread["unreturned"] == returns.unreturned("inv-nested") == [
        returns.owed(".review-evidence/", None, "not read from the host (remote_ssh_timeout)"),
        returns.owed("build/", None, "not brought back yet: the run's evidence came first (unreachable)")]
    assert "Sizing the run's ignored outputs" not in host.asked and "Reading the run's result" not in host.asked
    assert returns.hold("inv-nested") == "files_not_returned"
    monkeypatch.setattr(remote_engines, "run_ssh", lambda *_a, sink=None, **_k: sink.write(b""))
    monkeypatch.setattr(returns, "IGNORED_FILE_MAX", 2)  # build/a.txt comes back, build/big.bin waits

    def unwritable(*_a, **_k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(utils, "atomic_write_json", unwritable)
    stopped = mirror()
    assert stopped["state"] == "holds_unrecorded" and stopped["code"] == "ENOSPC" and stopped["retry"] == "transient"
    # build/a.txt came back, but its manifest could not be written either: it is not kept, so it waits by name too
    assert stopped["returned_here"] == 0 and stopped["patch_state"] == "not_applied"
    assert stopped["unreturned"] == unread["unreturned"]  # only the earlier ledger write landed
    assert stopped["unrecorded"] == [returns.owed("build/big.bin", 3, "larger than 5 MiB"),
                                    returns.owed("build/a.txt", None, "not recorded here (ENOSPC)")]
    assert "Reading the run's result" not in host.asked and not noted


def test_a_local_file_in_the_evidence_way_refuses_the_return_and_its_names_outlive_an_empty_next_answer(
        tmp_path, monkeypatch, holds):
    """A local regular file stands where the host's evidence has a folder: nothing moves, every file the stream named
    waits by name and size, and a later answer with no evidence at all proves nothing about them."""
    from ouroboros import remote_engines

    _top, local, _noted, mirror = _mirror_stage(tmp_path, monkeypatch, Host([], {}), nested=False)
    (local / ".review-evidence").mkdir()
    (local / ".review-evidence" / "shots").write_text("a local file where the host has a folder")
    stream = _tar(tmp_path / "e.tar", [(".review-evidence", "d", ""), (".review-evidence/report.md", "f", b"found"),
                                       (".review-evidence/shots", "d", ""),
                                       (".review-evidence/shots/page.png", "f", b"\x89PNG")]).read_bytes()
    monkeypatch.setattr(remote_engines, "run_ssh", lambda *_a, sink=None, **_k: sink.write(stream))
    refused = mirror()
    assert refused["state"] == "evidence_unread" and refused["evidence"]["code"] == "evidence_local_conflict"
    assert refused["retry"] == "changed_input" and refused["returned_here"] == 0
    assert not (local / ".review-evidence" / "report.md").exists()  # nothing moved
    waiting = {item["path"]: item["bytes"] for item in returns.unreturned("inv-nested")}
    assert waiting == {".review-evidence/report.md": 5, ".review-evidence/shots/page.png": 4}
    monkeypatch.setattr(remote_engines, "run_ssh", lambda *_a, sink=None, **_k: sink.write(b""))  # nothing there now
    next_return = mirror()
    assert next_return["state"] == "no_changes"
    assert {item["path"]: item["bytes"] for item in next_return["unreturned"]} == waiting
    assert next_return["unreturned"] == returns.unreturned("inv-nested")


def test_a_connection_lost_right_after_a_known_name_keeps_that_name_and_owes_the_unread_rest(
        tmp_path, monkeypatch, holds):
    """The host stops answering one record after a name arrived whole: that name waits (sized when its size came),
    the record cut short is never believed, nothing more is read, and what the step never read whole waits as its
    folder, unsized (``./`` for the copy's listing); a later whole return settles them all."""
    top = tmp_path / "copy"
    top.mkdir()
    walk = Host(["build/", "c.log"], {"build/a.txt": b"aa", "build/b.txt": b"bbb", "c.log": b"log"})
    walk.lost["Sizing the run's ignored outputs"] = "build/a.txt"
    back = _bring(walk, top, tmp_path, monkeypatch)
    assert back["state"] == "unreachable" and back["returned"] == [] and back["settled"] == []
    assert {item["path"]: (item["bytes"], item["reason"]) for item in back["unreturned"]} == {
        "build/": (None, "not listed on the host (remote_ssh_failed)"),
        "c.log": (None, "not listed on the host (remote_ssh_failed)"),
        "build/a.txt": (2, "not read from the host (remote_ssh_failed)")}
    assert "Reading the run's ignored outputs" not in walk.asked and not (top / "build").exists()
    listing = Host(["build/", "dist/"], {"build/a.txt": b"aa"})
    listing.lost["Listing the run's outputs"] = "build/"
    _top, _local, _noted, mirror = _mirror_stage(tmp_path / "m", monkeypatch, listing, nested=False)
    first = mirror()
    assert first["state"] == "unreachable" and first["retry"] == "transient"
    assert {item["path"]: item["bytes"] for item in first["unreturned"]} == {"build/": None, "./": None}
    assert "Sizing the run's ignored outputs" not in listing.asked
    assert {item["path"] for item in returns.unreturned("inv-nested")} == {"build/", "./"}
    assert returns.release("inv-nested") == 2
    released = mirror()
    assert released["state"] == "unreachable" and released["unreturned"] == []
    assert listing.files["build/a.txt"] == b"aa"  # Release retired a debt, not those bytes
    listing.lost.clear()
    assert mirror()["state"] == "no_changes" and returns.hold("inv-nested") == ""


def test_names_this_computer_would_not_keep_apart_are_found_by_their_names_alone(monkeypatch):
    """One name twice, or a file and a folder by one name, on every computer; letter case aside on Windows and macOS,
    Unicode composition aside on macOS; every name below such a name too. Two folders of one name are one folder,
    and their distinct files stay apart. Only the names are compared: nothing is read or probed."""
    from ouroboros import confined_files, platform_layer

    names = [("e/Report.md", False), ("e/report.md", False), ("e/café.md", False), ("e/café.md", False),
             ("e/x", False), ("e/x/y.md", False), ("e/d", True), ("e/d", False), ("e/d/z.md", False),
             ("e/a.md", False), ("e/a.md", False), ("e/sub", True), ("e/Sub", True), ("e/sub/ok.md", False),
             ("e/Sub/fine.md", False), ("e/ok.md", False)]
    everywhere = {"e/x", "e/x/y.md", "e/d", "e/d/z.md", "e/a.md"}
    monkeypatch.setattr(confined_files, "IS_WINDOWS", False)
    monkeypatch.setattr(platform_layer, "IS_MACOS", False)  # Linux: names as they are
    assert returns.same_name_here(names) == everywhere
    monkeypatch.setattr(platform_layer, "IS_MACOS", True)
    assert returns.same_name_here(names) == everywhere | {"e/Report.md", "e/report.md", "e/café.md",
                                                          "e/café.md"}
    monkeypatch.setattr(platform_layer, "IS_MACOS", False)
    monkeypatch.setattr(confined_files, "IS_WINDOWS", True)
    assert returns.same_name_here(names) == everywhere | {"e/Report.md", "e/report.md"}


def test_evidence_entries_of_one_name_here_are_owed_once_each_and_neither_is_placed_over_the_other(
        tmp_path, monkeypatch):
    """Two results never land on one place: an entry named twice, a file and a folder by one name (the files below
    it included), a link and a folder by one name and, by a Mac's rules, two names apart only by letter case all
    wait, each once and unsized; the rest comes back and is counted once."""
    from ouroboros import platform_layer

    monkeypatch.setattr(platform_layer, "IS_MACOS", True)
    archive = _tar(tmp_path / "e.tar", [
        (".review-evidence", "d", ""), (".review-evidence/a.md", "f", b"first"),
        (".review-evidence/a.md", "f", b"second!"), (".review-evidence/x", "f", b"x"),
        (".review-evidence/x/y.md", "f", b"y"), (".review-evidence/d", "d", ""), (".review-evidence/d", "l", "a.md"),
        (".review-evidence/Ok.md", "f", b"ok"), (".review-evidence/ok.md", "f", b"OK"),
        (".review-evidence/b.md", "f", b"bb")])
    local = tmp_path / "copy"
    local.mkdir()
    budget = Room(1 << 20)
    placed = returns.place_evidence(archive, local, ".review-evidence", budget)
    assert placed["state"] == "returned" and placed["whole"] and placed["returned"] == [".review-evidence/b.md"]
    assert placed["files"] == 1 and placed["bytes"] == 2 and budget.spent == 2
    assert placed["unreturned"] == placed["gaps"] == [returns.owed(f".review-evidence/{name}", None, returns._SAME_NAME)
                                                      for name in ("a.md", "x", "x/y.md", "d", "Ok.md", "ok.md")]
    assert sorted(path.name for path in (local / ".review-evidence").iterdir()) == ["b.md"]


def test_ignored_outputs_of_one_name_here_wait_by_name_and_are_never_asked_for(tmp_path, monkeypatch):
    """By a Mac's rules two outputs apart only by letter case, and an output whose name here is inside the run's
    evidence folder (which comes back on its own way first), all wait by name; the rest comes back."""
    from ouroboros import platform_layer

    monkeypatch.setattr(platform_layer, "IS_MACOS", True)  # a Mac's folders: letter case aside
    top = tmp_path / "copy"
    top.mkdir()
    host = Host(["build/", ".REVIEW-EVIDENCE/"], {"build/A.txt": b"A", "build/a.txt": b"a", "build/ok.txt": b"ok",
                                                  ".REVIEW-EVIDENCE/report.md": b"r"})
    back = _bring(host, top, tmp_path, monkeypatch, held=(".review-evidence",))
    assert back["state"] == "returned" and back["returned"] == ["build/ok.txt"]
    assert host.asked["Reading the run's ignored outputs"] == ["build/ok.txt"]
    assert back["unreturned"] == [returns.owed(path, None, returns._SAME_NAME)
                                  for path in (".REVIEW-EVIDENCE/report.md", "build/A.txt", "build/a.txt")]
    assert set(back["settled"]) == {"build/", ".REVIEW-EVIDENCE/", "build/ok.txt"}
    assert sorted(path.name for path in top.rglob("*")) == ["build", "ok.txt"]


def test_patch_names_skip_probing_when_distinct_or_already_coexisting(tmp_path, monkeypatch):
    """Ordinary distinct paths, exact repeats, edits to an existing exact-spelling file, and an injected directory
    listing where two case-variant spellings already coexist pass without creating any temporary probe folder."""
    top = tmp_path / "copy"
    (top / "pkg").mkdir(parents=True)
    (top / "pkg" / "Report.md").write_text("a\n")
    (top / "pkg" / "report.md").write_text("b\n")
    (top / "notes.txt").write_text("n\n")
    real_listdir = os.listdir
    monkeypatch.setattr(returns, "_probe_siblings",
                        lambda *_: pytest.fail("the disk was probed when no probe was needed"))
    assert returns.patch_name_error(top, []) == ""
    assert returns.patch_name_error(top, ["notes.txt", "notes.txt", "pkg/other.txt", "docs/caf\u00e9.md"]) == ""
    monkeypatch.setattr(os, "listdir",
                        lambda p: ["Report.md", "report.md"] if pathlib.Path(p) == top / "pkg" else real_listdir(p))
    assert returns.patch_name_error(top, ["pkg/Report.md", "pkg/report.md"]) == ""
    assert not list(top.rglob(".ouroboros-names-*"))


def test_patch_names_check_existing_and_probed_spellings_and_clean_up(tmp_path, monkeypatch):
    """An existing exact spelling is the same path; a differently-spelled existing entry the volume folds onto is
    refused; candidate sibling spellings are probed in the deepest existing folder and leave nothing behind."""
    import tempfile

    top = tmp_path / "copy"
    (top / "docs").mkdir(parents=True)
    (top / "report.md").write_text("same\n")
    assert returns.patch_name_error(top, ["report.md", "docs/new.md"]) == ""

    real_lstat = os.lstat

    def folding_lstat(target):
        try:
            return real_lstat(target)
        except FileNotFoundError:
            parent, name = os.path.split(os.fspath(target))
            for entry in os.listdir(parent):
                if entry.casefold() == name.casefold():
                    return real_lstat(os.path.join(parent, entry))
            raise

    with monkeypatch.context() as folded:
        folded.setattr(os, "lstat", folding_lstat)
        assert "'Report.md'" in returns.patch_name_error(top, ["Report.md"])
        assert "'Docs/new.md'" in returns.patch_name_error(top, ["Docs/new.md"])

    def volume_folds(left_name, right_name):
        with tempfile.TemporaryDirectory(dir=top) as check:
            os.close(os.open(os.path.join(check, left_name), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            try:
                os.close(os.open(os.path.join(check, right_name), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            except FileExistsError:
                return True
            return False

    for pair in (("docs/Report.md", "docs/report.md"), ("caf\u00e9.md", "cafe\u0301.md")):
        assert (returns.patch_name_error(top, pair) != "") is volume_folds(
            pair[0].split("/")[-1], pair[1].split("/")[-1])
    assert not list(top.rglob(".ouroboros-names-*"))


def test_mirror_result_keeps_patch_on_folded_or_unverified_names_and_applies_distinct_ones(tmp_path, monkeypatch, holds):
    """A refused probe stops before Git writes. A successful apply or reverse-check cannot acknowledge delivery
    unless the disputed entries exist with their exact spellings. The host and Git are test doubles."""
    from ouroboros import remote_workspace

    patch_bytes = b"diff --git a/sub/Report.md b/sub/Report.md\ndiff --git a/sub/report.md b/sub/report.md\n"
    host = Host([], {}, patch=patch_bytes, postimage_bytes=12)
    top, _local, noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    listed = [b"1\t0\tsub/Report.md\0" + b"1\t0\tsub/report.md\0"]
    applied, mode = [], ["fold_probe"]
    monkeypatch.setattr(remote_workspace.subprocess, "run",
                        lambda *_a, **_k: SimpleNamespace(returncode=0, stdout=listed[0], stderr=b""))

    def fake_apply(root, _patch, *flags):
        applied.append(flags)
        if mode[0] == "reverse_unverified":
            return SimpleNamespace(returncode=int(flags == ("--check",)), stderr=b"")
        if not flags:
            (root / "sub").mkdir(exist_ok=True)
            (root / "sub" / "Report.md").write_bytes(b"upper\n")
            if mode[0] == "distinct":
                (root / "sub" / "notes.txt").write_bytes(b"notes\n")
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(remote_workspace, "_apply", fake_apply)
    monkeypatch.setattr(returns, "_probe_siblings", lambda _d, items: list(items)[-1] if mode[0] == "fold_probe" else "")
    for raw in (b"1\t0\tsub/Report.md\0" + b"1\t0\tsub/report.md\0", b"1\t0\tDocs/a.txt\0" + b"1\t0\tdocs/b.txt\0"):
        listed[0] = raw
        refused = mirror()
        assert refused["state"] == "patch_refused" and refused["patch_state"] == "not_applied"
        assert refused["retry"] == "changed_input" and pathlib.Path(refused["patch"]).read_bytes() == patch_bytes
    assert not applied and not noted

    mode[0] = "missing_second"
    listed[0] = b"1\t0\tsub/Report.md\0" + b"1\t0\tsub/report.md\0"
    post = mirror()
    assert post["state"] == "patch_refused" and post["patch_state"] == "applied_unverified" and not noted
    assert "after apply" in post["note"] and pathlib.Path(post["patch"]).read_bytes() == patch_bytes
    (top / "sub" / "Report.md").unlink()

    mode[0] = "reverse_unverified"
    rev = mirror()
    assert rev["state"] == "patch_refused" and rev["patch_state"] == "not_applied" and not noted

    mode[0] = "distinct"
    listed[0] = b"1\t0\tsub/Report.md\0" + b"1\t0\tsub/notes.txt\0"
    done = mirror()
    assert done["state"] == "applied" and done["patch_state"] == "applied" and len(noted) == 1


def test_the_owners_release_keeps_its_decision_and_lets_go_only_what_it_named(holds):
    """Let them go covers the rows the record holds when it is pressed, a folder what lies in it: a later return
    records any other name, which holds again; pressing again with nothing waiting changes nothing."""
    returns.record_unreturned("inv", [returns.owed("build/", None, "not read from the host (remote_ssh_failed)"),
                                      returns.owed("run.log", 6, returns.NO_ROOM)])
    assert returns.release("inv") == 2 and returns.hold("inv") == ""
    returns.record_unreturned("inv", [returns.owed("build/a.txt", 2, returns.NO_ROOM),
                                      returns.owed("run.log", 6, returns.NO_ROOM)])
    assert returns.hold("inv") == ""  # both lie in what the owner let go
    returns.record_unreturned("inv", [returns.owed("dist/app.js", 9, returns.NO_ROOM)])
    assert [item["path"] for item in returns.unreturned("inv")] == ["dist/app.js"]  # a name never let go holds
    assert returns.release("inv") == 1 and returns.release("inv") == 0
    record = json.loads((holds / "inv.json").read_text())
    assert record["files"] == []
    assert [item["path"] for item in record["released"]] == ["build/", "run.log", "dist/app.js"]
    assert returns.release("other") == 0 and not (holds / "other.json").exists()  # nothing waited: nothing let go
    returns.record_unreturned("other", [returns.owed("out.bin", 3, returns.NO_ROOM)])
    assert returns.hold("other") == "files_not_returned"


def test_kept_outputs_are_declared_beside_earlier_rows_and_each_block_names_their_real_bytes(tmp_path, holds):
    """Each return's files are declared with their own bytes beside what the capture already keeps, and its first
    folder stays; a capture block names each file with readers that open those very bytes."""
    cap = tmp_path / "capture"
    kept = cap / returns.RETURNED_DIRNAME
    (kept / "build").mkdir(parents=True)
    (kept / "build" / "a.txt").write_bytes(b"first\n")
    first = {"state": "returned", "returned": ["build/a.txt"], "settled": ["build/a.txt"], "unreturned": [],
             "kept_by_rule": []}
    assert returns.keep_manifest(cap, first, "pkg", "inv") == first
    (kept / "b.txt").write_bytes(b"second\n")
    second = {**first, "returned": ["b.txt"], "settled": ["b.txt"]}
    assert returns.keep_manifest(cap, second, "elsewhere", "inv") == second
    declared = returns.kept_outputs(cap)
    assert declared["folder"] == "pkg" and sorted(declared["files"]) == ["b.txt", "build/a.txt"]
    shown = returns.returned_outputs(cap, "delegated_runs/capture", "inv")["returned_outputs"]
    assert shown["count"] == 2 and shown["waiting_for_room"] == 0 and shown["folder"] == "pkg"
    assert shown["manifest_read"] == {"root": "artifact_store", "path": "delegated_runs/capture/returned.json"}
    assert [row["path"] for row in shown["files"]] == ["b.txt", "build/a.txt"]
    for row in shown["files"]:
        body = (kept / row["path"]).read_bytes()
        assert pathlib.Path(row["artifact"]).read_bytes() == body
        assert (row["bytes"], row["sha256"]) == (len(body), hashlib.sha256(body).hexdigest())
        assert row["read"] == {"root": "artifact_store", "path": f"delegated_runs/capture/returned/{row['path']}"}


def test_an_unreadable_kept_outputs_manifest_is_said_so_and_never_written_over(tmp_path, holds):
    """An inert rule check on made-up data: a manifest that cannot be read is no empty one. A capture block says so,
    and a return keeps its file a debt rather than write over what nothing read."""
    cap = tmp_path / "capture"
    (cap / returns.RETURNED_DIRNAME).mkdir(parents=True)
    (cap / returns.RETURNED_MANIFEST).write_text("not json")
    (cap / returns.RETURNED_DIRNAME / "c.txt").write_bytes(b"third\n")
    assert returns.returned_outputs(cap, "delegated_runs/capture")["returned_outputs"]["unreadable"] is True
    back = {"state": "returned", "returned": ["c.txt"], "settled": ["c.txt"], "unreturned": [], "kept_by_rule": []}
    stopped = returns.keep_manifest(cap, back, "", "inv")
    assert stopped["state"] == "local_write_failed" and stopped["returned"] == [] and stopped["settled"] == []
    assert stopped["unreturned"] == [returns.owed("c.txt", None, "not recorded here (returned_manifest_unreadable)")]
    assert (cap / returns.RETURNED_MANIFEST).read_text() == "not json"


def test_a_late_return_has_only_the_allowance_its_whole_return_left(tmp_path, monkeypatch, holds):
    """What waited for room comes later within the session's one allowance: the spend its whole return confirmed
    and what its capture kept since, each counted once; with no spend confirmed nothing more comes."""
    from ouroboros import delegate_custody as custody

    cap = tmp_path / "capture"
    (cap / returns.RETURNED_DIRNAME).mkdir(parents=True)
    monkeypatch.setattr(custody, "delegated_capture_dir", lambda *_a: cap)
    monkeypatch.setattr(returns.ReturnBudget, "_free", lambda self, where=None: 2 * returns.TOTAL_MAX)
    row = SimpleNamespace(task_id="t", run_id="r", invocation_id="inv", capture_id="", snapshot_id="s")
    returns.record_unreturned("inv", [returns.owed("run.log", 6, returns.NO_ROOM)])
    assert returns._capture_budget(tmp_path, row)[2] is None and not returns.room_for_waiting(tmp_path, row)
    returns.note_spent("inv", returns.TOTAL_MAX - 30_000, cap)  # none of its ignored outputs was kept
    assert returns._capture_budget(tmp_path, row)[2].spent == returns.TOTAL_MAX - 30_000
    assert returns.room_for_waiting(tmp_path, row)  # run.log's stream takes 23 046 of the 30 000 bytes left
    (cap / returns.RETURNED_DIRNAME / "b.txt").write_bytes(b"x" * 8_000)
    back = {"state": "returned", "returned": ["b.txt"], "settled": ["b.txt"], "unreturned": [], "kept_by_rule": []}
    returns.keep_manifest(cap, back, "", "inv")  # a later return kept 8 000 bytes more
    assert returns._capture_budget(tmp_path, row)[2].spent == returns.TOTAL_MAX - 22_000
    assert not returns.room_for_waiting(tmp_path, row) and returns.release("inv") == 1
    assert json.loads((holds / "inv.json").read_text())["spent"] == {"bytes": returns.TOTAL_MAX - 30_000, "kept": 0}


def test_evidence_short_of_room_here_keeps_the_capture_owed_until_it_is_in(tmp_path, monkeypatch, holds):
    """Evidence read whole but short of room on this computer keeps the capture owed (transient), never ready with
    the evidence only named; a later try with room brings it into the local copy for the named-evidence step."""
    from ouroboros import remote_engines

    _top, local, noted, mirror = _mirror_stage(tmp_path, monkeypatch, Host([], {}), nested=False)
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as bundle:
        info = tarfile.TarInfo(".review-evidence/report.md")
        info.size, info.mode = 10, 0o644
        bundle.addfile(info, io.BytesIO(b"checks ran"))

    def evidence(*_a, sink=None, **_k):
        sink.write(stream.getvalue())
        return SimpleNamespace(code=0, stdout=b"", stderr=b"")

    free = [5]
    monkeypatch.setattr(remote_engines, "run_ssh", evidence)
    monkeypatch.setattr(returns.ReturnBudget, "_free", lambda self, where=None: free[0] if where == local else 2 << 20)
    owed = mirror()
    assert (owed["state"], owed["retry"], owed["patch_state"]) == ("no_room_here", "transient", "empty"), owed
    assert not noted and not (local / ".review-evidence").exists() and returns.hold("inv-nested") == "files_not_returned"
    free[0] = 2 << 20
    done = mirror()
    assert done["state"] == "no_changes" and len(noted) == 1 and returns.hold("inv-nested") == ""
    assert (local / ".review-evidence" / "report.md").read_bytes() == b"checks ran"


def test_a_kept_output_settles_only_where_its_declared_bytes_are_and_comes_again_only_as_that_version(
        tmp_path, monkeypatch, holds):
    """On a later try a declared output settles only with those very bytes on the real folder; gone, the same version
    comes again, and another version the host now holds is never placed over the declaration."""
    body = b"<p>the result</p>"
    top = tmp_path / "capture" / returns.RETURNED_DIRNAME
    (top / "build").mkdir(parents=True)
    (top / "build" / "report.html").write_bytes(body)
    kept = {"build/report.html": {"path": "build/report.html", "bytes": len(body),
                                  "sha256": hashlib.sha256(body).hexdigest(), "mode": 0o644}}
    host = Host(["build/"], {"build/report.html": body})
    monkeypatch.setattr(returns, "host_step", host.step)

    def again():
        return returns.return_ignored({"ssh_host": "u@h", "connection": "vps"}, WAY, top, tmp_path / "capture",
                                      host.entries, Room(1 << 20), kept=kept)

    first = again()
    assert set(first["settled"]) == {"build/", "build/report.html"} and not first["returned"]
    assert "Reading the run's ignored outputs" not in host.asked  # the same bytes there: nothing is asked for
    (top / "build" / "report.html").unlink()
    second = again()
    assert second["returned"] == ["build/report.html"] and (top / "build" / "report.html").read_bytes() == body
    (top / "build" / "report.html").unlink()
    host.changed["build/report.html"] = b"<p>other text</p>"  # the same size, other bytes
    third = again()
    assert third["returned"] == [] and not (top / "build" / "report.html").exists()
    assert third["unreturned"] == [returns.owed("build/report.html", len(body), returns._NOT_DECLARED)]


def test_a_room_retry_counts_kept_files_and_recovers_a_nested_ordinary_output(tmp_path, monkeypatch, holds):
    from ouroboros import delegate_custody

    first, nested = "build/notes.txt", "examples/.review-evidence/report.log"
    held = "pkg/app/.review-evidence/report.txt"
    host = Host(["build/", "examples/", "pkg/app/.review-evidence/"],
                {first: b"note\n", nested: b"notes\n", held: b"review\n"})
    _top, _local, _noted, mirror = _mirror_stage(tmp_path, monkeypatch, host)
    cap, free = tmp_path / "capture", [46_500]
    clock = [100.0]
    monkeypatch.setattr(returns, "time", SimpleNamespace(time=lambda: clock[0]))

    monkeypatch.setattr(returns.ReturnBudget, "_free", lambda self, where=None: free[0])
    monkeypatch.setattr(delegate_custody, "delegated_capture_dir", lambda *_: cap)
    monkeypatch.setattr(delegate_custody, "capture_key", lambda *_: "sample")
    monkeypatch.setattr(delegate_custody, "disposition_lock_path", lambda *_: tmp_path / "disposition.lock")
    before = mirror()
    assert before["state"] == "no_changes" and before["ignored_returned"] == [first]
    assert [item["path"] for item in returns.waiting_for_room("inv-nested")] == [nested]
    free[0] = 10_000
    again = mirror()
    assert again["ignored_returned"] == [] and again["ignored_retained"] == again["returned_here"] == 1
    assert returns.card_return_receipt(cap)["ignored"] == 1 and not again["evidence"].get("files")
    row = SimpleNamespace(invocation_id="inv-nested", task_id="task", run_id="run",
                          engine_ref={"kind": "remote", "connection": "vps"})
    old_receipt = returns.card_return_receipt(cap)
    assert old_receipt["at"] == 100.0
    clock[0] = 200.0
    assert returns.bring_waiting_home(tmp_path, row) == {"state": "returned", "returned": [], "waiting": 1}
    assert returns.card_return_receipt(cap) == old_receipt  # no file arrived on this retry
    free[0] = 2 << 20
    clock[0] = 300.0
    assert returns.bring_waiting_home(tmp_path, row) == {"state": "returned", "returned": [nested], "waiting": 0}
    assert host.asked["Reading the run's ignored outputs"] == [nested]
    assert (cap / returns.RETURNED_DIRNAME / nested).read_bytes() == b"notes\n"
    assert not (cap / returns.RETURNED_DIRNAME / held).exists() and not returns.unreturned("inv-nested")
    assert returns.card_return_receipt(cap) == {**old_receipt, "ignored": 2, "at": 300.0}


@pytest.mark.parametrize("phase", ["first_full_receipt", "before_clearing_late_debt", "full_recollection"])
def test_delivery_recovery_reuses_its_durable_receipt(tmp_path, monkeypatch, holds, phase):
    from ouroboros import delegate_custody, remote_workspace

    a, b = "build/a.txt", "more/b.txt"
    host = Host(["build/", "more/"], {a: b"note\n", b: b"next\n"})
    _top, _local, _noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    cap, clock, free = tmp_path / "capture", [100.0], [2 << 20]
    inv = "inv-nested"
    row = SimpleNamespace(invocation_id=inv, task_id="task", run_id="run",
                          engine_ref={"kind": "remote", "connection": "vps"})
    monkeypatch.setattr(returns, "time", SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(returns.ReturnBudget, "_free", lambda self, where=None: free[0])
    monkeypatch.setattr(delegate_custody, "delegated_capture_dir", lambda *_: cap)
    monkeypatch.setattr(delegate_custody, "capture_key", lambda *_: "sample")
    monkeypatch.setattr(delegate_custody, "disposition_lock_path", lambda *_: tmp_path / "disposition.lock")
    if phase == "first_full_receipt":
        write = returns._write_return_manifest
        refused = [False]

        def fail_once(folder, declared):
            if declared.get("receipt") and not refused[0]:
                refused[0] = True
                raise OSError(errno.ENOSPC, "receipt write interrupted")
            write(folder, declared)

        monkeypatch.setattr(returns, "_write_return_manifest", fail_once)
        returns.record_unreturned(inv, [returns.owed(a, 5, returns.NO_ROOM)])
        assert mirror()["state"] == "holds_unrecorded"
        assert (cap / returns.RETURNED_DIRNAME / a).read_bytes() == b"note\n"
        assert (partial := returns.card_return_receipt(cap))["state"] == "outputs_returned"
        assert partial["at"] == 100.0 and partial["ignored"] == 2 and partial["evidence_files"] is None
        assert returns.waiting_for_room(inv)[0]["path"] == a
        clock[0] = 200.0
        assert mirror()["state"] == "no_changes" and not returns.unreturned(inv)
        assert returns.card_return_receipt(cap)["at"] == 100.0
        return

    free[0] = 46_500  # allow just the first ordinary file
    assert mirror()["ignored_returned"] == [a]
    assert [item["path"] for item in returns.waiting_for_room(inv)] == [b]
    write_debt = returns.record_unreturned
    at_debt_clear = []

    def observe_debt_write(invocation, files, root=None, *, settled=()):
        if b in settled:
            at_debt_clear.append(returns.card_return_receipt(cap))
            if phase == "before_clearing_late_debt" and len(at_debt_clear) == 1:
                raise OSError(errno.ENOSPC, "debt write interrupted")
        return write_debt(invocation, files, root, settled=settled)

    monkeypatch.setattr(returns, "record_unreturned", observe_debt_write)
    free[0], clock[0] = 2 << 20, 200.0
    if phase == "full_recollection":
        assert mirror()["state"] == "no_changes"
    else:
        stopped = returns.bring_waiting_home(tmp_path, row)
        assert stopped["state"] == "unread" and stopped["waiting"] == 1
        manifest = (cap / returns.RETURNED_MANIFEST).read_bytes()
        free[0], clock[0] = 0, 300.0
        assert returns.room_for_waiting(tmp_path, row)
        monkeypatch.setattr(remote_workspace, "_bound_host", lambda *_: pytest.fail("verification reached the host"))
        assert returns.bring_waiting_home(tmp_path, row) == {"state": "returned", "returned": [], "waiting": 0}
        assert (cap / returns.RETURNED_MANIFEST).read_bytes() == manifest
    assert at_debt_clear and all(item["ignored"] == 2 and item["at"] == 200.0 for item in at_debt_clear)
    assert not returns.unreturned(inv)
    assert returns.card_return_receipt(cap)["at"] == 200.0


@pytest.mark.parametrize("lost_first_receipt", [False, True])
def test_mixed_delivery_replay_never_dates_the_existing_evidence_again(tmp_path, monkeypatch, holds,
                                                                   lost_first_receipt):
    from ouroboros import remote_engines

    if not hasattr(tarfile, "data_filter"):
        pytest.skip("evidence needs the safe tar filter")
    name, evidence = "build/report.txt", ".review-evidence/check.md"
    host = Host(["build/", ".review-evidence/"], {name: b"report"})
    _top, local, _notes, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    cap, clock = tmp_path / "capture", [100.0]
    monkeypatch.setattr(returns, "time", SimpleNamespace(time=lambda: clock[0]))
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as bundle:
        info = tarfile.TarInfo(evidence)
        info.size = len(b"checked")
        bundle.addfile(info, io.BytesIO(b"checked"))
    monkeypatch.setattr(remote_engines, "run_ssh", lambda *_a, sink=None, **_k: sink.write(stream.getvalue()))
    write = returns._write_return_manifest

    def drop_first_full(folder, declared):
        if lost_first_receipt and declared.get("receipt") and clock[0] == 100.0:
            raise OSError(errno.ENOSPC, "the first full receipt could not be written")
        write(folder, declared)

    monkeypatch.setattr(returns, "_write_return_manifest", drop_first_full)
    assert mirror()["state"] == ("holds_unrecorded" if lost_first_receipt else "no_changes")
    assert (local / evidence).read_bytes() == b"checked"
    assert (cap / returns.RETURNED_DIRNAME / name).read_bytes() == b"report"
    clock[0] = 200.0
    assert mirror()["state"] == "no_changes"
    complete = {"state": "no_changes", "changed_files": 0, "ignored": 1, "evidence_files": 1,
                "at": None if lost_first_receipt else 100.0}
    assert returns.card_return_receipt(cap) == complete
    clock[0] = 300.0
    assert mirror()["state"] == "no_changes"
    assert returns.card_return_receipt(cap) == complete


def test_card_receipt_does_not_invent_a_legacy_output_time(tmp_path):
    from ouroboros.utils import atomic_write_json

    atomic_write_json(tmp_path / returns.RETURNED_MANIFEST, {"folder": "", "files": [
        {"path": "a.txt", "bytes": 1, "sha256": hashlib.sha256(b"a").hexdigest(), "mode": 0o644}]})
    assert returns.card_return_receipt(tmp_path) == {"state": "outputs_returned", "changed_files": None,
                                                    "evidence_files": None, "ignored": 1, "at": None}
    legacy = {"state": "applied", "changed_files": 2, "evidence_files": 1, "ignored": 0, "at": 10}
    assert returns.card_return_receipt(tmp_path, legacy) == {**legacy, "ignored": 1, "at": None}
    (tmp_path / returns.RETURNED_MANIFEST).write_text("not JSON")
    assert returns.card_return_receipt(tmp_path, legacy) is None


def test_a_repeat_reports_only_outstanding_holds_after_release(tmp_path, monkeypatch, holds):
    host = Host(["old.log"], {"old.log": b"report"})
    _top, _local, _noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    monkeypatch.setattr(returns.ReturnBudget, "_free", lambda self, where=None: 10_000)
    first = mirror()
    assert first["state"] == "no_changes" and [row["path"] for row in first["unreturned"]] == ["old.log"]
    assert returns.release("inv-nested") == 1
    host.entries.append("new.log")
    host.files["new.log"] = b"another"
    again = mirror()
    assert again["unreturned"] == returns.unreturned("inv-nested")
    assert again["ignored_not_retained"] == ["new.log"]
    assert host.files["old.log"] == b"report"


def test_a_spend_for_what_waits_for_room_is_recorded_or_raises(tmp_path, monkeypatch, holds):
    """A file that waits only for room needs its session's spend recorded: a write that fails raises, so the capture
    stays owed and is asked again; with nothing waiting for room there is nothing to note."""
    from ouroboros import utils

    def unwritable(*_a, **_k):
        raise OSError(28, "No space left on device")

    returns.record_unreturned("inv", [returns.owed("run.log", 6, returns.NO_ROOM)])
    returns.record_unreturned("other", [returns.owed("inner", None, "a nested repository: not copied back")])
    monkeypatch.setattr(utils, "atomic_write_json", unwritable)
    with pytest.raises(OSError):
        returns.note_spent("inv", 10, tmp_path / "capture")
    returns.note_spent("other", 10, tmp_path / "capture")  # nothing waits for room: nothing to note
    returns.note_spent("never-recorded", 10, tmp_path / "capture")
