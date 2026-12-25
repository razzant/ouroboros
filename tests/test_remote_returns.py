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
    """An in-memory host copy, by Git-root names: what its collector lists, its regular files (``modes`` their own
    permissions, 0644 else; ``linked`` those with more names than one), and what each step was asked. ``gone`` files
    leave between the walk and the read, ``changed`` ones are read with other bytes, ``extra`` ones ride in the stream
    unasked, ``skip`` entries get no walk at all, a ``missing`` one is walked as gone (``m``, as the host's own walk
    says), a step in ``fail`` does not answer, and one in ``lost`` stops answering right after the record naming its
    name (the next record arrives cut short)."""

    def __init__(self, entries, files, patch=b"", *, postimage_bytes=0):
        self.entries, self.files, self.patch = list(entries), dict(files), patch
        self.postimage_bytes = postimage_bytes
        self.gone, self.changed, self.extra, self.skip, self.fail, self.lost = set(), {}, {}, set(), set(), {}
        self.steps, self.asked, self.modes, self.linked, self.missing = [], {}, {}, set(), set()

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
                if entry in self.missing:  # gone from the host since it was listed: its own walk says so
                    data += b"m\t0\t" + entry.encode() + b"\0"
                for path, content in sorted(self.files.items()):
                    if path == entry or path.startswith(entry + "/"):
                        data += b"f\t%d\t%s\0" % (len(content), path.encode())
            data += b"Z\t0\t\0"
        elif what == "Reading the run's ignored outputs":  # the envelope its script asks for: frames, else a tar
            members = [(name, "f", content, self.modes.get(name, 0o644)) for name, content in [
                *((n, self.changed.get(n, self.files[n])) for n in names if n not in self.gone), *self.extra.items()]]
            data = (_framed([(name, "h" if name in self.linked else kind, *rest) for name, kind, *rest in members])
                    if 'sh -c "$F"' in script else _tar_bytes([("./" + name, *rest) for name, *rest in members]))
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


_TYPES = {"f": stat.S_IFREG, "d": stat.S_IFDIR, "l": stat.S_IFLNK, "h": stat.S_IFREG}
_MODES = {"f": 0o644, "d": 0o755, "l": 0o777, "h": 0o644}  # what a host's ordinary entries hold unless a test says


def _tar_bytes(members):
    """An ordinary tar of ``(name, kind, data_or_link[, mode])`` members."""
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as bundle:
        for name, kind, value, *mode in members:
            info = tarfile.TarInfo(name)
            info.mode = mode[0] if mode else _MODES[kind]
            if kind == "f":
                info.size = len(value)
                bundle.addfile(info, io.BytesIO(value))
            else:
                info.type = {"d": tarfile.DIRTYPE, "l": tarfile.SYMTYPE, "h": tarfile.LNKTYPE}[kind]
                info.linkname = value
                bundle.addfile(info)
    return stream.getvalue()


def _tar(path, members):
    """An ordinary tar file of ``(name, kind, data_or_link[, mode])`` members."""
    path.write_bytes(_tar_bytes(members))
    return path


def _framed(members):
    """What the host's ``remote_returns._FRAMES`` writes for the same members below the tar floor, then its end mark:
    each entry's type and permissions as ``ls`` shows them (``h`` a regular file of more names than one, framed
    without its bytes), its size (a file's, else 0) and ``./``-rooted name, a file's bytes right after its header."""
    def shown(kind, mode):
        text = stat.filemode(_TYPES[kind] | mode).encode()
        return b"h" + text[1:] if kind == "h" else text

    return b"".join(b"%s\t%d\t./%s\0" % (shown(kind, mode[0] if mode else _MODES[kind]),
                                         len(value) if kind == "f" else 0, name.encode()) + (value if kind == "f" else b"")
                    for name, kind, value, *mode in members) + b"Z\t0\t\0"


def _stream(path, members):
    """``members`` as this Python's host stream (``remote_returns.stream_producer``): framed below the tar floor."""
    if returns.tar_reader_missing():
        path.write_bytes(_framed(members))
        return path
    return _tar(path, members)


def _answer(members):
    """An evidence step answering with the envelope its script asks for: frames when it runs ``_FRAMES``, else a tar;
    no members is a host that found nothing at the folder's name, so it writes nothing."""
    def run(_host, script, sink=None, **_k):
        sink.write(b"" if not members else _framed(members) if 'sh -c "$F"' in script else _tar_bytes(members))
        return SimpleNamespace(code=0, stdout=b"", stderr=b"")
    return run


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
    if returns.tar_reader_missing():  # this tarfile predates PEP 706: it is given no archive at all, ordinary or not
        assert returns.scan_tar(archive) == ([], returns.TAR_READER_MISSING)
        return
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
    ended = tmp_path / "ended.tar"  # the stream stops where its end blocks would start: tarfile alone calls it ended
    ended.write_bytes(archive.read_bytes()[:records[3][4]])
    assert returns.scan_tar(ended) == (records, "unfinished")
    monkeypatch.setattr(returns, "LISTING_MAX", 4)
    assert returns.scan_tar(archive) == (records[:2], "names")


def test_frames_read_into_the_records_a_tar_gives_without_any_tarfile(tmp_path, monkeypatch):
    """The stream a host frames below the tar floor (``_FRAMES``) reads into a tar's records, its names without their
    ``./``, each file's bytes at its offset and each mode as ``ls -ld`` showed it (a file its owner alone may read stays
    so); a stream cut inside a file keeps that file's record, its header having come whole, as a tar's read does, one
    ending before its end mark is unfinished, and names past ``LISTING_MAX`` stop it as for a tar. No tarfile is
    opened. Ordinary data only."""
    _older_tarfile(monkeypatch)
    archive = tmp_path / "s.frames"
    archive.write_bytes(_framed([("d", "d", ""), ("d/a", "f", b"aaa", 0o600), ("d/l", "l", "a"), ("d/e", "f", b"")]))
    records, cut = returns.scan_frames(archive)
    assert not cut and [(name, kind, size, mode) for name, kind, size, mode, *_ in records] == [
        ("d", "d", 0, 0o755), ("d/a", "f", 3, 0o600), ("d/l", "l", 0, 0o777), ("d/e", "f", 0, 0o644)]
    assert returns.scan_stream(archive) == (records, "")  # below the tar floor the stream is read as frames
    with open(archive, "rb") as data:
        data.seek(records[1][4])
        assert data.read(records[1][2]) == b"aaa"
    whole = archive.read_bytes()
    (tmp_path / "cut.frames").write_bytes(whole[:records[1][4] + 1])  # the stream stops inside d/a's bytes
    assert returns.scan_frames(tmp_path / "cut.frames") == (records[:2], "frame")  # d/a named, never read whole
    (tmp_path / "ended.frames").write_bytes(whole[:-len(b"Z\t0\t\0")])  # every entry came, its end mark did not
    assert returns.scan_frames(tmp_path / "ended.frames") == (records, "unfinished")
    monkeypatch.setattr(returns, "LISTING_MAX", 4)
    assert returns.scan_frames(archive) == (records[:2], "names")
    assert [returns._ls_mode(shown) for shown in ("rw-------", "rwsr-x--T", "rwxrwxrwt", "rw-r-lr--")] == [
        0o600, 0o4750 | 0o1000, 0o1777, None]


def test_evidence_is_placed_file_by_file_and_every_gap_and_the_rest_stay_owed(tmp_path, monkeypatch):
    archive = _stream(tmp_path / "e.stream", [(".review-evidence", "d", ""), (".review-evidence/a.md", "f", b"first"),
                                             (".review-evidence/b.md", "f", b"second"),
                                             (".review-evidence/latest", "l", "a.md")])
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
    stopped = returns.place_evidence(archive, tmp_path / "third", ".review-evidence", Room(1 << 20),
                                     stopped_by={"state": "unreachable", "code": "remote_command_failed"})
    assert (stopped["state"], stopped["code"], stopped["files"], stopped["returned"]) == (
        "unreachable", "remote_command_failed", 0, [])
    assert not (tmp_path / "third").exists()  # a step that failed places nothing, even of a stream that read whole
    assert {row["path"]: row["bytes"] for row in stopped["unreturned"]} == {
        ".review-evidence/latest": None, ".review-evidence/a.md": 5, ".review-evidence/b.md": 6,
        ".review-evidence/": None}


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
    from ouroboros.task_source_views import read_virtual_handle_bytes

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
    capture = tmp_path / 'task_results' / 'artifacts' / 'task' / 'delegated_runs' / 'sample'  # its real address
    monkeypatch.setattr(delegate_custody, 'delegated_capture_dir', lambda *_: capture)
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
    assert read_virtual_handle_bytes(pathlib.Path(same[0]['path'])) == first  # kept in the task's container
    if outcome == 'short':
        assert block['status'] == 'failed' and not kept['complete'] and kept['gaps'][0]['path'] == 'b.txt'
        assert read_virtual_handle_bytes(capture / 'remote_workspace' / 'files' / sha(raw) / 'after-2') is None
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
    monkeypatch.setattr(remote_engines, "run_ssh", _answer([
        (".review-evidence", "d", ""), (".review-evidence/report.md", "f", b"found"), (".review-evidence/shots", "d", ""),
        (".review-evidence/shots/page.png", "f", b"\x89PNG")]))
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


@pytest.mark.parametrize("ending", ["status_zero", "host_failed", "connection_lost"])
@pytest.mark.parametrize("older", [False, True])
def test_a_file_cut_short_after_its_header_waits_by_name_and_size_once_its_folder_is_gone(
        tmp_path, monkeypatch, holds, older, ending):
    """The evidence stream ends inside a file's bytes after its header came whole, in a tar or, below the tar floor,
    in frames, and the host then reports success, reports a failed step, or the connection is lost: nothing is placed,
    the step's own fact stays the reported cause, the file waits by its name and size beside its folder in either
    envelope, and a later answer with no evidence at all ends the folder's own debt, never the file's. Ordinary data
    only."""
    from ouroboros import remote_engines

    _top, local, _noted, mirror = _mirror_stage(tmp_path, monkeypatch, Host([], {}), nested=False)
    if older:
        _older_tarfile(monkeypatch)
    members = [(".review-evidence", "d", ""), (".review-evidence/notes.md", "f", b"checked\n")]

    def cut(_host, script, sink=None, **_k):  # the stream stops three bytes into the file's own bytes
        data = _framed(members) if 'sh -c "$F"' in script else _tar_bytes(members)
        sink.write(data[:data.index(b"checked\n") + 3])
        if ending == "connection_lost":
            raise ClaudexorUnavailable("remote_ssh_failed", "the connection was lost")
        return SimpleNamespace(code=1 if ending == "host_failed" else 0, stdout=b"", stderr=b"cut short")

    monkeypatch.setattr(remote_engines, "run_ssh", cut)
    first = mirror()
    cause = {"status_zero": "evidence_stream_unreadable", "host_failed": "remote_command_failed",
             "connection_lost": "remote_ssh_failed"}[ending]
    assert first["state"] == "evidence_unread" and first["evidence"]["code"] == cause, first
    assert first["retry"] == ("changed_input" if ending == "status_zero" else "transient")
    assert not (local / ".review-evidence").exists()  # nothing half-read is placed
    assert {item["path"]: item["bytes"] for item in returns.unreturned("inv-nested")} == {
        ".review-evidence/": None, ".review-evidence/notes.md": 8}
    monkeypatch.setattr(remote_engines, "run_ssh", lambda *_a, sink=None, **_k: sink.write(b""))  # nothing there now
    later = mirror()
    assert later["state"] == "no_changes" and returns.hold("inv-nested") == "files_not_returned"
    assert [(item["path"], item["bytes"]) for item in returns.unreturned("inv-nested")] == [
        (".review-evidence/notes.md", 8)]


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
    archive = _stream(tmp_path / "e.stream", [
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
    free = [5]
    monkeypatch.setattr(remote_engines, "run_ssh", _answer([(".review-evidence/report.md", "f", b"checks ran")]))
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


def _older_tarfile(monkeypatch):
    """This Python as one whose ``tarfile`` predates PEP 706 (as CPython 3.10.11's does: there its ``data_filter`` is
    already absent), with every open of an archive failing the test: no host stream may reach that parser."""
    def opened(*_a, **_k):
        raise AssertionError("a host stream reached a tarfile older than PEP 706")

    monkeypatch.delattr(tarfile, "data_filter", raising=False)
    monkeypatch.setattr(tarfile, "open", opened)


def test_below_the_tar_floor_an_ordinary_ignored_output_comes_back_framed_with_its_bytes(
        tmp_path, monkeypatch, holds):
    """On a Python whose tarfile predates PEP 706 the host is asked to frame the files it would have put in a tar, and
    the ordinary output comes back with its very bytes through the same checks: sized by the walk, placed verified,
    its folder settled, a folder the rules keep still a decision. The old tarfile opens nothing."""
    archive = _tar(tmp_path / "ordinary.tar", [("build/report.html", "f", b"<p>the result</p>")])
    top = tmp_path / "copy"
    top.mkdir()
    host = Host(["build/", "node_modules/"], {"build/report.html": b"<p>the result</p>",
                                              "node_modules/pkg/index.js": b"cache"})
    _older_tarfile(monkeypatch)
    assert returns.tar_reader_missing() and returns.scan_tar(archive) == ([], returns.TAR_READER_MISSING)
    back = _bring(host, top, tmp_path, monkeypatch)
    assert back["state"] == "returned" and back["returned"] == ["build/report.html"] and back["unreturned"] == [], back
    assert (top / "build" / "report.html").read_bytes() == b"<p>the result</p>"
    assert set(back["settled"]) == {"build/", "build/report.html"} and back["kept_by_rule"][0]["path"] == "node_modules/"
    assert host.asked["Sizing the run's ignored outputs"] == ["build"]
    assert host.asked["Reading the run's ignored outputs"] == ["build/report.html"]
    read = dict(host.steps)["Reading the run's ignored outputs"]
    assert 'sh -c "$F"' in read and "tar --null" not in read and "tar -cf" not in read
    assert not list((tmp_path / "capture").iterdir())  # the stream is gone


def test_below_the_tar_floor_the_patch_the_evidence_and_an_ignored_output_all_come_home(
        tmp_path, monkeypatch, holds):
    """The three ways home on a Python whose tarfile predates PEP 706. With no evidence on the host the result patch
    applies through Git as it always did, and the ordinary ignored output comes framed into the run's capture with its
    manifest; evidence the host holds comes framed into the local copy before the patch. Nothing waits on the host,
    and no archive reaches the old tarfile."""
    from ouroboros import remote_engines, remote_workspace

    body = b"made remotely\n"
    host = Host(["build/"], {"build/notes.txt": body}, patch=b"ordinary patch", postimage_bytes=len(body))
    top, local, _noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    scripts = []

    def evidence(members):  # the host's answer to the evidence step, each script it was asked kept
        answer = _answer(members)

        def run(_host, script, sink=None, **_k):
            scripts.append(script)
            return answer(_host, script, sink=sink)
        return run

    def apply(root, _patch, *flags):
        if not flags:
            (root / "found.md").write_bytes(body)
        return SimpleNamespace(returncode=0, stderr=b"")

    monkeypatch.setattr(remote_workspace, "_patch_path_error", lambda *_: "")
    monkeypatch.setattr(remote_workspace, "_apply", apply)
    _older_tarfile(monkeypatch)
    monkeypatch.setattr(remote_engines, "run_ssh", evidence([]))  # nothing at its name: an empty answer
    done = mirror()
    assert done["state"] == "applied" and done["evidence"] == {"state": "none"}, done
    assert (top / "found.md").read_bytes() == body and done["ignored_returned"] == ["build/notes.txt"]
    cap = tmp_path / "capture"
    assert (cap / returns.RETURNED_DIRNAME / "build" / "notes.txt").read_bytes() == body
    rows = json.loads((cap / returns.RETURNED_MANIFEST).read_text())["files"]
    assert [(row["path"], row["bytes"], row["sha256"]) for row in rows] == [
        ("build/notes.txt", len(body), hashlib.sha256(body).hexdigest())]
    assert done["unreturned"] == returns.unreturned("inv-nested") == [] and returns.hold("inv-nested") == ""
    monkeypatch.setattr(remote_engines, "run_ssh", evidence([  # the folder is there now, with one ordinary file
        (".review-evidence", "d", ""), (".review-evidence/check.md", "f", b"checked\n")]))
    again = mirror()
    assert again["state"] == "applied" and again["evidence"]["state"] == "returned" and again["evidence"]["files"] == 1
    assert (local / ".review-evidence" / "check.md").read_bytes() == b"checked\n"
    assert again["unreturned"] == [] and returns.hold("inv-nested") == ""
    assert len(scripts) == 2 and all('sh -c "$F"' in script and "tar -cf" not in script for script in scripts)
    assert 'sh -c "$F"' in dict(host.steps)["Reading the run's ignored outputs"]


def test_a_room_retry_below_the_tar_floor_brings_the_files_very_bytes(tmp_path, monkeypatch, holds):
    """The reconcile sweep on a Python whose tarfile predates PEP 706: a file that waited only for room comes framed
    into the run's capture once there is room, declared in its manifest before its debt ends, and then nothing holds
    the host copy or waits for room. The old tarfile opens nothing."""
    from ouroboros import delegate_custody, remote_identity, remote_workspace

    cap = tmp_path / "capture"
    (cap / returns.RETURNED_DIRNAME).mkdir(parents=True)
    host = Host([], {"run.log": b"noise\n"})
    monkeypatch.setattr(returns, "host_step", host.step)
    monkeypatch.setattr(returns.ReturnBudget, "_free", lambda self, where=None: 2 << 20)
    monkeypatch.setattr(delegate_custody, "delegated_capture_dir", lambda *_: cap)
    monkeypatch.setattr(delegate_custody, "capture_key", lambda *_: "sample")
    monkeypatch.setattr(delegate_custody, "disposition_lock_path", lambda *_: tmp_path / "disposition.lock")
    monkeypatch.setattr(remote_workspace, "_bound_host",
                        lambda *_a, **_k: {"connection": "vps", "ssh_host": "u@h", "remote_root": "/srv/runs"})
    monkeypatch.setattr(remote_identity, "installation_id", lambda: "inst")
    returns.record_unreturned("inv", [{**returns.owed("run.log", 6, returns.NO_ROOM), "retry_ignored_output": True}])
    returns.note_spent("inv", 0, cap)
    row = SimpleNamespace(invocation_id="inv", task_id="task", run_id="run",
                          engine_ref={"kind": "remote", "connection": "vps"})
    assert returns.room_for_waiting(tmp_path, row)
    _older_tarfile(monkeypatch)
    assert returns.bring_waiting_home(tmp_path, row) == {"state": "returned", "returned": ["run.log"], "waiting": 0}
    assert host.asked["Sizing the run's ignored outputs"] == host.asked["Reading the run's ignored outputs"] == ["run.log"]
    assert 'sh -c "$F"' in dict(host.steps)["Reading the run's ignored outputs"]
    assert (cap / returns.RETURNED_DIRNAME / "run.log").read_bytes() == b"noise\n"
    declared = json.loads((cap / returns.RETURNED_MANIFEST).read_text())["files"]
    assert [(item["path"], item["bytes"], item["sha256"]) for item in declared] == [
        ("run.log", 6, hashlib.sha256(b"noise\n").hexdigest())]
    assert returns.unreturned("inv") == [] and returns.hold("inv") == ""
    assert not returns.room_for_waiting(tmp_path, row)


def test_a_returned_file_keeps_the_permissions_its_host_gave_it_in_either_envelope(tmp_path, monkeypatch, holds):
    """An ignored output and an evidence file the host keeps to its owner (0600) are placed so here, from a tar and,
    below the tar floor, from frames: neither envelope widens them. Ordinary data only."""
    host = Host(["build/"], {"build/secret.log": b"owner only\n"})
    host.modes["build/secret.log"] = 0o600
    evidence = [(".review-evidence", "d", ""), (".review-evidence/notes.md", "f", b"mine\n", 0o600)]
    for older in (False, True):
        top = tmp_path / ("older" if older else "this")
        with monkeypatch.context() as patched:
            if older:
                _older_tarfile(patched)
            back = _bring(host, top / "outputs", tmp_path, patched)
            placed = returns.place_evidence(_stream(tmp_path / f"{top.name}.stream", evidence), top, ".review-evidence",
                                            Room(1 << 20))
        assert back["returned"] == ["build/secret.log"] and placed["returned"] == [".review-evidence/notes.md"]
        for path, body in ((top / "outputs" / "build" / "secret.log", b"owner only\n"),
                           (top / ".review-evidence" / "notes.md", b"mine\n")):
            assert path.read_bytes() == body
            if os.name == "posix":  # this computer keeps POSIX permissions
                assert stat.S_IMODE(path.stat().st_mode) == 0o600, path


@pytest.mark.skipif(os.name != "posix", reason="the host's scripts are POSIX shell, run here by /bin/sh")
def test_this_computers_own_shell_as_the_host_brings_a_0600_report_and_its_evidence_in_either_envelope(
        tmp_path, monkeypatch, holds):
    """No SSH, engine or service: this computer's own ``/bin/sh`` runs the very scripts a host runs (the walk, the
    verification, a tar or below the tar floor frames) over inert temporary files. A Git-ignored report.txt the run
    left with mode 0600 comes into the run's capture with those bytes and that mode in either envelope, named in its
    manifest, and a plain retry asks for nothing and redates nothing. The run's evidence, 0600 too, holds one identity
    in a tar and in frames, so reading it again in the other envelope is no new delivery. Ordinary data only."""
    import subprocess

    work = tmp_path / "host" / "work"
    (work / ".review-evidence").mkdir(parents=True)
    (work / ".gitignore").write_text("report.txt\n.review-evidence/\n")  # inert: no Git runs here
    for path, body in ((work / "report.txt", b"made remotely\n"),
                       (work / ".review-evidence" / "check.md", b"checked\n")):
        path.write_bytes(body)
        path.chmod(0o600)
    way, steps = (str(tmp_path / "host"), ["work"]), []

    def local_shell(_host, script, sink, what, feed=None):  # one host step, run by this computer's own /bin/sh
        stdin = io.BytesIO()
        if feed is not None:
            feed(stdin)
        steps.append(what)
        done = subprocess.run(["/bin/sh", "-c", returns._LOCALE + script], input=stdin.getvalue(),
                              capture_output=True, timeout=60)
        sink.write(done.stdout)
        return SimpleNamespace(code=done.returncode, stdout=b"", stderr=done.stderr)

    def bring(cap):  # one return of the report into ``cap``, kept there as its manifest declares
        return returns.return_ignored({"connection": "this computer"}, way, cap / returns.RETURNED_DIRNAME, cap,
                                      ["report.txt"], Room(1 << 20), kept=returns.kept_outputs(cap)["files"])

    monkeypatch.setattr(returns, "host_step", local_shell)
    evidence_cap, local, receipts = tmp_path / "evidence-capture", tmp_path / "copy", []
    evidence_cap.mkdir()
    for older in (False, True):  # this Python's own envelope, then frames as below the tar floor
        cap = tmp_path / f"capture-{older}"
        with monkeypatch.context() as patched:
            if older:
                _older_tarfile(patched)
            back = bring(cap)
            assert back["state"] == "returned" and back["returned"] == ["report.txt"], back
            placed = cap / returns.RETURNED_DIRNAME / "report.txt"
            assert placed.read_bytes() == b"made remotely\n" and stat.S_IMODE(placed.stat().st_mode) == 0o600
            returns.keep_manifest(cap, back, "", "inv")
            receipt, reads = returns.card_return_receipt(cap), steps.count("Reading the run's ignored outputs")
            again = bring(cap)  # a plain retry: the report is here as declared
            assert again["returned"] == [] and "report.txt" in again["settled"], again
            assert steps.count("Reading the run's ignored outputs") == reads
            assert returns.card_return_receipt(cap) == receipt and receipt["ignored"] == 1
            setup, producer = returns.stream_producer(".review-evidence")
            archive = tmp_path / f"evidence-{older}.stream"
            with open(archive, "wb") as sink:
                local_shell(None, collector.host_way(*way) + setup + collector.bounded(producer, 1 << 20), sink, "e")
            evidence = returns.place_evidence(archive, local, ".review-evidence", Room(1 << 20))
        assert evidence["state"] == "returned" and evidence["returned"] == [".review-evidence/check.md"], evidence
        assert ("delivered_at" in evidence) == (not older)  # unchanged bytes read again: no new delivery
        returns.record_full_return(evidence_cap, "", "inv-evidence",
                                   {"state": "no_changes", "changed_files": 0, "evidence": evidence})
        receipts.append(returns.card_return_receipt(evidence_cap))
    assert receipts[0] == receipts[1] and receipts[0]["at"] is not None  # one identity: one delivery date
    assert stat.S_IMODE((local / ".review-evidence" / "check.md").stat().st_mode) == 0o600


def test_below_the_tar_floor_a_file_of_several_names_waits_by_each_and_the_rest_comes_home(
        tmp_path, monkeypatch, holds):
    """A regular file the host keeps under more names than one (a hard link) is framed without its bytes, since frames
    cannot tell which of its names a tar would carry: as evidence each of its names is a gap, as an ignored output each
    waits on the host by name, and every other file comes home as it would. Ordinary data only."""
    _older_tarfile(monkeypatch)
    stream = _stream(tmp_path / "e.stream", [(".review-evidence", "d", ""), (".review-evidence/a.md", "h", ""),
                                             (".review-evidence/b.md", "h", ""), (".review-evidence/c.md", "f", b"own")])
    assert [(name, kind, size) for name, kind, size, *_ in returns.scan_frames(stream)[0]][1:3] == [
        (".review-evidence/a.md", "n", 0), (".review-evidence/b.md", "n", 0)]
    local = tmp_path / "copy"
    local.mkdir()
    placed = returns.place_evidence(stream, local, ".review-evidence", Room(1 << 20))
    assert placed["state"] == "returned" and placed["returned"] == [".review-evidence/c.md"] and placed["whole"], placed
    assert [(gap["path"], gap["reason"]) for gap in placed["gaps"]] == [  # a hard link, never called a symbolic one
        (".review-evidence/a.md", returns._SEVERAL_NAMES), (".review-evidence/b.md", returns._SEVERAL_NAMES)]
    assert (local / ".review-evidence" / "c.md").read_bytes() == b"own"
    assert not (local / ".review-evidence" / "a.md").exists() and not (local / ".review-evidence" / "b.md").exists()
    host = Host(["build/"], {"build/one.log": b"one\n", "build/two.log": b"two\n"})
    host.linked.add("build/one.log")
    top = tmp_path / "outputs"
    top.mkdir()
    back = _bring(host, top, tmp_path, monkeypatch)
    assert back["state"] == "returned" and back["returned"] == ["build/two.log"], back
    assert back["unreturned"] == [returns.owed("build/one.log", 4, returns._SEVERAL_NAMES)]
    assert (top / "build" / "two.log").read_bytes() == b"two\n" and not (top / "build" / "one.log").exists()


def test_the_same_evidence_in_the_other_envelope_keeps_its_delivery_date(tmp_path, monkeypatch, holds):
    """Repeats that read the same evidence in the other envelope (frames below the tar floor, then this Python's own)
    deliver nothing new: the receipt keeps the date its evidence came, never a repeat's. Ordinary data only."""
    from ouroboros import remote_engines

    _top, local, _noted, mirror = _mirror_stage(tmp_path, monkeypatch, Host([], {}), nested=False)
    cap, clock = tmp_path / "capture", [100.0]
    monkeypatch.setattr(returns, "time", SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(remote_engines, "run_ssh", _answer([
        (".review-evidence", "d", ""), (".review-evidence/check.md", "f", b"checked\n", 0o600)]))
    assert mirror()["state"] == "no_changes" and returns.card_return_receipt(cap)["at"] == 100.0
    for older, at in ((True, 200.0), (False, 300.0)):
        clock[0] = at
        with monkeypatch.context() as patched:
            if older:
                _older_tarfile(patched)
            assert mirror()["state"] == "no_changes"
        assert returns.card_return_receipt(cap)["at"] == 100.0, older
    assert (local / ".review-evidence" / "check.md").read_bytes() == b"checked\n"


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


@pytest.mark.parametrize("way_home", ["capture", "room_sweep"])
def test_a_file_placed_before_its_row_could_be_written_stays_as_it_came_and_is_not_dated_again(
        tmp_path, monkeypatch, holds, way_home):
    """An ordinary output is placed in the run's capture, then the write of its ``returned.json`` row fails: the
    capture's very first write, or the reconcile sweep's for a file that waited for room. The next return keeps those
    bytes though the host now holds others: it neither asks for them nor writes over them, names them as they are,
    counts them once and leaves their delivery time unknown rather than dating them again. A file new to the capture
    still comes, dated. Ordinary data only."""
    from ouroboros import delegate_custody

    first, late = "build/a.txt", "build/c.txt"
    host = Host(["build/"], {first: b"first\n", late: b"x" * 300})
    _top, _local, _noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    cap, clock, free, inv = tmp_path / "capture", [100.0], [46_500], "inv-nested"  # room for the first file alone
    row = SimpleNamespace(invocation_id=inv, task_id="task", run_id="run",
                          engine_ref={"kind": "remote", "connection": "vps"})
    monkeypatch.setattr(returns, "time", SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(returns.ReturnBudget, "_free", lambda self, where=None: free[0])
    monkeypatch.setattr(delegate_custody, "delegated_capture_dir", lambda *_: cap)
    monkeypatch.setattr(delegate_custody, "capture_key", lambda *_: "sample")
    monkeypatch.setattr(delegate_custody, "disposition_lock_path", lambda *_: tmp_path / "disposition.lock")
    write, failing = returns._write_return_manifest, [way_home == "capture"]

    def row_write(folder, declared):  # the next write of returned.json fails once, as a full disk fails it
        if failing[0]:
            failing[0] = False
            raise OSError(errno.ENOSPC, "No space left on device")
        write(folder, declared)

    monkeypatch.setattr(returns, "_write_return_manifest", row_write)
    if way_home == "capture":
        held_back = mirror()
        assert (held_back["state"], held_back["code"], held_back["retry"]) == ("ignored_unread", "ENOSPC", "transient")
        assert not (cap / returns.RETURNED_MANIFEST).exists()  # its bytes are here, named nowhere yet
        name, body, clock[0] = first, b"first\n", 200.0
        host.files[name] = b"another version\n"  # the host's copy changed since
        again = mirror()
        assert again["state"] == "no_changes" and again["ignored_returned"] == [] and again["returned_here"] == 1
        assert json.loads((holds / f"{inv}.json").read_text())["spent"] == {"bytes": 6, "kept": 6}  # counted once
    else:
        assert mirror()["state"] == "no_changes" and returns.card_return_receipt(cap)["at"] == 100.0
        failing[0], free[0], clock[0] = True, 2 << 20, 200.0
        assert returns.bring_waiting_home(tmp_path, row) == {"state": "local_write_failed", "returned": [],
                                                              "waiting": 1, "code": "ENOSPC"}
        name, body, clock[0] = late, b"x" * 300, 300.0
        host.files[name] = b"y" * 300  # the host's copy changed since
        assert returns.bring_waiting_home(tmp_path, row) == {"state": "returned", "returned": [], "waiting": 0}
    assert (cap / returns.RETURNED_DIRNAME / name).read_bytes() == body  # never written over
    rows = {item["path"]: item for item in json.loads((cap / returns.RETURNED_MANIFEST).read_text())["files"]}
    assert (rows[name]["bytes"], rows[name]["sha256"]) == (len(body), hashlib.sha256(body).hexdigest())
    reads = [what for what, _script in host.steps].count("Reading the run's ignored outputs")
    assert reads == (1 if way_home == "capture" else 2)  # its bytes were never asked for again
    assert returns.card_return_receipt(cap)["at"] is None  # when it came is not known: never this return's time
    if way_home == "capture":  # a file new to the capture still comes, and dates it
        free[0], clock[0] = 2 << 20, 300.0
        assert returns.bring_waiting_home(tmp_path, row) == {"state": "returned", "returned": [late], "waiting": 0}
        assert returns.card_return_receipt(cap)["at"] == 300.0 and returns.card_return_receipt(cap)["ignored"] == 2
    assert returns.hold(inv) == ""


@pytest.mark.parametrize("trouble", ["unreadable_here", "gone_from_host"])
def test_a_first_output_already_here_is_never_written_over_and_its_recorded_debt_keeps_it_named(
        tmp_path, monkeypatch, holds, trouble):
    """An ordinary output came into the run's capture but its ``returned.json`` row could not be written. On the next
    return this computer cannot read that copy for a moment: it is neither asked for nor written over, though the host
    now holds other bytes; it waits as unreadable here and the return is a local failure tried again, and that later
    try keeps it as it came. Or the host neither lists nor holds it any more: its recorded debt still names it, so it
    is kept as it came. Either way it is named once, counted once and given no delivery date. Ordinary data only."""
    first = "build/a.txt"
    host = Host(["build/"], {first: b"first\n"})
    _top, _local, _noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    cap, inv, failing, unreadable = tmp_path / "capture", "inv-nested", [True], [False]
    here = cap / returns.RETURNED_DIRNAME / first
    write, digest = returns._write_return_manifest, returns.file_digest

    def row_write(folder, declared):  # the first write of returned.json fails, as a full disk fails it
        if failing[0]:
            failing[0] = False
            raise OSError(errno.ENOSPC, "No space left on device")
        write(folder, declared)

    def read(path, member=None):  # this computer cannot read the copy here for a moment
        if unreadable[0] and member is None and pathlib.Path(path) == here:
            raise OSError(errno.EIO, "Input/output error")
        return digest(path, member)

    monkeypatch.setattr(returns, "_write_return_manifest", row_write)
    monkeypatch.setattr(returns, "file_digest", read)
    assert mirror()["state"] == "ignored_unread" and here.read_bytes() == b"first\n"  # here, named nowhere yet
    if trouble == "unreadable_here":
        host.files[first], unreadable[0] = b"another version\n", True
        held = mirror()
        assert (held["state"], held["code"], held["retry"]) == ("ignored_unread", "EIO", "transient"), held
        assert {item["path"]: item["reason"] for item in returns.unreturned(inv)}[first] == "unreadable here (EIO)"
        assert here.read_bytes() == b"first\n" and not (cap / returns.RETURNED_MANIFEST).exists()  # never written over
        unreadable[0] = False
    else:
        host.entries, host.missing = [], {first}  # no longer listed, and the host's own walk finds it gone
        del host.files[first]
    done = mirror()
    assert done["state"] == "no_changes" and done["ignored_returned"] == [] and done["returned_here"] == 1, done
    rows = json.loads((cap / returns.RETURNED_MANIFEST).read_text())["files"]
    assert [(row["path"], row["bytes"], row["sha256"]) for row in rows] == [
        (first, 6, hashlib.sha256(b"first\n").hexdigest())]
    assert here.read_bytes() == b"first\n"
    assert [what for what, _script in host.steps].count("Reading the run's ignored outputs") == 1  # asked once only
    assert returns.card_return_receipt(cap)["at"] is None and returns.hold(inv) == ""


@pytest.mark.parametrize("trouble", ["none", "unreadable_for_a_moment"])
def test_a_report_whose_row_and_debt_a_full_disk_refused_is_kept_as_it_came_though_the_host_names_nothing(
        tmp_path, monkeypatch, holds, trouble):
    """An ordinary report comes whole into the run's capture, then a full disk refuses both records of it, its
    ``returned.json`` row and its debt, so nothing names it. With room again the host's listing names nothing either
    (its own copy is gone), yet the next return finds the report in the capture's own folder and names it there as it
    came: the same bytes and mode, never asked of the host or written over, counted once in the session's allowance and
    in the card, and given no delivery date. While this computer cannot read it, it is not counted: the return is a
    local failure asked again and the report waits by name as unreadable here. A repeat changes nothing. Ordinary
    data only."""
    from ouroboros import utils

    name = "build/a.txt"
    host = Host(["build/"], {name: b"first\n"})
    host.modes[name] = 0o600
    _top, _local, noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    cap, inv = tmp_path / "capture", "inv-nested"
    here = cap / returns.RETURNED_DIRNAME / name
    write, spend, digest = utils.atomic_write_json, returns.ReturnBudget.spend, returns.file_digest
    refused, spent, unreadable, manifests = [], [], [False], []

    def full_disk(path, *_a, **_k):  # every record this computer writes meets a full disk
        refused.append(pathlib.Path(path).name)
        raise OSError(errno.ENOSPC, "No space left on device")

    def charge(self, size):  # what the session's one allowance counts
        spent.append(size)
        spend(self, size)

    def read(path, member=None):  # this computer cannot read the report for a moment
        if unreadable[0] and member is None and pathlib.Path(path) == here:
            raise OSError(errno.EIO, "Input/output error")
        return digest(path, member)

    monkeypatch.setattr(utils, "atomic_write_json", full_disk)
    monkeypatch.setattr(returns.ReturnBudget, "spend", charge)
    monkeypatch.setattr(returns, "file_digest", read)
    first = mirror()
    assert (first["state"], first["code"], first["retry"]) == ("holds_unrecorded", "ENOSPC", "transient"), first
    assert refused == [returns.RETURNED_MANIFEST, f"{inv}.json"]  # its row, then its debt: both refused
    assert here.read_bytes() == b"first\n" and not (cap / returns.RETURNED_MANIFEST).exists() and not noted
    assert returns.unreturned(inv) == [] and returns.hold(inv) == ""  # nothing names it any more
    placed = os.stat(here)
    monkeypatch.setattr(utils, "atomic_write_json", write)  # room again, and the host names nothing
    host.entries, host.files = [], {}
    if trouble == "unreadable_for_a_moment":
        unreadable[0] = True
        held = mirror()
        assert (held["state"], held["code"], held["retry"]) == ("ignored_unread", "EIO", "transient"), held
        assert held["returned_here"] == 0 and not (cap / returns.RETURNED_MANIFEST).exists()  # never counted unread
        assert returns.unreturned(inv) == [returns.owed(name, None, "unreadable here (EIO)")]
        unreadable[0] = False
    for _attempt in ("finds it", "repeats"):
        spent.clear()
        done = mirror()
        assert done["state"] == "no_changes" and done["ignored_returned"] == [] and done["unreturned"] == [], done
        assert done["returned_here"] == done["ignored_retained"] == 1 and returns.hold(inv) == ""
        assert sum(spent) == 6  # its bytes, counted once in this return's allowance
        manifest = json.loads((cap / returns.RETURNED_MANIFEST).read_text())
        assert [(row["path"], row["bytes"], row["sha256"]) for row in manifest["files"]] == [
            (name, 6, hashlib.sha256(b"first\n").hexdigest())]
        assert manifest.get("outputs_at") is None  # when it came is not known: never this return's time
        if os.name == "posix":  # this computer keeps POSIX permissions
            assert manifest["files"][0]["mode"] == 0o600
        card = returns.card_return_receipt(cap)
        assert card == noted[-1] == {"state": "no_changes", "changed_files": 0, "evidence_files": 0, "ignored": 1,
                                     "at": None}
        assert returns.returned_outputs(cap, "delegated_runs/capture", inv)["returned_outputs"]["count"] == 1
        now = os.stat(here)
        assert here.read_bytes() == b"first\n" and (now.st_ino, now.st_mtime_ns) == (placed.st_ino, placed.st_mtime_ns)
        manifests.append((cap / returns.RETURNED_MANIFEST).read_bytes())
    assert manifests[0] == manifests[1]  # the repeat names it once, as before, and writes nothing
    assert [what for what, _script in host.steps].count("Reading the run's ignored outputs") == 1  # its bytes once


@pytest.mark.parametrize("name, body, macos", [
    (".ouroboros-names-report/summary.txt", b"", None),  # empty, in a folder named as the name probe names its own
    ("build/._summary.txt", b"summary of the build\n", True)],  # named as macOS names an AppleDouble companion
    ids=["empty_report_in_a_probe_named_folder", "report_with_a_companion_name"])
def test_a_report_named_like_scratch_comes_back_by_the_row_written_before_it_took_its_place(
        tmp_path, monkeypatch, holds, name, body, macos):
    """An ordinary report under a name like this computer's own scratch (an empty one in a folder named as the name
    probe names its own, or on macOS one named as an AppleDouble companion) is named in ``returned.json``'s
    ``placing`` before it takes its place in the run's capture. Then the disk fills, so both later records of it are
    refused, its row and its debt, and with room again the host names nothing (its own copy is gone). Until then that
    row is no receipt: no capture block shows the report and no card counts it. The next return takes it by that row
    and names it as it came: the same bytes and mode, never asked of the host or written over, counted once in the
    session's allowance and once on the card, with no delivery date, its pending row ended by its own; a repeat
    changes nothing. Real scratch beside it that holds the same empty bytes, a stopped probe's folder, and on macOS the
    report's own companion, is never taken or named. Ordinary data only."""
    from ouroboros import platform_layer, utils

    if macos is not None:  # macOS's rule for companions, whichever computer runs this
        monkeypatch.setattr(platform_layer, "IS_MACOS", macos)
    host = Host([name.split("/")[0] + "/"], {name: body})
    host.modes[name] = 0o600
    _top, _local, noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    cap, inv = tmp_path / "capture", "inv-nested"
    here, digest = cap / returns.RETURNED_DIRNAME / name, hashlib.sha256(body).hexdigest()
    write, place, spend = utils.atomic_write_json, returns._place, returns.ReturnBudget.spend
    full, refused, spent, manifests = [False], [], [], []

    def placed(*args, **kwargs):  # the disk fills right after the report takes its place
        why = place(*args, **kwargs)
        full[0] = True
        return why

    def disk(path, *args, **kwargs):  # once it is full, every record this computer writes meets it
        if full[0]:
            refused.append(pathlib.Path(path).name)
            raise OSError(errno.ENOSPC, "No space left on device")
        write(path, *args, **kwargs)

    def charge(self, size):  # what the session's one allowance counts
        spent.append(size)
        spend(self, size)

    monkeypatch.setattr(returns, "_place", placed)
    monkeypatch.setattr(utils, "atomic_write_json", disk)
    monkeypatch.setattr(returns.ReturnBudget, "spend", charge)
    first = mirror()
    assert (first["state"], first["code"], first["retry"]) == ("holds_unrecorded", "ENOSPC", "transient"), first
    assert refused == [returns.RETURNED_MANIFEST, f"{inv}.json"]  # its row, then its debt: both refused
    assert here.read_bytes() == body and returns.unreturned(inv) == [] and not noted  # placed; no debt names it
    assert json.loads((cap / returns.RETURNED_MANIFEST).read_text()) == {
        "folder": None, "files": [], "placing": [{"path": name, "bytes": len(body), "sha256": digest}]}
    assert returns.returned_outputs(cap, "delegated_runs/capture", inv) == {}  # no capture block shows it yet
    assert returns.card_return_receipt(cap) is None  # and no card counts it
    came = os.stat(here)
    scratch = {f"{returns._PROBES}wxyz5678/Summary.txt": b""}  # what a stopped name probe left beside it
    if macos:
        scratch["build/._._summary.txt"] = b"\0\5\26\7\0\2\0\0"  # macOS's own companion of the report
    for path, data in scratch.items():
        (cap / returns.RETURNED_DIRNAME / path).parent.mkdir(parents=True, exist_ok=True)
        (cap / returns.RETURNED_DIRNAME / path).write_bytes(data)
    monkeypatch.setattr(utils, "atomic_write_json", write)  # room again, and the host names nothing
    host.entries, host.files = [], {}
    for _attempt in ("takes it", "repeats"):
        spent.clear()
        done = mirror()
        assert done["state"] == "no_changes" and done["ignored_returned"] == [] and done["unreturned"] == [], done
        assert done["returned_here"] == done["ignored_retained"] == 1 and returns.hold(inv) == ""
        assert sum(spent) == len(body)  # its bytes, counted once in this return's allowance
        manifest = json.loads((cap / returns.RETURNED_MANIFEST).read_text())
        assert [(row["path"], row["bytes"], row["sha256"]) for row in manifest["files"]] == [(name, len(body), digest)]
        assert manifest["placing"] == [] and manifest.get("outputs_at") is None  # its row ended it; no date is made
        if os.name == "posix":  # this computer keeps POSIX permissions
            assert manifest["files"][0]["mode"] == 0o600
        assert returns.card_return_receipt(cap) == noted[-1] == {"state": "no_changes", "changed_files": 0,
                                                                 "evidence_files": 0, "ignored": 1, "at": None}
        shown = returns.returned_outputs(cap, "delegated_runs/capture", inv)["returned_outputs"]
        assert shown["count"] == 1 and shown["files"][0]["read"] == {
            "root": "artifact_store", "path": f"delegated_runs/capture/{returns.RETURNED_DIRNAME}/{name}"}
        now = os.stat(here)
        assert here.read_bytes() == body and (now.st_ino, now.st_mtime_ns) == (came.st_ino, came.st_mtime_ns)
        assert all((cap / returns.RETURNED_DIRNAME / path).read_bytes() == data for path, data in scratch.items())
        manifests.append((cap / returns.RETURNED_MANIFEST).read_bytes())
    assert manifests[0] == manifests[1]  # the repeat names it once, as before, and writes nothing
    assert [what for what, _script in host.steps].count("Reading the run's ignored outputs") == 1  # its bytes once


def test_a_late_file_a_sweep_placed_before_its_row_failed_is_kept_once_the_host_no_longer_names_it(
        tmp_path, monkeypatch, holds):
    """A file that waited for room comes in on the reconcile sweep, but a full disk refuses its ``returned.json`` row,
    so only its old debt names it. When the host neither holds nor names it any more, the next sweep still finds it in
    the capture's own folder: it is named as it came, its bytes are never asked for again, and it waits for room no
    more, its debt settled rather than renamed after what the host's walk could not say. Ordinary data only."""
    from ouroboros import delegate_custody

    first, late = "build/a.txt", "build/c.txt"
    host = Host(["build/"], {first: b"first\n", late: b"x" * 300})
    _top, _local, _noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    cap, free, inv = tmp_path / "capture", [46_500], "inv-nested"  # room for the first file alone
    row = SimpleNamespace(invocation_id=inv, task_id="task", run_id="run",
                          engine_ref={"kind": "remote", "connection": "vps"})
    monkeypatch.setattr(returns.ReturnBudget, "_free", lambda self, where=None: free[0])
    monkeypatch.setattr(delegate_custody, "delegated_capture_dir", lambda *_: cap)
    monkeypatch.setattr(delegate_custody, "capture_key", lambda *_: "sample")
    monkeypatch.setattr(delegate_custody, "disposition_lock_path", lambda *_: tmp_path / "disposition.lock")
    assert mirror()["state"] == "no_changes" and [item["path"] for item in returns.waiting_for_room(inv)] == [late]
    write, failing = returns._write_return_manifest, [True]

    def row_write(folder, declared):  # the sweep's write of returned.json meets a full disk once
        if failing[0]:
            failing[0] = False
            raise OSError(errno.ENOSPC, "No space left on device")
        write(folder, declared)

    monkeypatch.setattr(returns, "_write_return_manifest", row_write)
    free[0] = 2 << 20
    assert returns.bring_waiting_home(tmp_path, row) == {"state": "local_write_failed", "returned": [], "waiting": 1,
                                                          "code": "ENOSPC"}
    assert (cap / returns.RETURNED_DIRNAME / late).read_bytes() == b"x" * 300  # here, named by no row
    del host.files[late]
    host.skip.add(late)  # the host neither holds nor names it
    assert returns.bring_waiting_home(tmp_path, row) == {"state": "returned", "returned": [], "waiting": 0}
    rows = {item["path"]: item for item in json.loads((cap / returns.RETURNED_MANIFEST).read_text())["files"]}
    assert (rows[late]["bytes"], rows[late]["sha256"]) == (300, hashlib.sha256(b"x" * 300).hexdigest())
    assert returns.unreturned(inv) == [] and returns.hold(inv) == ""
    assert (cap / returns.RETURNED_DIRNAME / late).read_bytes() == b"x" * 300
    assert [what for what, _script in host.steps].count("Reading the run's ignored outputs") == 2  # each file once


def test_a_capture_folder_yields_only_what_a_return_placed_there_never_its_scratch_or_another_captures_files(
        tmp_path, monkeypatch, holds):
    """A return lists its own capture's folder for files no record names and takes only those an earlier return placed
    there: never a ``.tmp`` a stopped placement left, the name probe's own folder or macOS's AppleDouble companion, and
    never a file of another capture beside it. A folder there that cannot be listed leaves the return a local failure
    that adopts nothing from a listing that was not whole. The host is asked nothing. Ordinary data only: two separate
    temporary folders of plain text and an inert stand-in for a listing that fails."""
    from ouroboros import platform_layer

    monkeypatch.setattr(returns, "host_step", lambda *_a, **_k: pytest.fail("the host was asked"))
    monkeypatch.setattr(platform_layer, "IS_MACOS", True)  # macOS's rules for AppleDouble companions, by name only
    probe = f"{returns._PROBES}abcd1234"
    mine, theirs = tmp_path / "capture", tmp_path / "another-capture"
    texts = {mine: {"build/report.txt": b"report\n"},
             theirs: {"build/report.txt": b"another run's report\n", "notes.txt": b"another run's notes\n"}}
    for cap, files in texts.items():
        for name, body in files.items():
            (cap / returns.RETURNED_DIRNAME / name).parent.mkdir(parents=True, exist_ok=True)
            (cap / returns.RETURNED_DIRNAME / name).write_bytes(body)
    top = mine / returns.RETURNED_DIRNAME
    (top / "build" / probe).mkdir()
    (top / "build" / ".report.txt.abcd1234.tmp").write_bytes(b"rep")  # a placement stopped before its rename
    (top / "build" / probe / "Report.txt").write_bytes(b"")  # the probe's own empty name
    (top / "build" / "._report.txt").write_bytes(b"\0\5\26\7")  # an AppleDouble companion

    def bring(cap):
        return returns.return_ignored({"connection": "this computer"}, WAY, cap / returns.RETURNED_DIRNAME, cap, [],
                                      Room(1 << 20), kept={})

    for cap, files in texts.items():  # each capture in turn: only its own files, with their own bytes
        back = bring(cap)
        assert back["state"] == "returned" and back["unreturned"] == [] and back["returned"] == [], back
        assert sorted(back["adopted"]) == back["settled"] == sorted(files)
        assert {name: row["sha256"] for name, row in back["adopted"].items()} == {
            name: hashlib.sha256(body).hexdigest() for name, body in files.items()}
    real = os.scandir

    def scandir(path):  # one folder here cannot be listed: an inert stand-in for that listing
        if pathlib.Path(path).name == "locked":
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real(path)

    (top / "locked").mkdir()
    monkeypatch.setattr(returns.os, "scandir", scandir)
    stopped = bring(mine)
    assert (stopped["state"], stopped["code"], stopped["adopted"]) == ("local_write_failed", "EACCES", {}), stopped
    assert returns.retry_for(stopped["state"], stopped["code"]) == "changed_input"


@pytest.mark.parametrize("macos", [True, False], ids=["macos", "elsewhere"])
def test_a_capture_folder_yields_a_file_named_like_its_scratch_only_by_the_row_written_before_it_took_its_place(
        tmp_path, monkeypatch, holds, macos):
    """In a capture's own folder a file under a name like this computer's scratch is taken only by the ``placing`` row
    its return wrote before it took its place, and only with those very bytes: an empty report in a folder named as
    the name probe names its own and one named as macOS names an AppleDouble companion. Beside them an actual probe's
    folder holding the same empty bytes and macOS's companion are never taken, nor is a row whose file never came (an
    intent is no receipt) or whose file holds other bytes now; each stays as it is. Elsewhere a ``._`` name is an
    ordinary one. The host is asked nothing. Ordinary data only: plain text, empty files and inert bytes."""
    from ouroboros import platform_layer

    monkeypatch.setattr(returns, "host_step", lambda *_a, **_k: pytest.fail("the host was asked"))
    monkeypatch.setattr(platform_layer, "IS_MACOS", macos)
    cap = tmp_path / "capture"
    top = cap / returns.RETURNED_DIRNAME
    reports = {".ouroboros-names-report/summary.txt": b"", "build/._summary.txt": b"summary of the build\n"}
    ordinary = {"build/report.txt": b"report\n"}  # an ordinary name beside them, found as before
    left = {f"{returns._PROBES}wxyz5678/Summary.txt": b"",  # what a stopped probe left: the same empty bytes
            "build/._notes.txt": b"\0\5\26\7\0\2\0\0",  # macOS's companion of a file there
            ".ouroboros-names-other/notes.txt": b"other notes\n"}  # its row names the bytes it was placed with
    named = {**reports, ".ouroboros-names-other/notes.txt": b"the notes it was placed with\n",
             ".ouroboros-names-gone/summary.txt": b"never came\n"}  # a row whose file never took its place
    for path, body in {**reports, **ordinary, **left}.items():
        (top / path).parent.mkdir(parents=True, exist_ok=True)
        (top / path).write_bytes(body)
    rows = [{"path": path, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()} for path, body in named.items()]
    (cap / returns.RETURNED_MANIFEST).write_text(json.dumps({"folder": None, "files": [], "placing": rows}))
    back = returns.return_ignored({"connection": "this computer"}, WAY, top, cap, [], Room(1 << 20), kept={})
    taken = {**reports, **ordinary, **({} if macos else {"build/._notes.txt": left["build/._notes.txt"]})}
    assert back["state"] == "returned" and back["unreturned"] == [] and back["returned"] == [], back
    assert sorted(back["adopted"]) == back["settled"] == sorted(taken)
    assert {path: (row["bytes"], row["sha256"]) for path, row in back["adopted"].items()} == {
        path: (len(body), hashlib.sha256(body).hexdigest()) for path, body in taken.items()}
    assert all((top / path).read_bytes() == body for path, body in {**reports, **ordinary, **left}.items())
    assert not (top / ".ouroboros-names-gone").exists()


@pytest.mark.parametrize("here", ["nothing", "its_own_bytes", "unproven_bytes", "row_unwritten"])
def test_a_name_like_scratch_the_host_still_lists_is_placed_or_taken_only_as_its_row_proves_it(
        tmp_path, monkeypatch, holds, here):
    """On macOS the host still lists ``build/._summary.txt``. With nothing of that name here, the return names it in
    ``placing`` with the bytes just written, then puts it in its place. With what an earlier return placed and named
    first, it takes those bytes as they came, though the host holds others now, and never asks for them. An entry of
    that name no row proves (an older capture's file, or macOS's own companion) is neither taken nor written over and
    the host is not asked for its file: that waits by name. A row that cannot be written leaves the file on the host:
    it is not placed, no ``.tmp`` stays, and it waits as not written here. Ordinary data only."""
    from ouroboros import platform_layer, utils

    monkeypatch.setattr(platform_layer, "IS_MACOS", True)
    name, theirs = "build/._summary.txt", b"the host's summary\n"
    host = Host(["build/"], {name: theirs})
    monkeypatch.setattr(returns, "host_step", host.step)
    cap = tmp_path / "capture"
    top, manifest = cap / returns.RETURNED_DIRNAME, cap / returns.RETURNED_MANIFEST
    mine = {"its_own_bytes": b"summary as it came\n", "unproven_bytes": b"\0\5\26\7\0\2\0\0"}.get(here)
    if mine is not None:
        (top / "build").mkdir(parents=True)
        (top / name).write_bytes(mine)
    if here == "its_own_bytes":  # the row its return wrote before it took its place
        manifest.write_text(json.dumps({"folder": None, "files": [], "placing": [
            {"path": name, "bytes": len(mine), "sha256": hashlib.sha256(mine).hexdigest()}]}))

    def full_disk(*_a, **_k):  # the row meets a full disk
        raise OSError(errno.ENOSPC, "No space left on device")

    if here == "row_unwritten":
        monkeypatch.setattr(utils, "atomic_write_json", full_disk)
    back = returns.return_ignored({"connection": "vps"}, WAY, top, cap, host.entries, Room(1 << 20), kept={})
    reads = [what for what, _script in host.steps].count("Reading the run's ignored outputs")
    if here == "nothing":
        assert back["state"] == "returned" and back["returned"] == [name] and back["adopted"] == {}, back
        assert (top / name).read_bytes() == theirs and reads == 1
        assert json.loads(manifest.read_text())["placing"] == [
            {"path": name, "bytes": len(theirs), "sha256": hashlib.sha256(theirs).hexdigest()}]
    elif here == "its_own_bytes":
        assert back["state"] == "returned" and back["returned"] == [] and list(back["adopted"]) == [name], back
        assert back["adopted"][name]["sha256"] == hashlib.sha256(mine).hexdigest() and back["unreturned"] == []
        assert reads == 0 and back["settled"] == ["build/", name]  # the folder walked whole, then the file taken
    elif here == "unproven_bytes":
        assert back["state"] == "returned" and back["returned"] == [] and back["adopted"] == {}, back
        assert back["unreturned"] == [returns.owed(name, len(theirs), returns._UNPROVEN)] and reads == 0
        assert not manifest.exists()
    else:
        assert (back["state"], back["code"], back["returned"]) == ("local_write_failed", "ENOSPC", []), back
        assert back["unreturned"] == [returns.owed(name, len(theirs), "not written here (ENOSPC)")] and reads == 1
        assert not manifest.exists() and list((top / "build").iterdir()) == []  # not placed, and no .tmp stays
    if mine is not None:
        assert (top / name).read_bytes() == mine  # never written over


@pytest.mark.parametrize("unproven", ["lstat", "listdir"])
def test_a_file_found_only_in_the_capture_that_cannot_be_proven_again_keeps_the_capture_owed(
        tmp_path, monkeypatch, holds, unproven):
    """A file the capture's own folder lists, though no record or host names it, whose metadata this computer then
    cannot read again (its ``lstat``) or whose exact name it cannot prove there (its folder's listing), is neither
    adopted nor silently dropped: the capture is not whole and stays owed with a transient retry naming that file, its
    patch unread and no receipt written, and the host is never asked for it. Once its metadata reads again it is kept
    as it came. Ordinary data only: each failure is an inert stand-in."""
    host = Host([], {})  # the host names nothing
    _top, _local, noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    cap = tmp_path / "capture"
    here = cap / returns.RETURNED_DIRNAME / "build" / "report.txt"
    here.parent.mkdir(parents=True)
    here.write_bytes(b"report\n")  # what an earlier return placed before both its records failed
    real_lstat, real_listdir, failing = os.lstat, os.listdir, [True]

    def lstat(path, *args, **kwargs):  # its metadata cannot be read again for a moment
        if failing[0] and unproven == "lstat" and pathlib.Path(path) == here:
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return real_lstat(path, *args, **kwargs)

    def listdir(path="."):  # nor its folder listed to prove its exact name
        if failing[0] and unproven == "listdir" and pathlib.Path(path) == here.parent:
            raise OSError(errno.EIO, "Input/output error", str(path))
        return real_listdir(path)

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os, "listdir", listdir)
    held = mirror()
    assert (held["state"], held["code"], held["retry"]) == ("ignored_unread", "returned_output_unproven", "transient")
    assert "build/report.txt" in held["note"] and held["returned_here"] == 0 and not noted, held
    assert "Reading the run's result" not in host.asked and not (cap / returns.RETURNED_MANIFEST).exists()
    failing[0] = False
    done = mirror()
    assert done["state"] == "no_changes" and done["returned_here"] == 1 and done["ignored_returned"] == [], done
    assert list(returns.kept_outputs(cap)["files"]) == ["build/report.txt"] and here.read_bytes() == b"report\n"
    assert "Reading the run's ignored outputs" not in host.asked  # its bytes are never asked of the host


@pytest.mark.parametrize("named", [False, True], ids=["host_names_nothing", "host_still_names_it"])
@pytest.mark.parametrize("unread", ["lstat", "listdir"])
def test_a_report_named_like_scratch_whose_metadata_is_unread_keeps_its_placing_row_and_the_capture_owed(
        tmp_path, monkeypatch, holds, unread, named):
    """A report under a name like this computer's scratch took its place in the run's capture right after its return
    named it in ``placing``, and both its later records went unwritten: that row is the one proof it came. While this
    computer cannot read that very file's metadata again (its ``lstat``) or prove its exact name there (its folder's
    listing), whether the host still names it or not, the row stays as it is and the capture is not whole: it stays
    owed with a transient retry naming the report, its patch unread, no receipt or debt written, nothing asked of the
    host or written over, however often it is asked. A row beside it whose file never came holds nothing back and
    ends with the whole return. Once that metadata reads again the report is named as it came, counted once and not
    dated, and its row ends. Ordinary data only: plain text, and each failure an inert stand-in."""
    name, body = ".ouroboros-names-report/summary.txt", b"summary of the build\n"
    host = Host([".ouroboros-names-report/"], {name: b"the host's summary\n"}) if named else Host([], {})
    _top, _local, noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    cap, inv = tmp_path / "capture", "inv-nested"
    here, digest = cap / returns.RETURNED_DIRNAME / name, hashlib.sha256(body).hexdigest()
    here.parent.mkdir(parents=True)
    here.write_bytes(body)  # placed by an earlier return right after its row
    came = os.stat(here)
    never = {"path": ".ouroboros-names-gone/summary.txt", "bytes": 5, "sha256": hashlib.sha256(b"gone\n").hexdigest()}
    (cap / returns.RETURNED_MANIFEST).write_text(json.dumps({"folder": None, "files": [], "placing": [
        {"path": name, "bytes": len(body), "sha256": digest}, never]}))
    rows = (cap / returns.RETURNED_MANIFEST).read_bytes()
    real_lstat, real_listdir, failing = os.lstat, os.listdir, [True]

    def lstat(path, *args, **kwargs):  # its metadata cannot be read again for a moment
        if failing[0] and unread == "lstat" and pathlib.Path(path) == here:
            raise OSError(errno.EIO, "Input/output error", str(path))
        return real_lstat(path, *args, **kwargs)

    def listdir(path="."):  # nor its folder listed to prove its exact name
        if failing[0] and unread == "listdir" and pathlib.Path(path) == here.parent:
            raise OSError(errno.EIO, "Input/output error", str(path))
        return real_listdir(path)

    monkeypatch.setattr(os, "lstat", lstat)
    monkeypatch.setattr(os, "listdir", listdir)
    for _attempt in ("first", "again"):
        held = mirror()
        assert (held["state"], held["code"], held["retry"]) == (
            "ignored_unread", "returned_output_unproven", "transient"), held
        assert name in held["note"] and held["returned_here"] == 0 and held["unreturned"] == [] and not noted, held
        assert (cap / returns.RETURNED_MANIFEST).read_bytes() == rows and returns.hold(inv) == ""  # its row, as it was
    assert "Reading the run's result" not in host.asked and "Reading the run's ignored outputs" not in host.asked
    failing[0] = False
    done = mirror()
    assert done["state"] == "no_changes" and done["ignored_returned"] == [] and done["unreturned"] == [], done
    assert done["returned_here"] == done["ignored_retained"] == 1 and returns.hold(inv) == ""
    manifest = json.loads((cap / returns.RETURNED_MANIFEST).read_text())
    assert [(row["path"], row["bytes"], row["sha256"]) for row in manifest["files"]] == [(name, len(body), digest)]
    assert manifest["placing"] == [] and manifest.get("outputs_at") is None  # both rows ended; no date is made
    assert returns.card_return_receipt(cap) == noted[-1] == {"state": "no_changes", "changed_files": 0,
                                                             "evidence_files": 0, "ignored": 1, "at": None}
    shown = returns.returned_outputs(cap, "delegated_runs/capture", inv)["returned_outputs"]
    assert shown["count"] == 1 and shown["files"][0]["read"] == {
        "root": "artifact_store", "path": f"delegated_runs/capture/{returns.RETURNED_DIRNAME}/{name}"}
    now = os.stat(here)
    assert here.read_bytes() == body and (now.st_ino, now.st_mtime_ns) == (came.st_ino, came.st_mtime_ns)
    assert "Reading the run's ignored outputs" not in host.asked  # its bytes are never asked of the host


@pytest.mark.parametrize("name, macos", [(".ouroboros-names-report/summary.txt", None), ("build/._summary.txt", True)],
                         ids=["probe_named_folder", "companion_name"])
def test_a_momentarily_unreadable_record_of_kept_outputs_never_ends_the_return_empty(
        tmp_path, monkeypatch, holds, name, macos):
    """An ordinary empty report under a name like this computer's scratch took its place in the run's capture right
    after its return named it in ``placing``; both its later records went unwritten, and the host no longer names it.
    The next return finds ``returned.json`` unreadable for a moment. That is no empty return: it stops before the
    patch, transient, with the record, the report's bytes and no receipt or date as they were, so no receipt written
    over it ends the one row that proves the report came. The next ordinary return names the report as it came,
    counted once and not dated, at the read path its capture block gives. Ordinary data only: an empty file and an
    inert stand-in for one failed read of that record."""
    from ouroboros import platform_layer

    if macos is not None:
        monkeypatch.setattr(platform_layer, "IS_MACOS", macos)
    host = Host([], {})  # the host names nothing: its copy of the report is gone
    _top, _local, noted, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    cap, inv, body = tmp_path / "capture", "inv-nested", b""
    here, digest = cap / returns.RETURNED_DIRNAME / name, hashlib.sha256(body).hexdigest()
    here.parent.mkdir(parents=True)
    here.write_bytes(body)  # placed by an earlier return right after its row
    came = os.stat(here)
    (cap / returns.RETURNED_MANIFEST).write_text(json.dumps({"folder": None, "files": [], "placing": [
        {"path": name, "bytes": len(body), "sha256": digest}]}))
    rows = (cap / returns.RETURNED_MANIFEST).read_bytes()
    read, failing = returns.kept_outputs, [True]

    def kept_outputs(capture_dir):  # the record cannot be read for a moment, once
        if failing[0]:
            failing[0] = False
            raise OSError(errno.EIO, "Input/output error", str(capture_dir))
        return read(capture_dir)

    monkeypatch.setattr(returns, "kept_outputs", kept_outputs)
    held = mirror()
    assert (held["state"], held["code"], held["retry"]) == (
        "ignored_unread", "returned_manifest_unreadable", "transient"), held
    assert held["unreturned"] == [] and not noted and returns.hold(inv) == ""
    assert (cap / returns.RETURNED_MANIFEST).read_bytes() == rows and here.read_bytes() == body  # row and bytes kept
    assert returns.card_return_receipt(cap) is None and "Reading the run's result" not in host.asked
    assert returns.returned_outputs(cap, "delegated_runs/capture", inv) == {}  # no capture block claims it yet
    done = mirror()
    assert done["state"] == "no_changes" and done["unreturned"] == [] and done["returned_here"] == 1, done
    manifest = json.loads((cap / returns.RETURNED_MANIFEST).read_text())
    assert [(row["path"], row["bytes"], row["sha256"]) for row in manifest["files"]] == [(name, 0, digest)]
    assert manifest["placing"] == [] and manifest.get("outputs_at") is None  # its row ended by its own; no date made
    assert returns.card_return_receipt(cap) == noted[-1] == {"state": "no_changes", "changed_files": 0,
                                                             "evidence_files": 0, "ignored": 1, "at": None}
    shown = returns.returned_outputs(cap, "delegated_runs/capture", inv)["returned_outputs"]
    assert shown["count"] == 1 and shown["files"][0]["read"] == {
        "root": "artifact_store", "path": f"delegated_runs/capture/{returns.RETURNED_DIRNAME}/{name}"}
    now = os.stat(here)
    assert here.read_bytes() == body and (now.st_ino, now.st_mtime_ns) == (came.st_ino, came.st_mtime_ns)
    assert "Reading the run's ignored outputs" not in host.asked


@pytest.mark.parametrize("lost_first_receipt", [False, True])
def test_mixed_delivery_replay_never_dates_the_existing_evidence_again(tmp_path, monkeypatch, holds,
                                                                   lost_first_receipt):
    from ouroboros import remote_engines

    name, evidence = "build/report.txt", ".review-evidence/check.md"
    host = Host(["build/", ".review-evidence/"], {name: b"report"})
    _top, local, _notes, mirror = _mirror_stage(tmp_path, monkeypatch, host, nested=False)
    cap, clock = tmp_path / "capture", [100.0]
    monkeypatch.setattr(returns, "time", SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(remote_engines, "run_ssh", _answer([(evidence, "f", b"checked")]))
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
