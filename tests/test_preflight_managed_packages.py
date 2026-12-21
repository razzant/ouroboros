"""The gate's copy of the installed distributions the runtime lock names (ouroboros/preflight_packages.py).

What these runs lay, and which interpreter reads a user site, is told in tests/_managed_packages.py.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

from ouroboros import platform_layer, preflight_packages as packages, preflight_receipts as receipts
from ouroboros import preflight_runner as pr, test_environment
from ouroboros.commit_admission import capture_preflight_test_subject, preflight_test_proof_matches
from tests import _managed_packages as layers, _preflight_gate as gate
from tests._managed_packages import (
    EXTRA, FACT, INERT, LOCAL, NAME, NEEDS, OTHER, PYWIN32_ARCHIVES, READ, RELEASED_BOOTSTRAP, RELEASED_PTH, REPO,
    WIN32_LIB, _copied, _declared, _digest, _dist, _gate, _lay, _link, _locked_repo, _outer, _reading_a_copy, _record,
    _rewrite, _snapshot,
)
from tests._preflight_gate import _ctx, _git, _receipt_files

# The fixtures these tests take, from their shared owners.
gate_env, receipt_python = gate.gate_env, gate.receipt_python
install, launches, made_ready = layers.install, layers.launches, layers.made_ready
site_python, stubbed_passes = layers.site_python, layers.stubbed_passes


@pytest.mark.parametrize("case", ["no_root", "another_root", "no_pin", "relative_pin", "same_suffix_elsewhere",
                                  "not_a_managed_interpreter", "nothing_installed"])
def test_only_the_callers_own_install_has_a_layer_and_no_other_environment_starts_a_process(
        tmp_path, monkeypatch, install, case):
    elsewhere = tmp_path / "elsewhere" / "state" / "python-userbase"
    elsewhere.mkdir(parents=True)
    root = {"no_root": None, "another_root": tmp_path / "elsewhere"}.get(case, install.data)
    if case in ("no_pin", "relative_pin", "same_suffix_elsewhere"):
        pins = {"no_pin": "", "relative_pin": "state/python-userbase", "same_suffix_elsewhere": str(elsewhere)}
        monkeypatch.setenv("PYTHONUSERBASE", pins[case])
    elif case == "not_a_managed_interpreter":
        monkeypatch.setattr(platform_layer, "pip_install_target_args", lambda _python: [])
    elif case == "nothing_installed":
        shutil.rmtree(install.base)
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: pytest.fail("a process ran"))
    assert packages.installed_layer(install.python, root) is None
    assert packages.installed_identity(install.python, root, tmp_path) == ""
    ctx = _ctx(tmp_path, root) if root else None  # a gate call without a caller names no root
    assert packages.prepare(install.python, tmp_path, ctx, {"path": tmp_path}, tmp_path) == ({}, "")
    assert packages.user_base(tmp_path) == _outer() and packages.intact(tmp_path, {})


def test_another_spelling_of_the_data_root_names_the_same_install(tmp_path, monkeypatch, install):
    _link(tmp_path / "alias", install.data)
    monkeypatch.setenv("PYTHONUSERBASE", str(tmp_path / "alias" / "state" / "python-userbase"))
    for root in (tmp_path / "alias", install.data):
        assert packages.installed_layer(install.python, root)[:2] == (install.folder, install.base)


def test_the_lock_is_read_by_packaging_with_every_marker_value_of_the_selected_interpreter(install):
    """``packaging`` reads the runtime lock in this process; the marker values it is given are all the ones it would
    read of the selected interpreter itself, in which nothing need be installed, so none is this process's own."""
    standard = subprocess.run([install.python, "-I", "-B", "-c", "import json; from packaging.markers import "
                               "default_environment; print(json.dumps(default_environment()))"],
                              capture_output=True, text=True, check=True, timeout=60)
    environment = packages.installed_layer(install.python, install.data).environment
    assert environment == json.loads(standard.stdout)
    elsewhere = {**environment, "sys_platform": "win32", "python_version": "3.12", "python_full_version": "3.12.7"}
    lock = ("Layer_B[extra]==2.0 ; sys_platform == 'win32' and python_version >= '3.11'\n# a comment\n"
            "layer==1 ; platform_version ~= '1'\nlayer-c==1 ; (\nlayer-d>=1\nlayer-e==1,<2\n")
    assert packages._pins(lock, elsewhere) == {"layer-b": "2.0"}
    assert packages._pins(lock, {**elsewhere, "python_version": "3.10"}) == {}


def test_the_identity_is_the_lock_and_the_content_and_not_a_size_a_time_or_a_place(tmp_path, install):
    repo, layer = _locked_repo(tmp_path), packages.installed_layer(install.python, install.data)
    here, files = packages.choose(layer, repo)
    assert files == install.files and here["files"] == len(files) and here["lock"] == _git(
        repo, "rev-parse", f"HEAD:{packages.LOCK}") == here["identity"].partition(":")[0]
    assert (here["exposed"], here["startup"], here["excluded"], here["target"]) == ([".", "layer_extra"], [], {}, {})
    there = layer._replace(folder=tmp_path.resolve() / "another place")
    shutil.copytree(layer.folder, there.folder)
    os.utime(there.folder / READ["fact"], (1, 1))
    assert packages.choose(there, repo)[0] == here
    _rewrite(there.folder / READ["data"], b"data", b"DATA")
    other = packages.choose(there, repo)[0]
    assert other == {**here, "identity": other["identity"]} and other["identity"] != here["identity"]
    assert other["identity"].startswith(here["lock"] + ":")


def test_only_a_lock_git_shows_absent_selects_nothing_and_one_it_cannot_read_gives_no_verdict(tmp_path, monkeypatch):
    """The lock a run selects by (``_locked``), named as ``RunPackages`` names it (``<baseline>:<path>``), as HEAD's or
    as the blob a proof held: its pins wherever Git reads it; nothing, so the bundle alone, only where Git read the
    baseline's tree without that entry, or for the absence a proof's run recorded (""), never read again. A baseline
    Git cannot resolve, or a held blob it no longer has, raises, so where a result would be accepted it is the existing
    block (``drift``), not a green over the bundle alone."""
    repo = _locked_repo(tmp_path)  # the tiny suite, then the lock, then an empty commit
    blob = _git(repo, "rev-parse", f"HEAD:{packages.LOCK}")
    pins = packages._pins((repo / packages.LOCK).read_text(encoding="utf-8"), {})
    assert pins and _git(repo, "ls-tree", "HEAD~2", "--", packages.LOCK) == ""
    for named in (None, f"HEAD~1:{packages.LOCK}", blob):
        assert packages._locked(repo, named, {}) == (blob, pins)
    assert packages._locked(repo, f"HEAD~2:{packages.LOCK}", {}) == ("", {})
    gone = "1" * len(blob)
    for unreadable in (f"HEAD~3:{packages.LOCK}", f"{gone}:{packages.LOCK}", gone):
        with pytest.raises(RuntimeError, match="could not read the runtime lock"):
            packages._locked(repo, unreadable, {})
    site = tmp_path.resolve() / "site"  # an installed layer that holds nothing: only the lock's reading differs
    site.mkdir()
    monkeypatch.setattr(packages, "installed_layer", lambda *_args: packages.Layer(site, site, frozenset(), {}))
    held = {"lock": blob, "identity": f"{blob}:"}
    assert packages.drift("python", tmp_path, held, tmp_path, repo) == ("", held["identity"])
    reason, now = packages.drift("python", tmp_path, {"lock": gone, "identity": f"{gone}:"}, tmp_path, repo)
    assert now == "" and reason.startswith("the installed packages could not be read again (RuntimeError: Git could")
    monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: pytest.fail("a process ran"))
    assert packages._locked(repo, "", {}) == ("", {})
    assert packages.drift("python", tmp_path, {"lock": "", "identity": ":"}, tmp_path, repo) == ("", ":")


UNPINNED = "not pinned for this interpreter by the lock this run selects by"
LINKED = "the managed packages folder is reached through a link"
OUTSIDE, CODE = "other.pth line 1 names a path outside the packages", "other.pth line 1 runs code at startup"
SOURCE = "pywin32.pth line 7 runs code at startup: pywin32_bootstrap there is not pywin32 312's own, sole source"
FOLDER = "pywin32.pth line 7 runs code at startup: pywin32_system32 there is code, not pywin32 312's plain folder"
LEFT_OUT = {  # case -> (the reason in the run's record, the one name under it, that distribution's inert files)
    "local": (UNPINNED, LOCAL, {"layer_local.py": INERT}),
    "another_platform": (UNPINNED, "ouroboros-layer-elsewhere", {"layer_local.py": INERT}),
    "twice": ("installed more than once", OTHER, {"layer_other.py": INERT}),
    "undescribed": ("its METADATA and RECORD do not describe it", OTHER, {"layer_other.py": INERT}),
    "link": ("linked is a link, a special file, unreadable or spelled otherwise on disk", OTHER, {"other.py": INERT}),
    "outside": (OUTSIDE, OTHER, {"other.pth": "../outside\n"}),
    "editable": (OUTSIDE, OTHER, {"other.pth": "/ouroboros-checkout\n"}),  # a pinned name, installed from a checkout
    "code": (CODE, OTHER, {"other.pth": "import \n"}),
    "unknown_import": (CODE, OTHER, {"other.pth": "import ouroboros_layer_absent\n"}),
    "rewritten_declaration": ("other.pth line 7 runs code at startup", OTHER,
                              {"other.pth": RELEASED_PTH.replace(b"\r\n", b"\n")}),  # other line endings
    "file": ("other.pth line 1 names a file, not a folder", OTHER, {"other.pth": f"{FACT}.py\n"}),
    "text": ("other.pth is not ASCII text, which alone every locale reads alike", OTHER, {"other.pth": b"\xff\xfe\n"}),
    "separator": ("other.pth ends a line where only some Pythons do", OTHER, {"other.pth": b"layer_other\x0clater\n",
                                                                            "layer_other/note.txt": "a folder\n"}),
    "startup": ("sitecustomize is a module Python imports at startup", OTHER, {"sitecustomize/note.txt": "a folder\n"}),
    "other_bootstrap": (SOURCE, "pywin32", _declared(INERT)),
    "missing_bootstrap": (SOURCE, "pywin32", _declared(b"")),
    "shadowed_bootstrap": (SOURCE, "pywin32", {**_declared(), "pywin32_bootstrap.py": INERT}),
    "late_bootstrap": (SOURCE, "pywin32", {  # the release's module, in a folder added after the line that imports it
        **_declared(b""), "zz.pth": "late\n", "late/pywin32_bootstrap.py": RELEASED_BOOTSTRAP}),
    "code_folder": (FOLDER, "pywin32", {**_declared(), "pywin32_system32/__init__.py": INERT}),
    "module_folder": (FOLDER, "pywin32", {**_declared(), "pywin32_system32.py": INERT}),
    "orphan": ("no RECORD names it", "orphan.pth", {}),
    "linked_folder": (LINKED, ".", {}),
    "linked_user_base": (LINKED, ".", {}),
}


@pytest.mark.parametrize("case", LEFT_OUT)
def test_what_a_run_does_not_copy_is_named_with_its_reason_and_stops_nothing(tmp_path, install, launches, case):
    """An addition of the owner's, a file nobody explains, a pinned distribution whose startup is not plain data: each
    is out whole, the record says why, and the run tests exactly what it would test without it."""
    repo, (reason, what, files), outside = _locked_repo(tmp_path), LEFT_OUT[case], tmp_path / "outside"
    without, linked = packages.installed_identity(install.python, install.data, repo), reason == LINKED
    if files:
        _dist(install.folder, what, "312" if what == "pywin32" else "1.0", files)
    info = install.folder / "ouroboros_layer_other-1.0.dist-info"
    outside.mkdir()
    if case == "twice":
        _dist(install.folder, what, "0.9", files)
    elif case == "undescribed":
        (info / "METADATA").write_text("Metadata-Version: 2.1\nName: something-else\nVersion: 1.0\n", encoding="utf-8")
    elif case == "link":
        _link(install.folder / "linked", outside)
        (info / "RECORD").write_text((info / "RECORD").read_text(encoding="utf-8") + "linked,,\n", encoding="utf-8")
    elif case == "orphan":
        (install.folder / "orphan.pth").write_text("../outside\n", encoding="utf-8")
    elif linked:  # the packages themselves stand outside the data root
        moved = {"linked_folder": install.folder, "linked_user_base": install.base}[case]
        moved.rename(outside / "packages")
        _link(moved, outside / "packages")
    root, before, evidence = (tmp_path / "root").resolve(), _snapshot(install.base), {"path": tmp_path}
    root.mkdir()
    launches.clear()
    facts, diagnosis = packages.prepare(install.python, root, _ctx(tmp_path, install.data), evidence, repo)
    assert diagnosis == "" and evidence == {"path": tmp_path} and facts["excluded"] == {reason: [what]}
    assert facts["identity"] == (f"{facts['lock']}:" if linked else without) and facts["startup"] == []
    assert facts["distributions"] == ({} if linked else {NAME: {"installed": "1.2", "pinned": "1.2"}})
    assert list(root.iterdir()) == [] if linked else _copied(root, install) == install.files
    # The only interpreter started is the isolated one naming its user site: none read the packages.
    python = [argv for argv, _base in launches if argv[0] == install.python]
    assert python and all("-I" in argv for argv in python) and _reading_a_copy(launches) == []
    assert _snapshot(install.base) == before
    packages.forget(root)


def test_a_pth_rewritten_after_it_was_judged_is_judged_again_on_the_copy_and_no_process_reads_it(
        tmp_path, monkeypatch, install):
    """What runs is the copy, so its .pth lines are judged again there: another safe, path-only spelling laid between
    the judgement and the hash that names the copy is not taken for the one judged, and the copy is nobody's base."""
    repo, root, evidence = _locked_repo(tmp_path), (tmp_path / "root").resolve(), {"path": tmp_path}
    root.mkdir()
    content, pth = packages._content, install.folder / f"{FACT}.pth"

    def swapped(folder, paths):
        if pathlib.Path(folder) == install.folder:  # the hash of what was just judged
            pth.write_text("# the folder beside this file is no longer named\n", encoding="utf-8")
        return content(folder, paths)

    monkeypatch.setattr(packages, "_content", swapped)
    facts, diagnosis = packages.prepare(install.python, root, _ctx(tmp_path, install.data), evidence, repo)
    assert facts == {} and "PREFLIGHT_MANAGED_PACKAGES" in diagnosis
    assert ".pth lines are not the ones judged" in diagnosis and evidence["block_cause"] == "managed_packages"
    assert packages.user_base(root) == _outer()


def test_a_version_rewritten_after_it_was_read_is_read_again_on_the_copy_and_described_by_no_run(
        tmp_path, monkeypatch, install):
    """The copy's own METADATA decides what a run names: another ``Version`` laid, same size and time, between the
    choice's reading and the hash that names the copy is not reported as the version read, and the copy is nobody's
    base."""
    repo, root, evidence = _locked_repo(tmp_path), (tmp_path / "root").resolve(), {"path": tmp_path}
    root.mkdir()
    content, metadata = packages._content, install.folder / "ouroboros_layer_fact-1.2.dist-info" / "METADATA"

    def rewritten(folder, paths):
        if pathlib.Path(folder) == install.folder:  # the first hash, after the inventory was read
            _rewrite(metadata, b"Version: 1.2", b"Version: 1.3")
        return content(folder, paths)

    monkeypatch.setattr(packages, "_content", rewritten)
    facts, diagnosis = packages.prepare(install.python, root, _ctx(tmp_path, install.data), evidence, repo)
    assert facts == {} and "PREFLIGHT_MANAGED_PACKAGES" in diagnosis and evidence["block_cause"] == "managed_packages"
    assert "METADATA or RECORD is not the one its choice read" in diagnosis and packages.user_base(root) == _outer()


def test_a_pth_line_is_judged_by_the_selected_files_and_not_by_what_else_stands_in_the_folder(tmp_path, install):
    """A line naming the folder of a distribution left out names nothing in the copy, which holds the selected files
    alone, so ``site`` skips it there; it keeps no pinned distribution out."""
    repo = _locked_repo(tmp_path)
    _dist(install.folder, LOCAL, "1.0", {"layer_local/note.txt": "not pinned\n"})
    _dist(install.folder, OTHER, "1.0", {"other.pth": "layer_local\nlayer_extra\n"})
    facts, files = packages.choose(packages.installed_layer(install.python, install.data), repo)
    assert facts["excluded"] == {UNPINNED: [LOCAL]} and set(facts["distributions"]) == {NAME, OTHER}
    assert facts["exposed"] == [".", "layer_extra"] and "other.pth" in files


def test_a_distribution_is_copied_as_the_plain_files_its_record_names_inside_the_folder(tmp_path, install):
    """A RECORD is a map: what it names elsewhere (a console script) stays out and is named, bytecode caches need not exist,
    and what stands beside its files unnamed is nobody's."""
    repo, folder = _locked_repo(tmp_path), install.folder
    files = _dist(folder, OTHER, "1.0", {"layer_other/__init__.py": INERT, "layer_other/data/note.txt": "its own\n"})
    with open(folder / "ouroboros_layer_other-1.0.dist-info" / "RECORD", "a", encoding="utf-8") as record:
        record.write("../../../bin/other,,\n/layer/other,,\nlayer_other/__pycache__/a.pyc,,\n")
    (folder / "layer_other" / "beside.py").write_bytes(INERT)
    (folder / "stray" / "deeper").mkdir(parents=True)
    (folder / "stray" / "deeper" / "note.txt").write_text("whose?\n", encoding="utf-8")
    facts, chosen = packages.choose(packages.installed_layer(install.python, install.data), repo)
    assert chosen == sorted([*install.files, *files]) and set(facts["distributions"]) == {NAME, OTHER}
    assert facts["excluded"] == {"no RECORD names it": ["layer_other/beside.py", "stray"],
                                 "no plain path inside the packages folder": ["../../../bin/other", "/layer/other"]}


@pytest.mark.parametrize("field", ["METADATA", "RECORD"])
def test_inventory_checks_both_metadata_file_types_before_opening(tmp_path, monkeypatch, field):
    _dist(tmp_path, OTHER, "1.0", {"other.py": INERT})
    info = tmp_path / "ouroboros_layer_other-1.0.dist-info"
    (info / field).unlink()
    (info / field).mkdir()
    entries = dict(packages._walk(tmp_path))
    monkeypatch.setattr(pathlib.Path, "read_text", lambda *_a, **_k: pytest.fail("opened metadata"))
    monkeypatch.setattr(pathlib.Path, "open", lambda *_a, **_k: pytest.fail("opened RECORD"))
    found, _named = packages._installed(tmp_path, entries)
    assert found[OTHER] == [("", [], [], "its METADATA and RECORD are not both plain files")]


@pytest.mark.parametrize("case, reason", [
    ("missing", "other.py is missing from the in-site file inventory"),
    ("editable", "installed in editable mode"),
    ("absolute", "other.pth line 1 names an anchored path that would not move with the copy"),
    ("wrong_owner", "pywin32.pth line 7 runs code at startup: its declaration is not owned by pywin32 312"),
    ("wrong_version", "pywin32.pth line 7 runs code at startup: its declaration is not owned by pywin32 312"),
    ("direct_wheel", ""),
])
def test_portable_payload_is_selected_as_one_distribution(tmp_path, monkeypatch, case, reason):
    keep = _dist(tmp_path, NAME, "1.2", {"keep.py": INERT})
    files, name, version = {"other.py": INERT}, OTHER, "1.0"
    info = "ouroboros_layer_other-1.0.dist-info/direct_url.json"
    if case == "absolute":
        files.update({"other.pth": str(tmp_path.resolve() / "extra") + "\n", "extra/data.txt": "data"})
    elif case == "editable":
        files[info] = json.dumps({"url": tmp_path.as_uri(), "dir_info": {"editable": True}})
    elif case == "direct_wheel":
        files[info] = json.dumps({"url": (tmp_path / "ordinary.whl").as_uri(), "archive_info": {}})
    elif case in ("wrong_owner", "wrong_version"):
        files = _declared()
        if case == "wrong_version":
            name, version = "pywin32", "311"
    added = _dist(tmp_path, name, version, files)
    if case == "missing":
        (tmp_path / "other.py").unlink()
    monkeypatch.setattr(packages, "_locked", lambda *_a: ("lock", {NAME: "1.2", OTHER: "1.0", "pywin32": "312"}))
    folder = tmp_path.resolve()
    facts, selected = packages.choose(packages.Layer(folder, folder, frozenset(), {}), tmp_path)
    assert facts["excluded"] == ({reason: [name]} if reason else {})
    assert selected == sorted(keep if reason else [*keep, *added])
    assert facts["startup"] == []


def test_the_released_pywin32_declaration_is_read_as_data_and_vouches_for_its_own_two_files(
        tmp_path, install, launches):
    """The bytes pywin32 312 published, laid as its wheel lays them (here without its DLLs or extension modules), are
    data the copy may hold: the run's facts name that one declaration and nothing else of the layer, and no process
    ran it. A folder with a name of Python's own library is data too: that library comes before the user site."""
    files = _dist(install.folder, "pywin32", "312", {**_declared(), "json/note.txt": "data\n"})
    repo, root = _locked_repo(tmp_path), (tmp_path / "root").resolve()
    root.mkdir()
    facts, diagnosis = packages.prepare(install.python, root, _ctx(tmp_path, install.data), {"path": tmp_path}, repo)
    assert diagnosis == "" and facts["startup"] == [["pywin32.pth", "pywin32 312"]] and facts["excluded"] == {}
    assert facts["exposed"] == [".", "layer_extra", "win32", WIN32_LIB]
    assert facts["distributions"]["pywin32"] == {"installed": "312", "pinned": "312"}
    assert _copied(root, install) == sorted([*install.files, *files]) and _reading_a_copy(launches) == []
    packages.forget(root)


def test_a_module_the_bundles_startup_imports_is_left_out_unless_a_released_declaration_imported_it_first(
        tmp_path, install):
    """What the interpreter's own startup imports from its bundle (a ``.pth`` there runs code) would, read in the copy
    first, run at startup: its distribution stays out, unless it is a released declaration's own module or plain folder,
    which the copy's ``.pth`` imports before the bundle's line asks for it. The names come from the interpreter itself,
    isolated."""
    repo, layer = _locked_repo(tmp_path), packages.installed_layer(install.python, install.data)
    assert not layer.imported & (set(sys.stdlib_module_names) | set(sys.builtin_module_names))
    facts, files = packages.choose(layer._replace(imported=frozenset({FACT})), repo)
    assert files == [] and facts["excluded"] == {f"{FACT}.py is a module Python imports at startup": [NAME]}
    _dist(install.folder, "pywin32", "312", _declared())
    facts, _files = packages.choose(layer._replace(imported=frozenset({"pywin32_bootstrap", "pywin32_system32"})), repo)
    assert facts["startup"] == [["pywin32.pth", "pywin32 312"]] and facts["excluded"] == {}


def test_the_released_row_is_pywin32_312_as_the_lock_pins_it():
    """The one row of ``_RELEASED`` is pywin32 312 as uv.lock pins it, read from the archives the lock names, and its
    files are the bytes laid in these tests: a lock that moves pywin32 fails here before a run leaves its files out."""
    lock = (REPO / "uv.lock").read_text(encoding="utf-8")
    [(version, entry)] = re.findall(r'\n\[\[package\]\]\nname = "pywin32"\nversion = "([^"]+)"\n(.*?)\n\n', lock, re.S)
    assert version == "312" and all(f'hash = "sha256:{archive}"' in entry for archive in PYWIN32_ARCHIVES.values())
    assert packages._RELEASED == {hashlib.sha256(RELEASED_PTH).hexdigest(): (
        "pywin32", "312", "pywin32.pth", "pywin32_bootstrap",
        hashlib.sha256(RELEASED_BOOTSTRAP).hexdigest(), ("pywin32_system32",))}


def test_one_copy_is_one_user_base_in_memory_and_the_plugin_check_really_imports_from_it(
        tmp_path, monkeypatch, install, site_python):
    repo, root, before = _locked_repo(tmp_path), (tmp_path / "root").resolve(), _snapshot(install.base)
    root.mkdir()

    def check(module, minimum):
        monkeypatch.setattr(pr, "_REQUIRED_PREFLIGHT_PLUGINS", ((module, NAME, minimum),))
        return pr._verify_preflight_plugins(site_python, root)

    assert "is not importable" in check(FACT, (1, 2))[0]  # before the copy the passes hold the bundle alone
    facts, diagnosis = packages.prepare(site_python, root, _ctx(tmp_path, install.data), {"path": tmp_path}, repo)
    copy = root / packages.DIRECTORY / install.folder.relative_to(install.base)
    assert diagnosis == "" and facts["identity"] == packages.installed_identity(site_python, install.data, repo)
    assert json.loads((tmp_path / "managed_packages.json").read_text(encoding="utf-8")) == facts
    assert facts["copy"] == copy.relative_to(root).as_posix() and _copied(root, install) == install.files
    assert all(_digest(copy / path) == _digest(install.folder / path) for path in install.files)
    base = str(root / packages.DIRECTORY)
    assert packages.user_base(root) == base and [path.name for path in root.iterdir()] == [packages.DIRECTORY]
    env = pr._preflight_env(root, root / "repo", create=False)
    assert (env["PYTHONUSERBASE"], env["PYTHONNOUSERSITE"], env["PYTHONPATH"]) == (base, "", str(pr.probe_dir(root)))

    assert check(FACT, (1, 2)) == check(EXTRA, (0,)) == []
    assert "older than the required 1.3" in check(FACT, (1, 3))[0]
    [problem] = check(NEEDS, (0,))  # found in the same site, but its own ordinary import fails
    assert "is not importable" in problem and "No module named 'ouroboros_layer_absent'" in problem

    (copy / f"{FACT}.pth").write_text("# no folder\n", encoding="utf-8")  # other data in the copy: the same base
    assert packages.user_base(root) == base and not packages.intact(root, facts)
    packages.forget(root)
    env = pr._preflight_env(root, root / "repo", create=False)
    assert packages.user_base(root) == _outer() and env["PYTHONNOUSERSITE"] == ("" if _outer() else "1")
    assert _snapshot(install.base) == before


def test_a_gate_takes_no_user_base_from_its_environment(tmp_path, monkeypatch):
    """Only a copy this run prepared, or one this process really reads, gives a run its base: a value in the
    environment, even one shaped like a gate's copy in an owner's root, gives none."""
    inherited = tmp_path.resolve() / packages.DIRECTORY
    inherited.mkdir()
    (tmp_path / test_environment.EVIDENCE_POINTER).write_text("evidence\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONUSERBASE", str(inherited))
    monkeypatch.setenv("PYTHONNOUSERSITE", "")
    assert packages.prepare(sys.executable, tmp_path, None, {"path": tmp_path}, REPO) == ({}, "")
    env, outer = pr._preflight_env(tmp_path / "root", tmp_path / "repo", create=False), _outer()
    assert packages.user_base(tmp_path) == outer != str(inherited) != env["PYTHONUSERBASE"]
    assert env["PYTHONNOUSERSITE"] == ("" if outer else "1")


def test_a_record_that_cannot_be_written_is_noted_and_is_no_block(tmp_path, monkeypatch, install):
    """The facts' file is a diagnostic: losing it gives the run its copy all the same, unlike a change of the copy or of
    the installed packages during the passes, which leaves the run without a verdict (below)."""
    def unwritable(*_args):
        raise OSError("the evidence folder is read-only")

    monkeypatch.setattr(packages, "write_record", unwritable)
    repo, root, evidence = _locked_repo(tmp_path), (tmp_path / "root").resolve(), {"path": tmp_path}
    root.mkdir()
    facts, diagnosis = packages.prepare(install.python, root, _ctx(tmp_path, install.data), evidence, repo)
    assert diagnosis == "" and packages.user_base(root) == str(root / packages.DIRECTORY)
    assert packages.intact(root, facts)
    assert evidence["evidence_errors"] == ["managed_packages.json was not written: the evidence folder is read-only"]
    assert "block_cause" not in evidence and not (tmp_path / "managed_packages.json").exists()
    packages.forget(root)


def test_a_subject_binds_the_tested_content_installed_under_its_callers_root(tmp_path, monkeypatch, install):
    repo = _locked_repo(tmp_path)
    ctx = _ctx(repo, install.data)
    ctx._preflight_test_proof = tested = capture_preflight_test_subject(repo, data_root=install.data)
    assert tested.workload[-1] == ("managed_packages", packages.installed_identity(install.python, install.data, repo))
    assert preflight_test_proof_matches(ctx, repo)
    plain = capture_preflight_test_subject(repo)  # a caller that names no root has none, as every dev and CI run
    assert plain.workload == tested.workload[:-1] and not tested.covers(plain)
    _dist(install.folder, LOCAL, "0.1", {"layer_local.py": INERT, "layer_local.pth": "../outside\n"})
    assert preflight_test_proof_matches(ctx, repo)  # what no run tests binds nothing
    _rewrite(install.folder / READ["data"], b"data", b"DATA")
    assert not preflight_test_proof_matches(ctx, repo)
    monkeypatch.setattr(packages, "_LAYOUT_SOURCE", "raise SystemExit(3)")  # the interpreter names no user site
    assert capture_preflight_test_subject(repo, data_root=install.data) is None
    # The exhibit's byte relation reads Git alone; only the comparison with a proof needs the packages.
    bytes_only = {"head": tested.head, "tree": tested.tree, "index_tree": tested.index_tree}
    assert receipts._live_relation(ctx, bytes_only)["relation"] == "same_bytes"
    assert receipts._live_relation(ctx, bytes_only, tested)["relation"] == "unknown"


def test_a_run_that_changed_its_own_copy_keeps_its_base_and_gives_no_verdict(tmp_path, monkeypatch, install,
                                                                             stubbed_passes):
    started, site = [], install.folder.relative_to(install.base)

    def changing(_python, worktree, temp_root, *_rest):
        started.append((temp_root, pr._preflight_env(temp_root, worktree)["PYTHONUSERBASE"]))
        pathlib.Path(packages.user_base(temp_root), site, f"{FACT}.pth").write_text("# no folder\n", encoding="utf-8")
        return 0, "green", ""

    monkeypatch.setattr(pr, "_execute_pytest_pass", changing)
    receipts.capture_executing_source_baseline()
    repo, before = _locked_repo(tmp_path), _snapshot(install.base)
    ctx = _ctx(repo, install.data)
    verdict = pr.run_hermetic_pytest(repo, ctx=ctx)
    assert verdict and "PREFLIGHT_MANAGED_PACKAGES" in verdict and "copy of the packages changed" in verdict
    assert not ctx._preflight_tests_passed and ctx._preflight_test_proof is None and _receipt_files(install.data) == []
    [(root, base)] = set(started)  # the second pass was started with the base verified before the first
    assert len(started) == 2 and pathlib.Path(base) == pathlib.Path(root).resolve() / packages.DIRECTORY
    assert packages.user_base(root) == _outer() and _snapshot(install.base) == before


@pytest.mark.parametrize("case, reason", [("changed", "installed packages changed"),
                                          ("appeared", "packages were installed"),
                                          ("disappeared", "installed packages disappeared"),
                                          ("an addition", "")])
def test_only_a_change_of_the_tested_packages_during_the_passes_leaves_a_full_run_without_a_verdict(
        tmp_path, monkeypatch, install, stubbed_passes, case, reason):
    """What a mandatory gate (a managed merge's post-commit run) reads as the answer: a full run over packages that
    are no longer the installed ones is a block, never a green without proof. An addition no lock names, laid or changed
    meanwhile, is none of them."""
    if case == "appeared":
        shutil.rmtree(install.folder)

    def installing(*_args):
        stubbed_passes.append(_args)
        if len(stubbed_passes) == 1:
            {"changed": lambda: _rewrite(install.folder / READ["data"], b"data", b"DATA"),
             "appeared": lambda: _lay(install.folder),
             "disappeared": lambda: shutil.rmtree(install.folder),
             "an addition": lambda: _dist(install.folder, LOCAL, "0.1", {"layer_local.pth": "../outside\n"})}[case]()
        return 0, "green", ""

    monkeypatch.setattr(pr, "_execute_pytest_pass", installing)
    receipts.capture_executing_source_baseline()
    repo = _locked_repo(tmp_path)
    ctx = _ctx(repo, install.data)
    verdict = pr.run_hermetic_pytest(repo, ctx=ctx)
    assert len(stubbed_passes) == 2  # both passes ran: the result exists, it may just describe other packages
    if not reason:
        assert verdict is None and ctx._preflight_test_proof and len(_receipt_files(install.data)) == 1
        return
    assert verdict and "PREFLIGHT_MANAGED_PACKAGES" in verdict and reason in verdict
    assert not ctx._preflight_tests_passed and ctx._preflight_test_proof is None and _receipt_files(install.data) == []
    monkeypatch.setattr(pr, "_execute_pytest_pass", lambda *args: stubbed_passes.append(args) or (0, "green", ""))
    assert _gate(repo, ctx)["execution"] == "executed"  # once the install settled, the next run is an ordinary one


def test_other_bytes_run_again_for_both_carriers_and_a_held_proof_makes_no_copy(tmp_path, install, stubbed_passes,
                                                                                made_ready):
    """Unchanged packages are reused from the process, which starts no lane and so makes no copy and no plugin check,
    and from the durable receipt, whose installation is probed as the passes would read it; other bytes under one
    version, size and time are reused by neither."""
    receipts.capture_executing_source_baseline()
    repo = _locked_repo(tmp_path)
    ctx = _ctx(repo, install.data)

    first = _gate(repo, ctx)
    first_path = ctx._preflight_test_evidence
    original = _record(ctx, "managed_packages.json")
    assert first["execution"] == "executed" and original["excluded"] == {}
    _dist(install.folder, LOCAL, "1.0", {"local_data.txt": "not in the lock"})
    reuse = _gate(repo, ctx)
    assert reuse["execution"] == "process_proof" and reuse["reused_from"] == first_path and len(made_ready) == 1
    assert not pathlib.Path(ctx._preflight_test_evidence, "managed_packages.json").exists()
    # Remove the extra before running the existing before/after comparison.
    (install.folder / "local_data.txt").unlink()
    shutil.rmtree(install.folder / "ouroboros_layer_local-1.0.dist-info")
    assert _gate(repo, _ctx(repo, install.data, "task-b"))["execution"] == "receipt"
    assert len(made_ready) == 2

    def rounds(other_task):
        made_ready.clear()
        callers = (ctx, ctx, _ctx(repo, install.data, other_task))
        return [(_gate(repo, caller)["execution"], len(made_ready)) for caller in callers]

    _rewrite(install.folder / READ["data"], b"data", b"DATA")
    assert rounds("task-c") == [("executed", 1), ("process_proof", 1), ("receipt", 2)]
    assert len(_receipt_files(install.data)) == 2 and len(stubbed_passes) == 4


@pytest.mark.parametrize("change", ["version", "data"])
def test_packages_changed_while_the_candidate_is_assembled_are_reused_by_neither_carrier(
        tmp_path, monkeypatch, install, stubbed_passes, made_ready, change):
    """Both carriers bind packages read before the checkout is assembled; each is accepted only once what is installed
    then is read again. Another version or other data meanwhile: the process proof's run makes its copy and runs, and a
    receipt is no verdict."""
    receipts.capture_executing_source_baseline()
    repo, assemble, changes = _locked_repo(tmp_path), pr._assemble_live_source, []
    ctx = _ctx(repo, install.data)
    assert _gate(repo, ctx)["execution"] == "executed" and len(_receipt_files(install.data)) == 1
    first = ctx._preflight_test_proof

    def changing(live, worktree, evidence):
        changes.append(change)
        {"version": lambda: _lay(install.folder, version="1.3"),
         "data": lambda: _rewrite(install.folder / READ["data"], b"data", b"DATA")}[change]()
        return assemble(live, worktree, evidence)

    def restore():
        {"version": lambda: _lay(install.folder),
         "data": lambda: _rewrite(install.folder / READ["data"], b"DATA", b"data")}[change]()

    monkeypatch.setattr(pr, "_assemble_live_source", changing)
    made_ready.clear()
    assert _gate(repo, ctx)["execution"] == "executed" and len(made_ready) == 1 and len(stubbed_passes) == 4
    assert ctx._preflight_test_proof.workload != first.workload
    restore()
    other = _ctx(repo, install.data, "task-b")
    verdict = pr.run_hermetic_pytest(repo, ctx=other)
    assert verdict and "PREFLIGHT_MANAGED_PACKAGES" in verdict
    assert "installed packages changed since the run read" in verdict
    assert other._preflight_test_proof is None and not other._preflight_tests_passed and len(stubbed_passes) == 4
    assert changes == [change, change] and _record(other, "result.json")["execution"] == "not_run"


def test_a_candidate_that_moved_after_its_proof_was_read_gets_the_copy_and_the_check_before_its_code_runs(
        tmp_path, monkeypatch, install, stubbed_passes, made_ready):
    """A held proof makes no copy before the checkout is assembled; the assembled candidate decides. Edited, it is an
    ordinary run: its own copy and plugin check, made before its first pass, and its own proof."""
    receipts.capture_executing_source_baseline()
    repo, bases, assemble = _locked_repo(tmp_path), [], pr._assemble_live_source
    ctx = _ctx(repo, install.data)
    _gate(repo, ctx)
    first = ctx._preflight_test_proof

    def edited(live, worktree, evidence):
        (live / "tests" / "test_parallel.py").write_text("def test_edited():\n    assert True\n", encoding="utf-8")
        return assemble(live, worktree, evidence)

    def observed(_python, _worktree, temp_root, *_rest):
        bases.append((len(made_ready), temp_root, packages.user_base(temp_root)))
        return 0, "green", ""

    monkeypatch.setattr(pr, "_assemble_live_source", edited)
    monkeypatch.setattr(pr, "_execute_pytest_pass", observed)
    made_ready.clear()
    assert _gate(repo, ctx)["execution"] == "executed" and len(bases) == 2
    [(made, root, base)] = set(bases)
    assert made == 1 and pathlib.Path(base) == pathlib.Path(root).resolve() / packages.DIRECTORY
    assert ctx._preflight_test_proof.tree != first.tree and preflight_test_proof_matches(ctx, repo)


def test_packages_that_cannot_be_read_stop_the_gate_before_a_run_and_before_either_reuse(
        tmp_path, monkeypatch, install, stubbed_passes, launches):
    receipts.capture_executing_source_baseline()
    repo = _locked_repo(tmp_path)
    ctx = _ctx(repo, install.data)
    _gate(repo, ctx)
    assert ctx._preflight_test_proof and len(_receipt_files(install.data)) == 1 and len(stubbed_passes) == 2
    monkeypatch.setattr(packages, "_LAYOUT_SOURCE", "raise SystemExit(3)")  # the interpreter names no user site
    launches.clear()
    for again in (ctx, _ctx(repo, install.data, "task-b")):  # the process proof, then the durable receipt
        verdict = pr.run_hermetic_pytest(repo, ctx=again)
        assert verdict and "PREFLIGHT_MANAGED_PACKAGES" in verdict and "did not name its user site" in verdict
        assert again._preflight_test_proof is None and not again._preflight_tests_passed
        assert _record(again, "result.json")["execution"] == "not_run"
    assert len(stubbed_passes) == 2 and _reading_a_copy(launches) == []


def test_an_assisted_merge_is_tested_with_what_was_installed_before_its_sync(tmp_path, monkeypatch, install,
                                                                             site_python, stubbed_passes):
    """An assisted Update runs the whole suite on the staged merge and on its commit, before the dependency sync. Both
    read what the earlier lock names, as it is installed, although the target raises that pin, names a local addition
    and a new library: the record tells the installed versions from the target's, which no such run tested. After the
    sync, for the next change, the same folder is read by the merged lock."""
    earlier, target = f"{NAME}==1.2\n", f"{NAME}==1.3\n{OTHER}==1.0\nouroboros-layer-new==2.0\n"
    repo, addition, versions = _locked_repo(tmp_path, pins=earlier), {"layer_other.py": INERT}, []
    _dist(install.folder, OTHER, "1.0", addition)
    mine, blob = _git(repo, "rev-parse", "--abbrev-ref", "HEAD"), _git(repo, "rev-parse", f"HEAD:{packages.LOCK}")
    _git(repo, "checkout", "-qb", "target")
    (repo / packages.LOCK).write_text(target, encoding="utf-8")
    _git(repo, "commit", "-qam", "raise the pins")
    _git(repo, "checkout", "-q", mine)
    _git(repo, "commit", "-q", "--allow-empty", "-m", "local work")
    _git(repo, "merge", "-q", "--no-ff", "--no-commit", "target")

    def reading(_python, worktree, temp_root, *_rest):
        read = subprocess.run([site_python, "-c", f"import {FACT}; print({FACT}.VERSION)"], cwd=temp_root, text=True,
                              env=pr._preflight_env(temp_root, worktree), capture_output=True, timeout=60)
        versions.append(read.stdout.strip() or read.stderr)
        return 0, "green", ""

    monkeypatch.setattr(pr, "_execute_pytest_pass", reading)
    ctx = _ctx(repo, install.data)
    for phase in (pr.PRE_COMMIT_PHASE, "post_commit"):
        versions.clear()
        assert _gate(repo, ctx, phase=phase)["execution"] == "executed"
        facts = _record(ctx, "managed_packages.json")
        assert versions == ["1.2", "1.2"] and facts["lock"] == blob and facts["excluded"] == {UNPINNED: [OTHER]}
        assert facts["distributions"] == {NAME: {"installed": "1.2", "pinned": "1.2"}}
        assert facts["target"] == {NAME: {"pinned": "1.2", "candidate": "1.3"},
                                   OTHER: {"pinned": None, "candidate": "1.0"},
                                   "ouroboros-layer-new": {"pinned": None, "candidate": "2.0"}}
        if phase == pr.PRE_COMMIT_PHASE:
            _git(repo, "commit", "-qm", "the update")

    _lay(install.folder, version="1.3")  # what the sync leaves
    _dist(install.folder, OTHER, "1.0", addition)
    _dist(install.folder, "ouroboros-layer-new", "2.0", {"layer_new.py": INERT})
    _git(repo, "commit", "-q", "--allow-empty", "-m", "the next change")
    versions.clear()
    assert _gate(repo, ctx)["execution"] == "executed" and versions == ["1.3", "1.3"]
    facts = _record(ctx, "managed_packages.json")
    assert facts["distributions"] == {name: {"installed": version, "pinned": version} for name, version in
                                      ((NAME, "1.3"), ("ouroboros-layer-new", "2.0"), (OTHER, "1.0"))}
    assert facts["target"] == facts["excluded"] == {}


def test_an_identity_read_opens_no_inventory_the_lock_does_not_pin(tmp_path, monkeypatch, install):
    """Reading what a run tests again, where a proof or receipt would be accepted, opens the METADATA and RECORD of
    what the lock pins alone, and finds the identity a whole choice finds; that choice still names the rest."""
    repo = _locked_repo(tmp_path)
    _dist(install.folder, LOCAL, "1.0", {"layer_local.py": INERT})
    opened, judge = [], packages._editable_reason
    monkeypatch.setattr(packages, "_editable_reason",
                        lambda folder, entry, entries: opened.append(entry) or judge(folder, entry, entries))
    identity = packages.installed_identity(install.python, install.data, repo)
    assert opened == [f"{NAME.replace('-', '_')}-1.2.dist-info"]
    opened.clear()
    facts, _files = packages.choose(packages.installed_layer(install.python, install.data), repo)
    assert facts["identity"] == identity and f"{LOCAL.replace('-', '_')}-1.0.dist-info" in opened
    assert facts["excluded"] == {UNPINNED: [LOCAL]}


def test_the_target_reads_only_the_checkouts_own_ordinary_lock(tmp_path, monkeypatch):
    """The candidate's lock is described from its own ordinary file alone: absent pins nothing, while an entry of
    another kind (here a folder and a mocked FIFO ``lstat``) is never opened, and one refused at opening or not UTF-8
    leaves ``target`` out with its reason."""
    import errno
    import stat

    from ouroboros import confined_files

    pins, lock = {NAME: "1.2"}, tmp_path / packages.LOCK
    assert packages._with_target({}, pins, {}, tmp_path) == {"target": {NAME: {"pinned": "1.2", "candidate": None}}}
    lock.write_bytes(f"{NAME}==1.3\r\n".encode())
    assert packages._with_target({"target_unread": "old"}, pins, {}, tmp_path) == {
        "target": {NAME: {"pinned": "1.2", "candidate": "1.3"}}}
    lock.write_bytes(b"\xff==1\n")
    assert "UnicodeDecodeError" in packages._with_target({}, pins, {}, tmp_path)["target_unread"]
    asked, real_lstat = [], os.lstat

    def refused(directory, name):
        asked.append((pathlib.Path(directory), name))
        raise OSError(errno.ELOOP, "a link is not followed")

    monkeypatch.setattr(confined_files, "open_regular_file", refused)
    monkeypatch.setattr(pathlib.Path, "read_text", lambda *_a, **_k: pytest.fail("the lock was read by path"))
    lock.unlink()
    lock.mkdir()
    assert set(packages._with_target({"target": {}}, pins, {}, tmp_path)) == {"target_unread"}
    lock.rmdir()
    lock.write_text(f"{NAME}==1.3\n", encoding="utf-8")
    fifo = os.stat_result((stat.S_IFIFO | 0o644, 0, 0, 1, 0, 0, 0, 0, 0, 0))
    monkeypatch.setattr(packages.os, "lstat", lambda path: fifo if pathlib.Path(path) == lock else real_lstat(path))
    facts = packages._with_target({}, pins, {}, tmp_path)
    assert set(facts) == {"target_unread"} and "not a regular file" in facts["target_unread"] and asked == []
    monkeypatch.setattr(packages.os, "lstat", real_lstat)
    facts = packages._with_target({}, pins, {}, tmp_path)
    assert asked == [(tmp_path, packages.LOCK)] and set(facts) == {"target_unread"}
    assert "a link is not followed" in facts["target_unread"]


def test_the_target_names_the_lock_of_the_candidate_the_run_assembled(tmp_path, monkeypatch, install, stubbed_passes):
    """``target`` describes the candidate this run assembled: a lock edited after the copy was made, so before the
    candidate was assembled, is the one it names, while the copy still follows the lock the change is measured from."""
    repo, ready = _locked_repo(tmp_path), pr._ready_interpreter

    def edited_meanwhile(*args, **kwargs):
        made = ready(*args, **kwargs)
        (repo / packages.LOCK).write_text(f"{NAME}==1.3\n{OTHER}==1.0\npywin32==312\n", encoding="utf-8")
        return made

    monkeypatch.setattr(pr, "_ready_interpreter", edited_meanwhile)
    ctx = _ctx(repo, install.data)
    assert _gate(repo, ctx)["execution"] == "executed"
    facts = _record(ctx, "managed_packages.json")
    assert facts["distributions"] == {NAME: {"installed": "1.2", "pinned": "1.2"}}
    assert facts["target"] == {NAME: {"pinned": "1.2", "candidate": "1.3"}}
