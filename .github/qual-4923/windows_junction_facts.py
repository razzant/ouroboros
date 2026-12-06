"""What a real Windows junction does to the reads the #4923 part B repair relies on, printed as one JSON object.

    python windows_junction_facts.py <candidate checkout> <fresh scratch outside every Git working tree> [label=module.py ...]

On Windows it makes junctions with ``_winapi.CreateJunction`` (as the tests and tests/_stand_cache.py do) inside
synthetic evidence folders and records, for this Python:

- a junction's own lstat (attributes, reparse tag, name-surrogate bit) and every predicate a reader could use;
- whether ``os.walk`` (top-down and bottom-up) and ``shutil.copytree(symlinks=True)`` enter it;
- what ``os.readlink`` returns and whether ``CreateJunction`` takes that value back, with and without ``\\\\?\\``
  (tests/_stand_cache.py ``_make_junction`` strips the prefix);
- whether its own times move when its target's contents change (the witness reads own times);
- that ``os.rmdir`` takes the link and leaves its target;
- the candidate's classifiers (``_linked_stat`` for sources, ``linked`` for destination parents), its witness and its
  retention of that folder;
- with ``label=module.py`` (an older ouroboros/delegate_named_evidence.py, e.g. the base's and the first part-B candidate's):
  a receipt that module retains over an ordinary folder, an empty root junction and an empty entry junction, and
  whether the candidate's retention reuses it (``previous``), as the custody reader does on an equal witness;
- what ``git ls-files --cached --others`` lists when a tracked folder becomes a junction to an outside folder (the
  listing review_checking ``_git_delta`` reads: the junction as one entry, or paths through it; the candidate names
  it a gap either way, and this records which shape the new ``_git_delta`` test met on this runner);
- one non-name-surrogate reparse file if the runner has one (an app execution alias under WindowsApps), read-only.

Elsewhere it prints ``{"observed": false}`` and exits 0: a POSIX stand-in observes nothing about NTFS. It asserts
nothing; each fact is the value seen or the exception that stopped it. Exit 1 only when no junction could be made
or the candidate module could not be imported, since then nothing was observed.
"""
import importlib.util
import json
import os
import pathlib
import platform
import shutil
import stat
import sys

NAME_SURROGATE = 0x20000000
REPARSE_POINT = 0x400  # FILE_ATTRIBUTE_REPARSE_POINT


def attempt(read):
    """The value ``read`` returns, or the exception that stopped it."""
    try:
        return read()
    except Exception as error:  # a fact, never a crash of the probe
        return {"error": type(error).__name__, "winerror": getattr(error, "winerror", None), "message": str(error)}


def own(path):
    """A path's own lstat as plain facts."""
    info = os.lstat(path)
    attributes, tag = getattr(info, "st_file_attributes", 0), getattr(info, "st_reparse_tag", 0)
    return {"S_ISDIR": stat.S_ISDIR(info.st_mode), "S_ISLNK": stat.S_ISLNK(info.st_mode),
            "attributes": hex(attributes), "reparse_point": bool(attributes & REPARSE_POINT),
            "reparse_tag": hex(tag), "name_surrogate": bool(tag & NAME_SURROGATE)}


def visited(top, **walk):
    """The folders ``os.walk`` listed, relative to ``top``."""
    return sorted(pathlib.Path(folder).relative_to(top).as_posix() for folder, _dirs, _files in os.walk(top, **walk))


def evidence_area(base):
    """A run's area whose evidence folder holds one log."""
    evidence = base / "area" / ".review-evidence"
    (evidence / "run-1").mkdir(parents=True)
    (evidence / "run-1" / "check.log").write_bytes(b"ran the checks\r\n")
    return base / "area"


def junction_facts(named, root, out):
    """One junction inside an evidence folder: how each reader sees it."""
    import _winapi

    target, area = root / "target", root / "area"
    evidence, link = area / ".review-evidence", area / ".review-evidence" / "linked-dir"
    target.mkdir(parents=True)
    (target / "outside-marker").write_text("never evidence\n", encoding="utf-8")
    evidence.mkdir(parents=True)
    (evidence / "check.log").write_text("ran the checks\n", encoding="utf-8")
    made = attempt(lambda: _winapi.CreateJunction(str(target), str(link)))
    if made is not None:
        out["create_junction"] = made
        return False

    out["junction_lstat"] = attempt(lambda: own(link))
    out["junction_stat_followed"] = attempt(lambda: {"S_ISDIR": stat.S_ISDIR(os.stat(link).st_mode),
                                                    "reparse_tag": hex(getattr(os.stat(link), "st_reparse_tag", 0))})
    out["predicates"] = {
        "Path.is_symlink": attempt(link.is_symlink), "os.path.islink": attempt(lambda: os.path.islink(link)),
        "Path.is_dir": attempt(link.is_dir), "os.path.lexists": attempt(lambda: os.path.lexists(link)),
        "os.path.isjunction": attempt(lambda: os.path.isjunction(link)) if hasattr(os.path, "isjunction") else "absent",
        "Path.is_junction": attempt(link.is_junction) if hasattr(link, "is_junction") else "absent"}

    def entry():
        with os.scandir(evidence) as listing:
            found = next(item for item in listing if item.name == "linked-dir")
            return {"is_symlink": found.is_symlink(), "is_dir": found.is_dir(),
                    "is_dir_nofollow": found.is_dir(follow_symlinks=False),
                    "is_junction": found.is_junction() if hasattr(found, "is_junction") else "absent",
                    "own_reparse_tag": hex(getattr(found.stat(follow_symlinks=False), "st_reparse_tag", 0))}

    out["dir_entry"] = attempt(entry)
    out["os_walk_topdown_visits"] = attempt(lambda: visited(area))
    out["os_walk_bottomup_visits"] = attempt(lambda: visited(area, topdown=False))

    def copied():
        copy = root / "copytree"
        shutil.copytree(area, copy, symlinks=True)
        at = copy / ".review-evidence" / "linked-dir"
        return {"exists": os.path.lexists(at), "own": own(at) if os.path.lexists(at) else None,
                "holds_the_target_file": os.path.lexists(at / "outside-marker")}

    out["copytree_symlinks_true"] = attempt(copied)
    readlink = attempt(lambda: os.readlink(link))
    out["readlink"] = readlink

    def again(name, value):
        made_again = root / name
        try:
            _winapi.CreateJunction(value, str(made_again))
            return {"made": True, "readlink": attempt(lambda: os.readlink(made_again)),
                    "readlink_equals_original": attempt(lambda: os.readlink(made_again) == readlink),
                    "lists_the_target": attempt(lambda: sorted(os.listdir(made_again)))}
        finally:
            if os.path.lexists(made_again):
                os.rmdir(made_again)

    if isinstance(readlink, str):
        out["create_junction_from_readlink_as_is"] = attempt(lambda: again("again-as-is", readlink))
        out["create_junction_from_readlink_unprefixed"] = attempt(
            lambda: again("again-unprefixed", readlink.removeprefix("\\\\?\\")))

    def classified(path):
        return {"_linked_stat": named._linked_stat(os.lstat(path)), "linked": named.linked(path)}

    out["classifiers"] = {name: attempt(lambda path=path: classified(path)) for name, path in
                          (("junction", link), ("folder", evidence), ("file", evidence / "check.log"))}

    def directory_symlink():
        (root / "links").mkdir()
        os.symlink(target, root / "links" / "sym-dir", target_is_directory=True)
        return classified(root / "links" / "sym-dir")

    out["classifiers"]["directory_symlink"] = attempt(directory_symlink)

    times = attempt(lambda: (os.lstat(link).st_mtime_ns, os.stat(link).st_mtime_ns))
    witness_before = attempt(lambda: named.named_evidence_witness(area))
    (target / "written-later").write_text("the target changed\n", encoding="utf-8")
    out["times_when_the_target_changes"] = attempt(lambda: {
        "own_mtime_moved": os.lstat(link).st_mtime_ns != times[0],
        "followed_mtime_moved": os.stat(link).st_mtime_ns != times[1]})
    out["witness_unchanged_when_the_target_changes"] = attempt(
        lambda: named.named_evidence_witness(area) == witness_before)

    def retained():
        gaps, kept = [], root / "retained"
        files = named.retain_named_evidence(area, kept, gaps)
        under = sorted(pathlib.Path(folder, name).relative_to(kept).as_posix()
                       for folder, _dirs, names in os.walk(kept) for name in names) if kept.exists() else []
        return {"gaps": gaps, "files": [row["path"] for row in files], "kept_files": under}

    out["retention_of_the_folder"] = attempt(retained)

    def removed():
        os.rmdir(link)
        return {"link_left": os.path.lexists(link), "target_left": target.is_dir(),
                "target_file_left": (target / "outside-marker").is_file()}

    out["rmdir_of_the_junction"] = attempt(removed)
    return True


def receipt_facts(named, older, root):
    """Each older module's receipt over an ordinary folder and an empty root or entry junction, read by the
    candidate as ``previous``: equal witnesses reuse it, and a reused receipt keeps its (empty) gaps."""
    import _winapi

    facts = {}
    for case in ("ordinary", "root", "entry"):
        base = root / "receipts" / case
        area, empty = evidence_area(base), base / "empty"
        empty.mkdir()
        if case == "root":
            shutil.rmtree(area / ".review-evidence")
            _winapi.CreateJunction(str(empty), str(area / ".review-evidence"))
        elif case == "entry":
            _winapi.CreateJunction(str(empty), str(area / ".review-evidence" / "linked-empty"))
        row = {"candidate_witness_equals": {label: attempt(lambda module=module: module.named_evidence_witness(area)
                                                           == named.named_evidence_witness(area))
                                            for label, module in older.items()}}
        for label, module in older.items():
            def reread(module=module, label=label):
                old = module.retain_workspace_evidence(area, base / f"{label}-receipt")
                new = named.retain_workspace_evidence(area, base / f"candidate-after-{label}", previous=old)
                return {"older_receipt": {"status": old["status"], "gaps": old["gaps"],
                                          "files": [item["path"] for item in old["files"]]},
                        "candidate_reused_it": new["evidence_dir"] == old["evidence_dir"],
                        "candidate_gaps": new["gaps"], "candidate_files": [item["path"] for item in new["files"]]}

            row[label] = attempt(reread)
        facts[case] = row
    return facts


def git_facts(named, root):
    """What Git lists when a tracked folder of a checking area becomes a junction to an outside folder: the listing
    ouroboros/review_checking.py ``_git_delta`` reads (``ls-files --cached --others --exclude-standard``). Before the
    continuation its parent check was ``is_symlink`` only, so it read a listed path under the junction through it: the
    tracked file the index always lists, and any untracked one Git lists through it. The candidate classifies each
    listed path and its parents by their own lstat, from the top, and names the junction a gap."""
    import _winapi
    import subprocess

    repo, outside = root / "git-area", root / "git-outside"
    (repo / "tracked").mkdir(parents=True)
    (repo / "tracked" / "kept.txt").write_text("tracked\n", encoding="utf-8")
    outside.mkdir()
    (outside / "outside.txt").write_text("never evidence\n", encoding="utf-8")
    env = {**os.environ, "LC_ALL": "C", "LANGUAGE": "C"}

    def git(*args):
        done = subprocess.run(["git", "-c", "user.name=qual", "-c", "user.email=qual@example.invalid", *args],
                              cwd=repo, env=env, capture_output=True)
        return {"exit": done.returncode, "listed": sorted(set(done.stdout.decode("utf-8", "replace").split("\0")) - {""}),
                "stderr": done.stderr.decode("utf-8", "replace").strip()[-400:]}

    facts = {"version": attempt(lambda: subprocess.run(["git", "--version"], capture_output=True, text=True).stdout.strip()),
             "init": git("init", "-q"), "add": git("add", "-A"), "commit": git("commit", "-q", "-m", "tracked")}
    shutil.rmtree(repo / "tracked")
    _winapi.CreateJunction(str(outside), str(repo / "tracked"))
    facts["ls_files"] = git("ls-files", "--cached", "--others", "--exclude-standard", "-z")
    facts["parent_is_symlink"] = (repo / "tracked").is_symlink()
    facts["parent_linked_stat"] = named._linked_stat(os.lstat(repo / "tracked"))
    facts["outside_file_is_file_through_it"] = (repo / "tracked" / "outside.txt").is_file()
    return facts


def alias_facts(named):
    """One app execution alias (IO_REPARSE_TAG_APPEXECLINK, no name surrogate), read-only."""
    folder = pathlib.Path(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WindowsApps")
    sample = next(iter(sorted(folder.glob("*.exe"))), None) if folder.is_dir() else None
    if sample is None:
        return {"absent": str(folder)}

    def first_byte():
        with open(sample, "rb") as reading:
            return len(reading.read(1))

    return {"path": str(sample), "own": attempt(lambda: own(sample)),
            "_linked_stat": attempt(lambda: named._linked_stat(os.lstat(sample))),
            "linked": attempt(lambda: named.linked(sample)), "read_one_byte": attempt(first_byte)}


def main():
    candidate, scratch = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
    out = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "os_name": os.name,
           "observed": os.name == "nt"}
    if os.name != "nt":
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    sys.path.insert(0, str(candidate))
    try:
        from ouroboros import delegate_named_evidence as named
    except Exception as error:
        out["candidate_import"] = {"error": type(error).__name__, "message": str(error)}
        print(json.dumps(out, indent=2, sort_keys=True))
        return 1
    out["candidate_module"] = named.__file__
    older = {}
    for pair in sys.argv[3:]:
        label, path = pair.split("=", 1)
        spec = importlib.util.spec_from_file_location(f"older_{label}", path)
        older[label] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(older[label])
    out["older_modules"] = {label: module.__file__ for label, module in older.items()}

    root = scratch / f"facts-py{sys.version_info[0]}{sys.version_info[1]}"
    root.mkdir(parents=True)
    observed = junction_facts(named, root / "junction", out)
    if observed and older:
        out["receipts"] = attempt(lambda: receipt_facts(named, older, root))
    if observed:
        out["git_listing_through_a_junction"] = attempt(lambda: git_facts(named, root))
    out["non_name_surrogate_sample"] = attempt(lambda: alias_facts(named))
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0 if observed else 1


if __name__ == "__main__":
    sys.exit(main())
