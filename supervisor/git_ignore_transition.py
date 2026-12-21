"""Ask Git about ignore rules at the intermediate checkouts and stash outcomes.

Only rule sources and empty directory shells enter the disposable views. Git
reads objects/config through the caller's bounded runner; it never checks out a
tree (which could run filters), modifies the checkout/index, or reads ignored
payloads. The caller supplies the confined reader for rules that will stay on disk.
"""

from __future__ import annotations

import os
import stat
import tempfile
import unicodedata
from pathlib import Path
from typing import NamedTuple

from ouroboros.confined_files import native_name
from ouroboros.git_observation import _pathspec_batches, git_output_line, nul_git_rows


_GIT_CONVERSIONS = {b"filter", b"ident", b"working-tree-encoding"}
_GIT_MERGE_ATTRIBUTES = {b"merge", b"conflict-marker-size"}
_TREE_DIFF = ("diff-tree", "-r", "--no-commit-id", "--name-status",
              "--no-renames", "--no-ext-diff", "--no-textconv", "-z")
_PARTIAL_RULE_VIEW_LIMIT = 16


def path_preview(value: str | bytes, limit: int = 120) -> str:
    """A bounded, one-line diagnostic that distinguishes trailing spaces and raw bytes."""
    if isinstance(value, bytes):
        try:
            value = os.fsdecode(value)
        except UnicodeDecodeError:
            value = value.decode("utf-8", "surrogateescape")
    return repr(value[:limit]) + ("…" if len(value) > limit else "")


def path_parts(raw: bytes) -> tuple[str, ...]:
    parts = tuple(os.fsdecode(raw).split("/"))  # Git's separator on every host.
    if not all(native_name(part) and part.casefold() != ".git" for part in parts):
        raise ValueError(f"Invalid Git path {path_preview(raw)}")
    return parts


def is_ignore_path(raw: bytes) -> bool:
    return raw.rsplit(b"/", 1)[-1].lower() == b".gitignore"


def is_attribute_path(raw: bytes) -> bool:
    return raw.rsplit(b"/", 1)[-1].lower() == b".gitattributes"


def paths_overlap(left: bytes, right: bytes) -> bool:
    return left == right or left.startswith(right + b"/") or right.startswith(left + b"/")


def is_rule_source(raw, *configured):
    return is_ignore_path(raw) or is_attribute_path(raw) or any(
        name and paths_overlap(raw, name) for name in configured)


def literal_rows(git, args, paths):
    """Read complete NUL rows with the same literal selectors on every argv batch."""
    command = (*args, "--")
    for batch in _pathspec_batches(["git", "-c", "core.fsmonitor=false", *command], paths):
        yield from nul_git_rows(git(*command, *batch))


def tree_changes(git, base, target) -> dict[bytes, bytes]:
    if base == target:
        return {}
    rows = iter(nul_git_rows(git(*_TREE_DIFF, base, target, "--")))
    changes = {}
    for status in rows:
        path = next(rows, None)
        if path is None or status not in (b"A", b"D", b"M", b"T"):
            raise ValueError("Git returned an incomplete tree comparison")
        changes[path] = status
    return changes


def _stash_rule_link_risk(links, changes, landings):
    names = {_fold_path(raw): raw for raw in links}

    def touched(paths):
        paths = {_fold_path(raw) for raw in paths}
        return next((raw for name, raw in names.items() if any(
            path == name or path.startswith(name + "/") or name.startswith(path + "/") for path in paths)), None)

    if hit := touched(changes):
        return hit
    edits = {_fold_path(raw) for raw, status in changes.items() if status in (b"M", b"T")}
    for landing in landings.values():
        if any(status == b"D" and _fold_path(raw) in edits for raw, status in landing.items()):
            # Git can merge an edit into the *destination* of a rename.
            if hit := touched(raw for raw, status in landing.items() if status == b"A"):
                return hit
        if any(b"A" in other.values() and may_move_stash_paths(moving, other)
               for moving, other in ((landing, changes), (changes, landing))):
            return next(iter(links))  # A directory remap may also write an otherwise untouched hop.
    return None


def changed_rule_link(git, links, refs, stash, landings):
    """Require the observed link bytes to survive checkout and any related stash edits."""
    if not links:
        return None
    if stash and (hit := _stash_rule_link_risk(links, stash.changes, landings)):
        return hit
    expected = {raw: b"120000 blob " + git("hash-object", "--stdin", stdin=text).strip()
                for raw, text in links.items()}
    specs = sorted(os.fsdecode(raw) for raw in expected)
    for ref in dict.fromkeys(refs):
        entries = {raw: header for row in literal_rows(git, ("ls-tree", "-z", ref), specs)
                   for header, _, raw in (row.partition(b"\t"),)}
        if changed := next((raw for raw in expected if entries.get(raw) != expected[raw]), None):
            return changed
    return None


def hidden_directory_writes(git, hidden, dirs, refs):
    """A hidden tracked entry blocked by the disk still needs a write check."""
    specs = tuple(os.fsdecode(raw) for raw in dirs)
    for ref in dict.fromkeys(refs):
        for row in literal_rows(git, ("ls-tree", "-z", ref), specs):
            header, _, raw = row.partition(b"\t")
            mode, kind, oid = header.split()
            if raw in dirs and kind == b"blob":
                tag, index_mode, index_oid = hidden[raw]
                if tag.upper() != b"S" or (mode, oid) != (index_mode, index_oid):
                    yield raw  # an unchanged skip-worktree entry already stays in place


class _RuleSources(NamedTuple):
    ignores: dict
    attrs: dict


def rule_sources(git, ref: str, excludes: bytes | None, attributes: bytes | None) -> _RuleSources:
    sources = _RuleSources({}, {})
    if not ref:
        return sources
    for row in nul_git_rows(git("ls-tree", "-rz", "--full-tree", ref)):
        header, _, raw = row.partition(b"\t")
        if not raw:
            raise ValueError("Git returned an incomplete tree entry")
        if raw == excludes or is_ignore_path(raw):
            sources.ignores[raw] = tuple(header.split())
        if raw == attributes or is_attribute_path(raw):
            sources.attrs[raw] = tuple(header.split())
    return sources


class StashReplay(NamedTuple):
    base: str
    tip: str
    changes: dict[bytes, bytes]
    untracked: _RuleSources

    def needs_rules(self, *configured):
        return bool(self.untracked.ignores or self.untracked.attrs or
                    any(is_rule_source(raw, *configured) for raw in self.changes))


def stash_replay(git, sha, excludes, attributes) -> StashReplay:
    ids = git("rev-list", "--parents", "-n1", sha).decode("ascii").split()
    if len(ids) not in (3, 4) or ids[0] != sha:
        raise ValueError("Git did not identify the saved stash and its parents")
    return StashReplay(ids[1], sha, tree_changes(git, ids[1], sha),
                       rule_sources(git, ids[3] if len(ids) == 4 else "", excludes, attributes))


def checkout_relative_parts(repo: Path, location: Path) -> tuple[str, ...]:
    width = len(repo.parts)
    if location.parts[:width] == repo.parts:
        return location.parts[width:]
    # Compare a real ancestor, not folded spellings of potentially unrelated directories.
    for prefix in location.parents:
        try:
            if prefix.samefile(repo):
                return location.parts[len(prefix.parts):]
        except (FileNotFoundError, NotADirectoryError):
            continue
    return ()


def configured_excludes_links(repo, path, checkout_name):
    """Prove simple POSIX link hops from metadata; reject paths whose traversal we do not project."""
    if not path.is_absolute():
        raise ValueError(f"Unresolved excludes path {path_preview(str(path))}")
    directory, pending = Path(path.anchor), list(reversed(path.parts[1:]))
    hops = 0
    checkout_link, reparse = False, None
    while pending:
        part = pending.pop()
        if part == "..":
            # Win32 can collapse '..' before following the junction we just walked.
            if reparse is not None:
                raise ValueError(f"Parent traversal after a reparse point in excludes path {path_preview(str(path))}")
            if hops and checkout_relative_parts(repo, directory):
                raise ValueError(f"Linked excludes path requires parent traversal: {path_preview(str(path))}")
            directory = directory.parent
            continue
        step = directory / part
        if reparse and checkout_relative_parts(repo, step):
            raise ValueError(f"Excludes path enters the checkout through reparse point {path_preview(str(reparse))}")
        try:
            info = step.lstat()
        except (FileNotFoundError, NotADirectoryError):
            if checkout_link or (hops and checkout_relative_parts(repo, step)) or ".." in pending:
                raise ValueError(f"Linked excludes path is unresolved at {path_preview(str(step))}") from None
            return  # An absent ordinary rule (including the default) contributes nothing.
        symlink = stat.S_ISLNK(info.st_mode)
        if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT or (symlink and os.name != "posix"):
            if checkout_relative_parts(repo, step):
                raise ValueError(f"Excludes path crosses a reparse point at {path_preview(str(step))}")
            reparse = reparse or step  # Follow external names, but never project their Windows link semantics.
        elif not symlink:
            directory = step
            continue
        if (hops := hops + 1) > 40:
            raise ValueError(f"Unproved link in excludes path at {path_preview(str(step))}")
        text = os.readlink(step)
        if reparse is None and (name := checkout_name(step)):
            checkout_link = True
            yield name[1], os.fsencode(text)
        target = Path(text)
        if target.is_absolute():
            directory = Path(target.anchor)
        elif target.anchor:
            raise ValueError(f"Unresolved link target in excludes path at {path_preview(str(step))}")
        pending.extend(reversed(target.parts[bool(target.anchor):]))


def rule_path_dependencies(repo: Path, path: Path) -> set[Path]:
    """Directories inside the checkout that a lexical `..` would erase."""
    dependencies = set()
    if ".." in path.parts:
        current = Path(path.anchor)
        for part in path.parts[1:]:
            if part == "..":
                if relative := checkout_relative_parts(repo, current):
                    dependencies.add(repo.joinpath(*relative))
                current = current.parent
            else:
                current /= part
    return dependencies


def check_rule_path_dependencies(git, repo, dependencies, refs):
    """A cancelled traversal component must stay an ordinary tracked directory."""
    for path, dirs in dependencies.items():
        specs = sorted(directory.relative_to(repo).as_posix() for directory in dirs)
        for directory in dirs:
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or directory.resolve() != directory or (
                    getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT):
                raise ValueError(f"Cannot prove traversal of configured rule {path_preview(str(path))}")
        for ref in refs:
            trees = {os.fsdecode(raw) for row in literal_rows(git, ("ls-tree", "-zt", ref), specs)
                     for header, _, raw in (row.partition(b"\t"),) if header.startswith(b"040000 tree ")}
            if set(specs) - trees:
                raise ValueError(f"Cleanup may remove a directory needed for configured rule {path_preview(str(path))}")


def _blob_bytes(git, raw: bytes, entry: tuple, *, literal_link=False) -> bytes:
    mode, kind, oid = entry
    if kind != b"blob" or not (mode in (b"100644", b"100755") or literal_link and mode == b"120000"):
        raise ValueError(f"Cannot project Git rule bytes from {path_preview(raw)}")
    return git("cat-file", "blob", oid.decode("ascii"))


def _attribute_ancestors(paths) -> set[str]:
    # Folding only selects candidate sources. Views keep their exact names and
    # Git resolves the actual parent, including on case-sensitive POSIX volumes.
    return {_fold_path(path) for raw in paths for path in _rule_ancestors(raw, b".gitattributes")}


def _attribute_values(git, paths, quiet_view=None):
    if not paths:
        return
    options, kwargs = quiet_view or ((), {})
    # --all distinguishes an unset-by-default attribute from a driver literally
    # named 'unspecified'. No --source: it is unavailable in Git 2.39.
    fields = git(*options, "check-attr", "--all", "-z", "--stdin",
                 stdin=b"\0".join(sorted(paths)) + b"\0", **kwargs).split(b"\0")
    if fields.pop() or len(fields) % 3:
        raise ValueError("Git returned an incomplete rule attribute inventory")
    for raw, attr, value in zip(fields[::3], fields[1::3], fields[2::3]):
        if raw not in paths or not attr:
            raise ValueError("Git returned unexpected rule attributes")
        yield (raw, attr), value


def _check_attributes(git, paths, *, merging=False, quiet_view=None):
    forbidden = _GIT_CONVERSIONS | (_GIT_MERGE_ATTRIBUTES if merging else set())
    for (raw, attr), _ in _attribute_values(git, paths, quiet_view):
        if attr in forbidden:
            raise ValueError(f"Cannot project Git attributes ({attr.decode('ascii')}) on rule {path_preview(raw)}")


def _one_sided_rule_edits(git, heads, ours, projected, paths):
    """Prove an incoming regular blob is taken without invoking a merge driver."""
    if not heads:
        return set()
    bases = git("merge-base", "--all", *heads, allow_missing=True).decode("ascii").split()
    if len(bases) != 1:
        return set()
    base = bases[0]
    specs = sorted(os.fsdecode(raw) for raw in paths)

    def entries(ref):
        return {raw: tuple(header.split()) for row in literal_rows(git, ("ls-tree", "-z", ref), specs)
                for header, _, raw in (row.partition(b"\t"),)}

    common, incoming = entries(base), entries(heads[1])
    copied = {raw for raw in paths if (old := common.get(raw)) and (new := incoming.get(raw))
              and old == ours.get(raw) and old[:2] == new[:2] and new[:2] in ((b"100644", b"blob"), (b"100755", b"blob"))
              and all(rules.get(raw) == new for rules in projected)}
    if not copied:
        return set()
    branch = git_output_line(git("symbolic-ref", "--quiet", "HEAD", allow_missing=True))
    if (not branch.startswith("refs/heads/")
            or git("config", "--get", f"branch.{branch.removeprefix('refs/heads/')}.mergeOptions",
                   allow_missing=True).strip()
            or git("config", "--bool", "--get", "merge.renormalize", allow_missing=True).strip() == b"true"):
        return set()
    for side in heads:
        # Do not guess how merge-ort would resolve a potential path relocation.
        delta = tree_changes(git, base, side)
        statuses = set(delta.values())
        if b"T" in statuses or {b"A", b"D"} <= statuses:
            return set()
        aliases = {_fold_path(raw) for raw in delta.keys() - copied}
        copied = {raw for raw in copied if _fold_path(raw) not in aliases}
    return copied


def _write_source(view, raw, data):
    path = view.joinpath(*path_parts(raw))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def _ignore_matches(git, paths, *options, **kwargs):
    matches = set(nul_git_rows(git(*options, "check-ignore", "--no-index", "-z", "--stdin",
                                  stdin=b"\0".join(paths) + b"\0", allow_missing=True, **kwargs)))
    if matches - set(paths):
        raise ValueError("Git returned ignore matches for unexpected paths")
    return matches


def _rule_scratch(git, repo):
    git_dir = Path(git_output_line(git("rev-parse", "--absolute-git-dir")))
    if not git_dir.is_absolute():
        raise ValueError("Git did not name its administrative directory")
    tmp = Path(tempfile.gettempdir()).resolve()
    if tmp.is_relative_to(repo) or tmp.is_relative_to(git_dir.resolve()):
        raise ValueError("The temporary directory for checking ignore rules is inside the checkout")
    return git_dir, tmp


def _missing_sparse_rules(repo, skipped):
    missing = set()
    for raw in skipped:
        if is_ignore_path(raw):
            try:
                repo.joinpath(*path_parts(raw)).lstat()
            except (FileNotFoundError, NotADirectoryError):
                missing.add(raw)
    return missing


def preview_exposed(git, repo, hidden, inventory):
    """A fresh preview index need not retain the live skip-worktree rule fallback."""
    missing = {_fold_path(raw) for raw in _missing_sparse_rules(
        repo, (raw for raw, (tag, _mode, _oid) in hidden.items() if tag.upper() == b"S"))}
    if not missing:
        return None
    probes = {b"./" + raw: raw for raw in nul_git_rows(git(*inventory))
              if any(_fold_path(rule) in missing for rule in _rule_ancestors(raw))}
    if not probes:
        return None
    _, tmp = _rule_scratch(git, repo)
    with tempfile.TemporaryDirectory(prefix="ouroboros-ignores-", dir=tmp) as scratch:
        # Keep the actual on-disk rules and configured sources; only remove
        # dependence on the worktree index. No read-tree, filters or object writes.
        matches = _ignore_matches(git, probes, projection_index=Path(scratch) / "absent-index")
    return next((raw for probe, raw in probes.items() if probe not in matches), None)


def _merge_rule(git, raw, entries, scratch):
    inputs = [scratch / label for label in ("target", "base", "stash")]
    contents = [_blob_bytes(git, raw, entry) for entry in entries]
    for path, data in zip(inputs, contents):
        path.write_bytes(data)
    style = git("config", "--get", "merge.conflictStyle", allow_missing=True).strip().lower()
    options = ("--" + style.decode("ascii"),) if style in (b"diff3", b"zdiff3") else ()
    merged, conflicted = git("merge-file", "-p", *options, "-L", "Updated upstream", "-L", "Stash base",
                            "-L", "Stashed changes",
                            *map(str, inputs), cwd=scratch, report_conflict=True)
    if conflicted:
        # A failed apply can leave conflict markers before reset and clean. Keep
        # accepting a pure comment conflict when Git would retain the same rules.
        markers = (b"<<<<<<< Updated upstream", b"||||||| Stash base", b"=======", b">>>>>>> Stashed changes")

        def lines(data):
            return [line.removesuffix(b"\r") for line in data.split(b"\n") if line]

        def rules(data, omit=()):
            return [line for line in lines(data) if not line.startswith(b"#") and line not in omit]

        target_rules, base_rules, stash_rules = map(rules, contents)
        rerere = Path(git_output_line(git("rev-parse", "--path-format=absolute", "--git-path", "rr-cache")))
        if (target_rules != base_rules or target_rules != stash_rules or rules(merged, markers) != target_rules
                or not {markers[0], markers[2], markers[3]}.issubset(lines(merged))
                or not rerere.is_absolute() or rerere.exists()
                or git("config", "--bool", "--get", "rerere.enabled", allow_missing=True).strip() == b"true"
                or git("config", "--get", "merge.default", allow_missing=True).rstrip(b"\r\n")
                or git("config", "--bool", "--get", "merge.renormalize", allow_missing=True).strip() == b"true"):
            raise ValueError(f"Stash rule changes conflict at {path_preview(raw)}")
    return merged


class _RuleProjection:
    def __init__(self, git, scratch, git_dir, read_rule, attributes, excludes, local_excludes):
        self.git, self.scratch, self.git_dir, self.read_rule = git, scratch, git_dir, read_rule
        self.attributes, self.local_attributes = attributes
        self.excludes, self.local_excludes = excludes, local_excludes
        self.index = scratch / "absent-index"  # a name only: read-only commands never create it
        self.views = 0
        self.blobs = {}
        self.checked_live = set()
        self.disk_rules = {}
        self.literal_links = None

    def _present(self, raw, entry, configured):
        if isinstance(entry, bytes) or entry[0] != b"120000":
            return True
        if self.literal_links is None:
            self.literal_links = self.git("config", "--bool", "--get", "core.symlinks",
                                          allow_missing=True).strip() == b"false"
        if not self.literal_links and raw == configured:
            raise ValueError(f"Cannot project linked rule {path_preview(raw)}")
        return self.literal_links

    def _disk_data(self, raw):
        if raw not in self.disk_rules:
            self.disk_rules[raw] = self.read_rule(raw)
        return self.disk_rules[raw]

    def _disk_or_index(self, raw, entry):
        try:
            return self._disk_data(raw)
        except (FileNotFoundError, NotADirectoryError):
            return entry  # Git can read a missing sparse rule from the index.

    def _data(self, raw, entry):
        if isinstance(entry, bytes):
            return entry
        if entry not in self.blobs:
            self.blobs[entry] = _blob_bytes(self.git, raw, entry, literal_link=self.literal_links)
        return self.blobs[entry]

    def _view(self, attrs, check_paths, *, merging=False, merge_driver_independent=None):
        self.views += 1
        view = self.scratch / str(self.views)
        view.mkdir()
        attribute_file = self.attributes
        if check_paths:
            ancestors = _attribute_ancestors(check_paths)
            if self.local_attributes:
                if self.attributes.resolve() != self.attributes:
                    raise ValueError(f"Cannot project a linked attributes file {path_preview(self.local_attributes)}")
                attribute_file = view.joinpath(*path_parts(self.local_attributes))
            for raw, entry in attrs.items():
                if (raw == self.local_attributes or _fold_path(raw) in ancestors) and self._present(
                        raw, entry, self.local_attributes):
                    _write_source(view, raw, self._data(raw, entry))
        options = (f"--git-dir={self.git_dir}", f"--work-tree={view}")
        kwargs = {"cwd": view, "projection_index": self.index}
        override = ("-c", f"core.attributesFile={attribute_file}") if attribute_file is not None else ()
        quiet = (override + options, kwargs)
        if merge_driver_independent is not None:
            def drivers(values):
                return {key: value for key, value in values if key[1] in _GIT_MERGE_ATTRIBUTES}

            planned = drivers(_attribute_values(self.git, check_paths, quiet))
            live = drivers(_attribute_values(self.git, check_paths))
            changed = {key[0] for key in planned.keys() | live.keys() if planned.get(key) != live.get(key)}
            if changed and (unproved := changed - merge_driver_independent(changed)):
                raise ValueError(f"Live Git merge attributes differ on rule {path_preview(min(unproved))}")
        else:
            _check_attributes(self.git, check_paths, merging=merging, quiet_view=quiet)
        return view, options, kwargs

    def _applies(self, raw, needed):
        return raw == self.local_excludes or _fold_path(raw) in needed

    def ignore_matches(self, sources, retained, paths, carried):
        # Rules with no currently ignored path below them do not decide whether
        # those paths survive; a configured excludesFile is repository-wide.
        needed = _ignore_ancestors(paths)
        reachable = {raw for raw in sources.ignores.keys() | retained
                     if self._applies(raw, needed)}
        tracked = {raw: sources.ignores[raw] for raw in reachable & sources.ignores.keys()}
        kept_bytes = {}
        for raw in tracked.keys() & carried.keys():
            if tracked[raw] == carried[raw]:
                entry = self._disk_or_index(raw, tracked[raw])
                if not isinstance(entry, tuple):
                    kept_bytes[raw] = entry
        written = {raw for raw, entry in tracked.items() if raw not in kept_bytes
                   and self._present(raw, entry, self.local_excludes)}
        # Git writes a simulated symlink's link text directly, without the regular-file conversions.
        converted = {raw for raw in written if isinstance(tracked[raw], bytes) or tracked[raw][0] != b"120000"}
        attrs = dict(sources.attrs)
        ancestors = _attribute_ancestors(converted)
        for raw in retained | carried.keys():
            if not converted or not (raw == self.local_attributes or _fold_path(raw) in ancestors):
                continue
            if raw in attrs and attrs[raw] == carried.get(raw):
                if (entry := self._disk_or_index(raw, attrs[raw])) is None:
                    attrs.pop(raw)
                else:
                    attrs[raw] = entry
            elif raw not in attrs and raw in retained and (data := self._disk_data(raw)) is not None:
                attrs[raw] = data
        # Checkout may write a rule using old worktree attributes, before it
        # replaces their sources. Check both attribute views for these paths.
        _check_attributes(self.git, converted - self.checked_live)
        self.checked_live.update(converted)
        rules = {raw: self._data(raw, tracked[raw]) for raw in written}
        rules.update(kept_bytes)
        rules.update((raw, self._disk_data(raw)) for raw in reachable - sources.ignores.keys())
        return self._match_rules(self._view(attrs, converted), rules, paths)

    def _match_rules(self, view_options, rules, paths):
        view, options, kwargs = view_options
        for raw, data in sorted(rules.items()):
            if data is not None:
                _write_source(view, raw, data)
        effective = self.excludes
        if self.local_excludes:
            effective = (view.joinpath(*path_parts(self.local_excludes))
                         if rules.get(self.local_excludes) is not None else os.devnull)
        override = ("-c", f"core.excludesFile={effective}") if effective is not None else ()
        return _ignore_matches(self.git, paths, *override, *options, **kwargs)

    def before_stash_reset(self, probes, tracked, retained, removed, skipped):
        needed = _ignore_ancestors(probes)
        loose = {raw for raw in removed if (is_ignore_path(raw) or raw == self.local_excludes)
                 and self._applies(raw, needed)}
        if not loose:
            return None
        # stash -u can lose visible loose rules before resetting tracked edits.
        # Read the live rule bytes rather than projecting the forthcoming HEAD.
        rules = {}
        for raw in (tracked | retained) - removed:
            if (is_ignore_path(raw) or raw == self.local_excludes) and self._applies(raw, needed):
                entry = self._disk_or_index(raw, skipped.get(raw))
                if entry is not None and self._present(raw, entry, self.local_excludes):
                    rules[raw] = self._data(raw, entry)
        matches = self._match_rules(self._view({}, set()), rules, probes)
        if exposed := next((raw for probe, raw in probes.items() if probe not in matches), None):
            return exposed
        changing = {raw: data for raw in loose if (data := self._disk_data(raw)) is not None
                    and _has_pattern_lines(data)}
        for kept in _partial_rule_views(changing, (self.local_excludes,)):
            partial = {**rules, **{raw: changing[raw] for raw in kept}}
            matches = self._match_rules(self._view({}, set()), partial, probes)
            if exposed := next((raw for probe, raw in probes.items() if probe not in matches), None):
                return exposed
        return None

    def exposed(self, sources, probes, retained, carried):
        matches = self.ignore_matches(sources, retained, probes, carried)
        return next((raw for probe, raw in probes.items() if probe not in matches), None)

    def clean(self, sources, probes, retained, candidates, carried, *, repeat, loose=None):
        """One clean uses the rules present at its start. Re-check after removing its visible rules."""
        candidates = candidates - sources.ignores.keys() - sources.attrs.keys()
        if loose:
            candidates |= loose.ignores.keys() | loose.attrs.keys()
        while True:
            view = _with_loose_rules(sources, loose, candidates) if loose else sources
            choices = {b"./" + raw: raw for raw in sorted(candidates)}
            matches = self.ignore_matches(view, retained | candidates, {**probes, **choices}, carried)
            exposed = next((raw for probe, raw in probes.items() if probe not in matches), None)
            kept = {choices[probe] for probe in choices.keys() & matches}
            if exposed is not None or kept == candidates:
                return exposed, kept
            # Every further clean removes at least one rule before this loop
            # continues. The final view must also survive reopening the app.
            candidates = kept
            if not repeat:
                after = _with_loose_rules(sources, loose, kept) if loose else sources
                return self.exposed(after, probes, retained | kept, carried), kept

    def stash_outcomes(self, target, base, saved, untracked, retained, probes):
        """Project restored rules and the relevant untracked rules Git may restore even on conflict."""
        needed = _ignore_ancestors(probes)
        relevant_attrs = _attribute_ancestors(
            raw for raw in target.ignores.keys() | saved.ignores.keys() | untracked.ignores.keys()
            if self._applies(raw, needed))
        untracked = _RuleSources(
            {raw: entry for raw, entry in untracked.ignores.items() if self._applies(raw, needed)},
            {raw: entry for raw, entry in untracked.attrs.items()
             if raw == self.local_attributes or _fold_path(raw) in relevant_attrs},
        )
        for raw in untracked.ignores.keys() | untracked.attrs.keys():
            if raw in saved.ignores or raw in target.ignores or raw in retained or raw in target.attrs:
                raise ValueError(f"Stash would restore an untracked rule over {path_preview(raw)}")
        restored = dict(target.ignores)
        attrs = dict(target.attrs)
        # The same three-way overlay applies to attributes. Overlapping attrs
        # are uncertain only if a projected rule could actually consult them.
        for raw in base.attrs.keys() | saved.attrs.keys():
            before, incoming = base.attrs.get(raw), target.attrs.get(raw)
            update = saved.attrs.get(raw)
            relevant = raw == self.local_attributes or _fold_path(raw) in relevant_attrs
            if update == before or update == incoming or not relevant:
                continue
            if incoming != before:
                raise ValueError(f"Cannot project overlapping Git attribute changes at {path_preview(raw)}")
            if update is None:
                attrs.pop(raw, None)
            else:
                attrs[raw] = update

        overlapping = set()
        for raw in base.ignores.keys() | saved.ignores.keys():
            if not self._applies(raw, needed):
                continue
            before, update, incoming = base.ignores.get(raw), saved.ignores.get(raw), target.ignores.get(raw)
            if update == before or update == incoming:
                continue
            if incoming == before:
                if update is None:
                    restored.pop(raw, None)
                else:
                    restored[raw] = update
            elif before is None or incoming is None or update is None:
                raise ValueError(f"Stash rule changes conflict at {path_preview(raw)}")
            else:
                overlapping.add(raw)
        if overlapping:
            _check_attributes(self.git, overlapping, merging=True)
            for files in (target.attrs, base.attrs, saved.attrs, attrs):
                self._view(files, overlapping, merging=True)
            for raw in sorted(overlapping):
                restored[raw] = _merge_rule(self.git, raw, (target.ignores[raw], base.ignores[raw], saved.ignores[raw]),
                                            self.scratch)
        return _RuleSources(restored, attrs), untracked

    def partial_stash_exposure(self, source, restored, loose, probes, retained, carried):
        # checkout-index can leave an arbitrary subset of the third parent on
        # disk. Reset then cleans under those loose rules and the landing tree.
        # Check the same subsets over restored tracked rules for interruption.
        changing = set(loose.attrs)
        changing.update(raw for raw, entry in loose.ignores.items()
                        if self._present(raw, entry, self.local_excludes)
                        and _has_pattern_lines(self._data(raw, entry)))
        fixed = loose.ignores.keys() - changing
        global_rules = {self.local_excludes, self.local_attributes}
        if self.local_excludes:
            ancestors = _attribute_ancestors([self.local_excludes])
            global_rules.update(raw for raw in loose.attrs if _fold_path(raw) in ancestors)
        for kept in _partial_rule_views(changing, global_rules):
            for tracked in (source,) if restored == source else (source, restored):
                view = _with_loose_rules(tracked, loose, kept | fixed)
                if exposed := self.exposed(view, probes, retained, carried):
                    return exposed
        return None


def _fold_path(raw):
    return unicodedata.normalize("NFC", os.fsdecode(raw)).casefold()


def _rule_ancestors(raw, basename=b".gitignore"):
    parts = raw.split(b"/")[:-1]
    return (b"/".join((*parts[:depth], basename)) for depth in range(len(parts) + 1))


def _ignore_ancestors(probes):
    return {_fold_path(path) for probe in probes for path in _rule_ancestors(probe[2:])}


def _has_pattern_lines(data):
    # Only prune files made of blank lines and literal comments. Git, not this
    # predicate, interprets any pattern (including an escaped leading '#').
    return any(line and not line.startswith(b"#") for line in data.split(b"\n"))


def _partial_rule_views(paths, global_rules):
    """Reuse mask bits in sibling scopes; every ancestry gets all its subsets."""
    groups = {}
    for raw in sorted(paths):
        scope = "" if raw in global_rules else _fold_path(raw).rpartition("/")[0]
        groups.setdefault(scope, []).append(raw)
    slots, widths = {}, {}
    for scope, names in sorted(groups.items()):
        parent = scope.rpartition("/")[0]
        while parent and parent not in widths:
            parent = parent.rpartition("/")[0]
        start = widths.get(parent, 0)
        width = start + len(names)
        if (1 << width) > _PARTIAL_RULE_VIEW_LIMIT:
            raise ValueError(f"Cannot verify every partial stash rule state near {path_preview(names[0])}")
        widths[scope] = width
        slots.update((raw, 1 << (start + offset)) for offset, raw in enumerate(names))
    # Callers already check the extremes (none and all).
    for mask in range(1, (1 << max(widths.values(), default=0)) - 1):
        yield {raw for raw, bit in slots.items() if bit & mask}


def _with_loose_rules(source, loose, kept):
    return _RuleSources({**source.ignores, **{raw: entry for raw, entry in loose.ignores.items() if raw in kept}},
                        {**source.attrs, **{raw: entry for raw, entry in loose.attrs.items() if raw in kept}})


def _same_index_rules(source, skipped):
    return {raw: entry for raw, entry in skipped.items()
            if source.ignores.get(raw) == entry or source.attrs.get(raw) == entry}


def may_move_stash_paths(moving, other):
    """Cheap prune: an addition can cross directories; an edit can follow a rename."""
    return {b"A", b"D"} <= set(moving.values()) and (
        b"A" in other.values() or any(status in (b"M", b"T") and moving.get(raw) == b"D"
                                      for raw, status in other.items()))


def _folder_suffixes(raw):
    folder, _, _ = raw.rpartition(b"/")
    suffix = b""
    while folder:
        yield folder, suffix
        folder, _, leaf = folder.rpartition(b"/")
        suffix = leaf + (b"/" + suffix if suffix else b"")
    yield b"", suffix


def _relocated_additions(moving, other):
    """Bound possible directory remaps by deleted/added peers, without guessing Git's similarity or vote."""
    old, new = {}, {}
    for raw, status in moving.items():
        if status == b"D":
            for prefix, suffix in _folder_suffixes(raw):
                if prefix:
                    old.setdefault(prefix, set()).add(suffix)
        elif status == b"A":
            for prefix, suffix in _folder_suffixes(raw):
                new.setdefault(suffix, set()).add(prefix)
    for raw, status in other.items():
        if status == b"A":
            for prefix, _ in _folder_suffixes(raw):
                for suffix in sorted(old.get(prefix, ())):
                    for dest in sorted(new.get(suffix, ())):
                        if prefix != dest:
                            yield raw, prefix, (dest + b"/" if dest else b"") + raw[len(prefix) + 1:]


def _check_stash_moves(git, landing, stash, ref, probes, configured):
    pairs = ((ref, landing, stash.changes), (stash.tip, stash.changes, landing))
    pairs = [(tip, moving, other) for tip, moving, other in pairs if may_move_stash_paths(moving, other)]
    if not pairs:
        return
    ignore_names = _ignore_ancestors(probes)
    attr_names = {name.removesuffix(".gitignore") + ".gitattributes" for name in ignore_names}
    if configured[0]:
        attr_names.update(_attribute_ancestors([configured[0]]))

    def relevant_rule(raw):
        folded = _fold_path(raw)
        return folded in ignore_names or folded in attr_names or any(
            name and paths_overlap(raw, name) for name in configured)

    protected = {_fold_path(raw.rstrip(b"/")): raw for raw in probes.values()}
    ancestors = {}
    for name, raw in protected.items():
        parent = name
        while parent:
            ancestors.setdefault(parent, raw)
            parent = parent.rpartition("/")[0]
    directories = None
    for tip, moving, other in pairs:
        edited = next((raw for raw, status in other.items() if status in (b"M", b"T")
                       and moving.get(raw) == b"D"), None)
        if edited and (rule := next((raw for raw, status in moving.items()
                                    if status == b"A" and relevant_rule(raw)), None)):
            raise ValueError(f"Stash may carry an edit from {path_preview(edited)} through a rename "
                             f"to a rule such as {path_preview(rule)}")
        if b"A" not in other.values():
            continue
        if directories is None:
            setting = git("config", "--type=bool-or-str", "--get", "merge.directoryRenames", allow_missing=True)
            directories = setting.strip() != b"false"  # the default `conflict` may still write a relocated entry
        if directories:
            surviving = set()
            for origin, prefix, dest in _relocated_additions(moving, other):
                if prefix in surviving:
                    continue
                name = _fold_path(dest)
                hit = ancestors.get(name)
                if hit is None:
                    hit = next((protected[folder] for prefix, _ in _folder_suffixes(dest)
                                if (folder := _fold_path(prefix)) in protected), None)
                if hit is not None or relevant_rule(dest):
                    # The other side added under this directory; when it still
                    # exists on the moving side too, Git does not remap it.
                    if any(row.partition(b"\t")[2] == prefix and row.startswith(b"040000 tree ") for row in
                           literal_rows(git, ("ls-tree", "-zt", tip), [os.fsdecode(prefix)])):
                        surviving.add(prefix)
                        continue
                    effect = f"overwrite ignored path {path_preview(hit)}" if hit else "change a rule for ignored files"
                    raise ValueError(f"Stash may relocate {path_preview(origin)} to {path_preview(dest)} and {effect}")


def first_unignored(git, repo, refs, ignored, *, excludes, local_excludes, attributes, stash, landings, preclean,
                    dependencies, overwritten, skipped_rules, read_rule, before_stash=None, assisted=False,
                    merge_heads=None):
    """Check individually pinned future trees, with the stash applied to each actual landing alternative."""
    git_dir, tmp_root = _rule_scratch(git, repo)
    if local_excludes and excludes.resolve() != excludes:
        raise ValueError(f"Cannot project a linked excludes file {path_preview(local_excludes)}")

    probes = {b"./" + raw: raw for raw in ignored}
    if len(probes) != len(ignored):
        raise ValueError("Git gave incompatible kinds for one ignored path")
    local_attributes = attributes[1]
    retained = {raw for raw in ignored
                if raw in (local_excludes, local_attributes) or is_ignore_path(raw) or is_attribute_path(raw)}
    intermediate, visible_rules = preclean
    refs = tuple(dict.fromkeys(refs))
    head_ref = (merge_heads[0] if merge_heads else "HEAD") if assisted else ""
    trees = {ref: rule_sources(git, ref, local_excludes, local_attributes)
             for ref in dict.fromkeys((intermediate, *refs, head_ref)) if ref}
    check_rule_path_dependencies(git, repo, dependencies, trees)
    missing = _missing_sparse_rules(repo, skipped_rules) if assisted else set()
    with tempfile.TemporaryDirectory(prefix="ouroboros-ignores-", dir=tmp_root) as tmp:
        projection = _RuleProjection(git, Path(tmp), git_dir, read_rule, attributes, excludes, local_excludes)
        if assisted:
            head = trees[head_ref]
            needed = _ignore_ancestors(probes)
            participating = {raw for ref in refs for raw in head.ignores.keys() | trees[ref].ignores.keys()
                             if projection._applies(raw, needed) and head.ignores.get(raw) != trees[ref].ignores.get(raw)}
            if participating:
                # The disposable merge reads HEAD's tracked attributes, whereas
                # an ignored .gitattributes can change the live merge driver.
                projection._view(
                    head.attrs, participating,
                    merge_driver_independent=lambda paths: _one_sided_rule_edits(
                        git, merge_heads, head.ignores, [trees[ref].ignores for ref in refs], paths),
                )
        if before_stash is not None:
            if exposed := projection.before_stash_reset(probes, before_stash, retained, visible_rules, skipped_rules):
                return exposed
        survivors = visible_rules if before_stash is None else set()
        if stash:
            base, saved = (rule_sources(git, ref, local_excludes, local_attributes) for ref in (stash.base, stash.tip))
        if intermediate:
            source = trees[intermediate]
            skipped_rules = _same_index_rules(source, skipped_rules)
            exposed, survivors = projection.clean(source, probes, retained, survivors, skipped_rules, repeat=False)
            if exposed is not None:
                return exposed
        survivors = survivors - overwritten
        for ref in refs:
            source = trees[ref]
            carried = _same_index_rules(source, skipped_rules)
            exposed, kept = projection.clean(source, probes, retained, survivors, carried, repeat=True)
            if exposed is not None:
                return exposed
            if lost := carried.keys() & missing:
                # M0's private index cannot supply an unchanged sparse rule absent on disk.
                disk_rules = source._replace(ignores={raw: entry for raw, entry in source.ignores.items() if raw not in lost})
                if exposed := projection.exposed(disk_rules, probes, retained | kept, carried):
                    return exposed
            if not stash:
                continue
            _check_stash_moves(git, landings.get(ref, {}), stash, ref, probes, (local_excludes, local_attributes))
            restored, loose = projection.stash_outcomes(source, base, saved, stash.untracked, retained | kept, probes)
            # After a partial apply it resets tracked rules but can have restored
            # untracked rules, which are subject to the conflict cleanup.
            if loose.ignores or loose.attrs:
                exposed, _ = projection.clean(source, probes, retained, kept, carried, repeat=True, loose=loose)
                if exposed is not None:
                    return exposed
                if restored != source and (exposed := projection.exposed(restored, probes, retained | kept, carried)):
                    return exposed  # interrupted after tracked changes, before returning the third parent
                if exposed := projection.partial_stash_exposure(
                    source, restored, loose, probes, retained | kept, carried,
                ):
                    return exposed
                restored = _with_loose_rules(restored, loose, loose.ignores.keys() | loose.attrs.keys())
            if exposed := projection.exposed(restored, probes, retained | kept, carried):
                return exposed
    return None
