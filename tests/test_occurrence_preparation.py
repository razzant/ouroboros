"""References/callers start from admitted paths; source facts are prepared on demand.

The inventory boundary between path admission (containment, name, size) and
source-fact extraction lets the two token operations scan current sources under
their own deadline instead of first parsing the whole repository. Selector
ordering parses only the token-matched files. Definition, callees and symbols of one
name parse only sources whose current bytes can declare it, under the inventory's own
admission; they never store the map and load it only once their outlines could have paid
for that. A bounded inventory refresh keeps valid unvisited facts as disposable cache
only. Other outline operations keep their eager inventory (an explicit residual, witnessed
below).
"""
from __future__ import annotations

import dataclasses
import os
import pathlib
import sys
from collections import Counter
from types import SimpleNamespace

import pytest

from ouroboros import code_intelligence as ci
from ouroboros import code_navigation as nav
from ouroboros import code_occurrences as occ
from ouroboros.code_import_candidates import literal_branches
from ouroboros.tools import query_code as qc
from ouroboros.tools.query_code import _query_code
from ouroboros.tools.registry import ToolContext
from tests._workspace_git import git, git_repository


@pytest.fixture
def project(tmp_path):
    repo = git_repository(tmp_path / "repo", unborn=True)
    return repo, ToolContext(repo_dir=repo, drive_root=tmp_path / "data")


def write(repo, path, text):
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="")


def body(result):
    return result.split("\n\n", 1)[1] if "\n\n" in result else ""


def count_parses(monkeypatch, clock=None, cost=(0.0,)):
    """Count Python source-fact extractions; optionally charge them fake time (``cost[0]``)."""
    parsed, original = Counter(), ci._python_facts

    def python_facts(text, rel_path, **kwargs):
        parsed[str(rel_path)] += 1
        if clock is not None:
            clock[0] += cost[0]
        return original(text, rel_path, **kwargs)

    monkeypatch.setattr(ci, "_python_facts", python_facts)
    return parsed


def fake_clock(monkeypatch):
    clock = [0.0]
    timer = SimpleNamespace(monotonic=lambda: clock[0])
    for module in (ci, nav, occ, qc):
        monkeypatch.setattr(module, "time", timer)
    return clock


def _needle_project(repo, unrelated=0):
    write(repo, "a.py", "def needle():\n    return 1\n")
    write(repo, "b.py", "from a import needle\nneedle()\n")
    for index in range(unrelated):
        write(repo, f"pkg/unrelated{index}.py", "VALUE = 1\n")


def test_references_and_callers_parse_only_token_matched_sources(project, monkeypatch):
    repo, ctx = project
    _needle_project(repo, unrelated=30)
    parsed = count_parses(monkeypatch)
    refs = _query_code(ctx, "references", query="needle")
    assert "a.py:1:5" in body(refs) and "b.py:2:1" in body(refs), refs
    callers = _query_code(ctx, "callers", query="needle")
    assert body(callers).startswith("b.py:2:1 ") and "call?" in body(callers).splitlines()[0], callers
    assert "files: 32 selected, 32 text-scanned, 2 matched, 2 parsed" in callers, callers
    assert not parsed, parsed  # no inventory fact extraction before or during the scans
    ordered = _query_code(ctx, "callers", query="needle", path="a.py")
    assert parsed == Counter({"a.py": 1, "b.py": 1}), parsed  # facts for selector ordering only
    assert "1 outline declarations share this name; selected file a.py" in ordered, ordered
    assert "QUERY_CODE_TRUNCATED" not in ordered and "b.py:2:1" in body(ordered), ordered
    cache = ci.inventory_cache_path(repo, ctx.drive_root)
    assert not cache.exists(), "a path-only view must never be stored as indexed facts"
    parsed.clear()
    symbols = _query_code(ctx, "symbols")  # outlines without one name keep their eager inventory
    assert "a.py:1 function needle()" in symbols and sum(parsed.values()) == 32 and cache.exists()
    stored = cache.read_bytes()
    _query_code(ctx, "references", query="needle")
    _query_code(ctx, "callers", query="needle", path="a.py")
    assert cache.read_bytes() == stored  # nor may it overwrite the shared full-source cache


@pytest.mark.parametrize("op", ["references", "callers"])
def test_token_boundary_scan_only_runs_where_decoded_text_can_match(project, monkeypatch, op):
    repo, ctx = project
    query = "needle\ufffd"
    write(repo, "miss.txt", "This file contains no target.\n")
    write(repo, "partial.txt", f"sub{query} suffix\n")
    write(repo, "precise.txt", f"exact {query} token\n")
    (repo / "non_utf8.txt").write_bytes(b"text needle\xff token\n")
    (repo / "binary.txt").write_bytes(b"text needle\xff\0 token\n")
    scans, regex_module = [], occ.re

    def compile_pattern(expression):
        pattern = regex_module.compile(expression)

        def finditer(text):
            scans.append(text)
            return pattern.finditer(text)

        return SimpleNamespace(finditer=finditer)

    monkeypatch.setattr(occ, "re", SimpleNamespace(compile=compile_pattern, escape=regex_module.escape))
    result = _query_code(ctx, op, query=query, offset=0)
    assert "files: 5 selected, 4 text-scanned, 2 matched" in result, result
    assert "invalid UTF-8 replaced: 1" in result and "binary: 1" in result
    assert scans == [f"text {query} token\n", f"sub{query} suffix\n", f"exact {query} token\n"]
    assert "partial.txt:" not in result
    assert ("non_utf8.txt:1" in result and "precise.txt:1" in result) == (op == "references")


def test_cold_parse_cost_no_longer_starves_callers_under_the_same_deadline(project, monkeypatch):
    repo, ctx = project
    _needle_project(repo)
    write(repo, "c.py", "x = 1\n")
    clock, cost = fake_clock(monkeypatch), [16.0]
    parsed = count_parses(monkeypatch, clock, cost)  # three cold parses would exceed the 45 s budget
    callers = _query_code(ctx, "callers", query="needle")
    assert "QUERY_CODE_TRUNCATED" not in callers and "b.py:2:1" in body(callers), callers
    assert "3 text-scanned" in callers and clock[0] == 0.0
    # One outline name is parsed only where the bytes can declare it: b.py calls it, c.py
    # lacks it, and the name-field scan still runs inside the original budget.
    clock[0] = 0.0
    definition = _query_code(ctx, "definition", query="needle")
    assert "QUERY_CODE_TRUNCATED" not in definition and "\nlimits:" not in definition, definition
    assert body(definition) == "a.py:1 function needle() [outline]", definition
    assert "coverage: indexed=1, name_absent=1, name_not_declared=1" in definition, definition
    assert "3 text-scanned" in definition and parsed == Counter({"a.py": 1}) and clock[0] == 16.0, definition
    for op in ("symbols", "callees"):
        clock[0] = 0.0
        named = _query_code(ctx, op, query="needle")
        assert "QUERY_CODE_TRUNCATED" not in named and "\nlimits:" not in named and clock[0] == 16.0, named
    # Residual, explicit: an eager-outline operation still pays every cold parse first.
    clock[0] = 0.0
    impact = _query_code(ctx, "impact", query="needle")
    assert "QUERY_CODE_TRUNCATED" in impact and "wall budget hit" in impact, impact
    # Selector ordering spends the SAME deadline; rows survive a partial order, and the count says if it is partial.
    for cost[0], count in ((30.0, "1"), (50.0, "at least 1")):  # time for both matched outlines, or only for a.py
        clock[0] = 0.0
        ordered = _query_code(ctx, "callers", query="needle", path="a.py")
        assert "b.py:2:1" in body(ordered), ordered
        assert f"  · {count} outline declarations share this name; selected file a.py;" in ordered, ordered
        assert "import candidate ordering time limit; partial heuristic order" in ordered, ordered


def test_definition_outline_equals_the_eager_outline_where_the_scanner_cannot_read(project, monkeypatch):
    """Name preparation keeps the inventory's admission, not the 1 MiB scanner's."""
    repo, ctx = project
    _needle_project(repo, unrelated=30)
    write(repo, "ligature.py", "def ﬁx():\n    return 1\n")  # the AST name is NFKC: fix
    write(repo, "big.py", "def needle():\n    pass\n" + "#" * 1_500_000 + "\n")  # outline 2 MB, scan 1 MiB
    write(repo, "lib.min.js", "function needle(){ return 1 }\n")  # outlined; SEARCH_SKIP_GLOBS for the scanner
    write(repo, "other.js", "function unrelated(){ return 1 }\n")
    try:
        (repo / "alias.py").symlink_to("a.py")  # contained file link: the outline follows, the scanner never
        linked = True
    except OSError:
        linked = False
    parsed = count_parses(monkeypatch)

    def outline(result):
        return [row for row in body(result).splitlines() if row.endswith("[outline]")]

    def limits(result):
        return result.split("\nlimits: ", 1)[1].split("\n", 1)[0].split("; ")

    cache = ci.inventory_cache_path(repo, ctx.drive_root)
    cold = {query: _query_code(ctx, "definition", query=query) for query in ("needle", "fix")}
    assert parsed == Counter(dict.fromkeys(["a.py", "big.py", "ligature.py"] + ["alias.py"] * linked, 1)), parsed
    # Thirty unrelated modules, ligature.py and other.js cannot hold `needle`, b.py only calls it; nothing is cached.
    assert "name_absent=32, name_not_declared=1" in cold["needle"] and not cache.exists(), cold["needle"]
    assert outline(cold["fix"]) == ["ligature.py:1 function fix() [outline]"], cold["fix"]
    parsed.clear()
    eager = ci.build_code_inventory(repo, drive_root=ctx.drive_root)
    assert sum(parsed.values()) == 34 + linked and cache.exists()
    for query, result in cold.items():
        assert outline(result) == nav.inventory_view(eager, op="symbols", query=query).rows, (query, result)
    assert ["alias.py:1 function needle() [outline]"] * linked + [
        "big.py:1 function needle() [outline]", "lib.min.js:1 function function needle(){ return 1 } [outline]",
    ] == [row for row in outline(cold["needle"]) if not row.startswith("a.py")]
    assert {"excluded_name: 1", "oversized: 1"} <= set(limits(cold["needle"])), cold["needle"]
    # A stored map changes nothing for one name; current bytes still decide.
    parsed.clear()
    write(repo, "late.py", "class needle:\n    pass\n")
    warm = _query_code(ctx, "definition", query="needle", kind="class")
    assert body(warm) == "late.py:1 class class needle [outline]" and parsed["late.py"] == 1 and "b.py" not in parsed, warm
    write(repo, "late.py", "class other:\n    pass\n")
    assert not body(_query_code(ctx, "definition", query="needle", kind="class")) and parsed["late.py"] == 1
    # Cold and without tree-sitter, the Python outline remains and only a JavaScript
    # file able to hold the name is disclosed as lacking an outline.
    cache.unlink()
    monkeypatch.setattr(ci, "_ts_parser", lambda grammar: None)
    bare = _query_code(ctx, "definition", query="needle", lang="javascript")
    assert not body(bare) and "name_absent=1" in bare and "structural_unavailable:javascript: 1" in limits(bare), bare
    assert outline(_query_code(ctx, "definition", query="needle", lang="python")) == [
        row for row in outline(cold["needle"]) if not row.startswith("lib.min.js")]


def test_every_declared_name_keeps_the_rows_and_order_of_the_whole_outline(project):
    """Skipping a source that cannot declare a name may neither lose nor reorder one of its rows."""
    repo, _ctx = project
    write(repo, "a.py", "LIMIT = OTHER = 1\nTYPED: int = 2\nlower = 3\n\n\nclass Box:\n    LIMIT = 4\n\n    def run(self):\n"
                        "        return run()\n\n    async def wait(self):\n        return LIMIT\n\n\ndef run():\n"
                        "    def run():\n        pass\n    return Box().run()\n")
    write(repo, "joined.py", "def \\\n        run(): pass\nclass\\\r\n\tBox: pass\nif 1:LIMIT=1;OTHER=2\n")
    write(repo, "wide.py", "def ﬁx(): return 𝐫𝐮𝐧()\nclass 𝐁𝐨𝐱: pass\n𝐋𝐈𝐌𝐈𝐓 = 1\n")  # AST names are NFKC
    write(repo, "uses.py", "from a import LIMIT_A, run\nrun(); Box = fix = run\nprerun = runner = wait = 1\n")
    write(repo, "broken.py", "def run(:\n    run()\n")
    write(repo, "hidden.py", "def\u200bfix(): pass\n")  # shown as `def fix`, refused by Python
    (repo / "latin.py").write_bytes(b"def run(): return 1  # \xe9\n")
    write(repo, "web.js", "const run = () => fix();\nclass Box { run() { return LIMIT } }\nfunction fix(){ run(); }\n")
    write(repo, "svc.go", "package main\n\nfunc run() int { return fix() }\n")
    whole = ci.build_code_inventory(repo)
    assert whole.to_json() == dataclasses.asdict(whole)
    names = sorted({symbol.name for file in whole.files for symbol in file.symbols})
    assert {"LIMIT", "OTHER", "TYPED", "Box", "run", "wait", "fix"} <= set(names), names
    for name in [*names, "lower", "prerun", "missing"]:
        one = ci.build_code_inventory(repo, name=name)
        assert {file.path: file.disposition for file in one.files}["uses.py"] in ci.NAME_MISSES, name
        for op in ("symbols", "definition", "callees"):
            expected, got = (nav.inventory_view(view, op=op, query=name) for view in (whole, one))
            assert got.rows == expected.rows and got.incomplete == expected.incomplete, (op, name)
            if op != "callees":  # a syntax error limits the answer only where the text declares the name
                broken = [limit.split(";")[0] for view in (expected, got) for limit in view.limits
                          if limit.startswith("syntax errors")]
                assert broken == ["syntax errors: 2"] + ["syntax errors: 1"] * (name in {"run", "fix"}), (op, name)


def test_one_query_admits_and_reads_a_source_only_as_often_as_it_uses_it(project, monkeypatch):
    repo, ctx = project
    _needle_project(repo, unrelated=12)
    _query_code(ctx, "digest")  # a stored map: outlining a.py costs less than loading it, and no name may replace it
    cache = ci.inventory_cache_path(repo, ctx.drive_root)
    stored, seen = cache.read_bytes(), Counter()

    def count(module, attribute, position=0):
        original = getattr(module, attribute)

        def counted(*args, **kwargs):
            seen[attribute, pathlib.PurePath(args[position]).name] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(module, attribute, counted)

    count(qc, "_visible_file", 2)
    count(ci.work_domain, "settle")
    count(ci.work_domain, "read_bytes")
    count(ci, "load_cached_inventory")
    # (admissions, reads) of the declaring a.py, of b.py that only calls the name, and of a source without it:
    # one admission in the walk, one before facts are shown, one right before each occurrence read.
    for op, expected in {
        "references": ((2, 1), (2, 1), (2, 1)), "callers": ((2, 1), (2, 1), (2, 1)),
        "definition": ((3, 2), (2, 2), (1, 1)), "callees": ((3, 2), (1, 1), (1, 1)), "symbols": ((2, 1), (1, 1), (1, 1)),
    }.items():
        seen.clear()
        assert ("b.py:2:1" if op == "callers" else "a.py:1") in _query_code(ctx, op, query="needle")
        used = tuple((seen["_visible_file", name], seen["read_bytes", name]) for name in ("a.py", "b.py", "unrelated7.py"))
        assert used == expected, (op, used)
        # Each admission resolves its path once and containment once more; the root is not resolved per file.
        assert seen["settle", "unrelated7.py"] == expected[2][0] + 1 and seen["settle", repo.name] < 12, (op, seen)
        assert not any(key[0] == "load_cached_inventory" for key in seen) and cache.read_bytes() == stored, op


def test_only_branches_that_enclose_the_name_are_walked(project, monkeypatch):
    """Rows keep slots, hints, enclosing names and order; unrelated syntax is parsed but not visited."""
    repo, ctx = project
    filler = "".join(f"def filler{index}(value):\n    return [value + {index}, other(value)]\n" for index in range(100))
    write(repo, "a.py", "from needle import needle\n" + filler + "class Box:\n    def needle(self, box):\n"
                        "        box.needle(needle(1), 'needle', needles)\n" + filler + "needle = needle  # needle\n")
    visited, original = [], occ.is_import_node
    monkeypatch.setattr(occ, "is_import_node", lambda node, language: visited.append(node.type) or original(node, language))
    call, assignment = " |         box.needle(needle(1), 'needle', needles)", " | needle = needle  # needle"
    callers = ["a.py:204:13 attribute.attribute call? in Box / needle" + call,
               "a.py:204:20 call.function call? in Box / needle" + call]
    assert body(_query_code(ctx, "references", query="needle")).splitlines() == [
        "a.py:1:6 dotted_name import? | from needle import needle",
        "a.py:1:20 dotted_name import? | from needle import needle",
        "a.py:203:9 function_definition.name def? in Box / needle |     def needle(self, box):",
        *callers, "a.py:204:32 string in Box / needle" + call,
        "a.py:405:1 assignment.left" + assignment, "a.py:405:10 assignment.right" + assignment,
        "a.py:405:20 text" + assignment]
    assert body(_query_code(ctx, "callers", query="needle")).splitlines() == callers
    assert len(visited) < 100, len(visited)  # both answers together; one full walk is thousands


def test_a_pruned_walk_reaches_every_node_spelled_like_the_name():
    """Also a node that starts inside an earlier, overlapping spelling, which the linear pass does not list."""
    for grammar, source in {
        "cpp": "void a::a::a() { aa(aaa, \"aaaa\"); }\n",
        "javascript": "function aa(){ return `$$${aaa.aa}` + \"a\\n\\n\\n\" + a.a.a }\n",
        "rust": "fn a() { a::a::a(); a; aa!(a a a) }\n",
    }.items():
        raw = source.encode()
        root = ci._ts_parser(grammar).parse(raw).root_node

        def walk(branches):
            stack, seen = [root], []
            while stack:
                node = stack.pop()
                seen.append((node.text, node.start_byte, node.type))
                stack.extend(branches(node))
            return seen

        whole = walk(literal_branches(raw, None))
        spellings = {node[0] for node in whole} - {b""}
        pruned = {spelled: walk(literal_branches(raw, spelled.decode())) for spelled in spellings}
        for spelled, reached in pruned.items():
            assert [node for node in reached if node[0] == spelled] == [node for node in whole if node[0] == spelled]
        assert min(map(len, pruned.values())) < len(whole) / 2, grammar
    dense, name = b"a" * 1_000_000, "a" * 1000
    branches = literal_branches(dense, name)  # listing every start would take 8 MB and a billion comparisons
    kept = [sys.getsizeof(cell.cell_contents) for cell in branches.__closure__]
    assert max(kept) < 100_000, kept


def test_a_file_without_the_name_is_read_once_only_for_that_very_name(project, monkeypatch):
    repo, ctx = project
    _needle_project(repo)
    write(repo, "c.py", "def other():\n    pass\n")
    (repo / "late.js").write_bytes(b"// text\n" * 600 + b"\0\n")  # past the inventory's binary probe, not the scan's
    result = _query_code(ctx, "definition", query="needle")
    assert "coverage: indexed=1, name_absent=1, name_not_declared=2" in result and "binary: 1" in result, result
    prepared, reads, original = ci.build_code_inventory(repo, name="needle"), Counter(), ci.work_domain.read_bytes

    def counted(path, **kwargs):
        reads[path.name] += 1
        return original(path, **kwargs)

    monkeypatch.setattr(ci.work_domain, "read_bytes", counted)
    for query, found, again in (("needle", "a.py", 0), ("other", "c.py", 1)):  # a miss of one name says nothing of another
        reads.clear()
        scan = occ.scan_occurrences(prepared, query, mode="definition")
        assert [row.path for row in scan.rows] == [found] and reads["c.py"] == again, query
        assert scan.limits == {"binary": 1} and scan.files_scanned == 3, query


@pytest.mark.parametrize("name", ["", "inside"])
@pytest.mark.parametrize("fails", [False, True])
def test_a_path_that_moves_during_its_read_is_admitted_again(project, monkeypatch, fails, name):
    """No facts for a path that has left the tree since, and no repeated read through it."""
    repo, _ctx = project
    outside = repo.parent / "outside.py"
    for path in (outside, repo / "moved.py", repo / "stays.py"):
        path.write_text("def inside(): pass\n", encoding="utf-8")
    try:
        (repo.parent / "probe").symlink_to(outside)
    except OSError:
        pytest.skip("host cannot create symlinks")
    reads, original = Counter(), ci.work_domain.read_bytes

    def racing(path, **kwargs):
        reads[path.name] += 1
        raw = original(path, **kwargs)
        if path.name == "moved.py":
            path.unlink()
            path.symlink_to(outside)
        if fails and reads[path.name] == 1:
            raise OSError("interrupted")
        return raw

    monkeypatch.setattr(ci.work_domain, "read_bytes", racing)
    moved, stays = ci.build_code_inventory(repo, name=name).files
    assert (moved.path, moved.disposition, moved.symbols) == ("moved.py", "path_escape", []) and reads["moved.py"] == 1
    assert [symbol.name for symbol in stays.symbols] == ["inside"] and reads["stays.py"] == 1 + fails


@pytest.mark.parametrize("refused", [False, True])
def test_a_failed_read_is_repeated_only_while_its_view_admits_the_file(project, monkeypatch, refused):
    """The parser reads such a file once more; one refused by then leaves the walk's anonymous note and no map."""
    repo, ctx = project
    _needle_project(repo)
    reads, original = Counter(), ci.work_domain.read_bytes

    def interrupted(path, **kwargs):
        reads[path.name] += 1
        if path.name == "a.py" and reads["a.py"] == 1:
            raise OSError("interrupted")
        return original(path, **kwargs)

    monkeypatch.setattr(ci.work_domain, "read_bytes", interrupted)
    view = ci.build_code_inventory(repo, drive_root=ctx.drive_root,
                                   path_allowed=lambda path: not (refused and path.name == "a.py" and reads["a.py"]))
    assert reads == Counter({"a.py": 2 - refused, "b.py": 1}), reads
    assert [file.path for file in view.files] == ["a.py"] * (not refused) + ["b.py"]
    assert view.enumeration_limits == ["enumeration_entries_not_admitted"] * refused
    assert ci.inventory_cache_path(repo, ctx.drive_root).exists() == (not refused)


def test_a_source_refused_after_the_walk_is_never_read_or_shown(project, monkeypatch):
    repo, ctx = project
    _needle_project(repo)
    write(repo, "ouroboros/domains.toml", "[modules]\n")
    write(repo, "pkg/listed.txt", "plain\n")
    admitted, asked, reads, original = qc._visible_file, Counter(), Counter(), ci.work_domain.read_bytes
    granted = [1]

    def revoked(ctx, root, rel, *rest):
        asked[rel] += 1
        return admitted(ctx, root, rel, *rest) and (asked[rel] <= granted[0] or (root / rel).is_dir())

    def counted(path, **kwargs):
        reads[path.name] += 1
        return original(path, **kwargs)

    monkeypatch.setattr(qc, "_visible_file", revoked)
    monkeypatch.setattr(ci.work_domain, "read_bytes", counted)
    refs = _query_code(ctx, "references", query="needle")
    assert not body(refs) and "policy excluded: 4" in refs and not reads, refs
    asked.clear()
    symbols = _query_code(ctx, "symbols", query="needle")  # facts read after the walk are admitted again
    assert not body(symbols) and "a.py" not in symbols, symbols
    for policy, count in ((admitted, 1), (revoked, 0)):  # module_map prints the listed names themselves
        asked.clear()
        monkeypatch.setattr(qc, "_visible_file", policy)
        listing = _query_code(ctx, "architecture", query="module_map pkg", root="system_repo")
        assert f"pkg ({count} file(s))" in listing and ("pkg/listed.txt" in listing) == bool(count), listing
    granted[0] = 2
    asked.clear()
    reads.clear()
    callers = _query_code(ctx, "callers", query="needle", path="a.py")  # scanned while open: not read again to rank it
    assert body(callers).startswith("b.py:2:1 ") and reads["b.py"] == 1, (callers, reads)
    assert "  · at least 0 outline declarations share this name; selected file a.py;" in callers, callers


@pytest.mark.parametrize("loss", ["refused", "deleted"])
def test_a_file_lost_between_its_scan_and_the_ordering_leaves_a_lower_bound(project, monkeypatch, loss):
    """Its rows stay, scanned while it was there; the declaration count and the order admit, without naming it,
    that they lack its outline."""
    repo, ctx = project
    _needle_project(repo)
    write(repo, "c.py", "def needle():\n    return needle()\n")
    whole = _query_code(ctx, "callers", query="needle", path="a.py")
    assert "  · 2 outline declarations share this name; selected file a.py;" in whole, whole
    assert "\nlimits:" not in whole, whole
    scan, admitted, refused = nav.scan_occurrences, qc._visible_file, set()

    def losing(*args, **kwargs):
        found = scan(*args, **kwargs)
        if loss == "refused":
            refused.add("c.py")
        else:
            (repo / "c.py").unlink()
        return found

    monkeypatch.setattr(nav, "scan_occurrences", losing)
    monkeypatch.setattr(qc, "_visible_file", lambda ctx, root, rel, *rest: (
        rel not in refused and admitted(ctx, root, rel, *rest)))
    partial = _query_code(ctx, "callers", query="needle", path="a.py")
    assert body(partial) == body(whole) and body(whole).splitlines()[1].startswith("c.py:2:12 "), partial
    assert "  · at least 1 outline declarations share this name; selected file a.py;" in partial, partial
    assert [line for line in partial.splitlines() if line.startswith("limits:")] == [
        "limits: ordering lacks 1 unavailable file(s); partial heuristic order"], partial


@pytest.mark.parametrize(("cut", "count"), [("", "3"), ("scan", "at least 2"), ("walk", "at least 1")])
def test_the_declaration_count_says_what_it_covers_and_when_token_hits_are_partial(project, monkeypatch, cut, count):
    """Exact only for outlined files with a token hit; a row cap or a walk limit ahead of some leaves a lower bound."""
    repo, ctx = project
    _needle_project(repo)
    write(repo, "c.py", "def needle():\n    return needle()\n")
    write(repo, "d.py", "def needle():\n    pass\n")
    write(repo, "lib.min.js", "function needle(){ return 1 }\n")  # an outline has it, the scan skips it by name
    if cut == "scan":
        scan = nav.scan_occurrences
        monkeypatch.setattr(nav, "scan_occurrences", lambda *args, **kwargs: scan(*args, max_rows=1, **kwargs))
    elif cut == "walk":
        monkeypatch.setattr(ci, "_MAX_ENUMERATION_PATHS", 2)
    answer = _query_code(ctx, "callers", query="needle", path="a.py")
    assert (f"  · {count} outline declarations share this name; selected file a.py; "
            "count covers outlined token-hit files only\n") in answer, answer
    assert ("QUERY_CODE_TRUNCATED" in answer) == bool(cut) == ("excluded_name: 1" not in answer), answer


@pytest.mark.parametrize("op", ["symbols", "architecture"])
def test_a_refusal_is_said_and_an_empty_folder_stays_complete(project, monkeypatch, op):
    """An empty answer about a file lost after the walk, or about a folder refused itself or by its parent, must
    differ from one about an empty folder, and must not name the file."""
    repo, ctx = project
    write(repo, "ouroboros/domains.toml", "[modules]\n")
    write(repo, "pkg/sub/listed.py", "def needle(): pass\n")
    (repo / "empty").mkdir()
    admitted, asked = qc._visible_file, Counter()

    def revoked(ctx, root, rel, *rest):
        asked[rel] += 1
        return admitted(ctx, root, rel, *rest) and (asked[rel] == 1 or (root / rel).is_dir())

    def closed(folder):
        return lambda ctx, root, rel, *rest: rel != folder and admitted(ctx, root, rel, *rest)

    for folder, policy in (("pkg/sub", admitted), ("pkg/sub", revoked), ("empty", revoked),
                           ("pkg/sub", closed("pkg/sub")), ("pkg/sub", closed("pkg"))):
        asked.clear()
        monkeypatch.setattr(qc, "_visible_file", policy)
        answer = _query_code(ctx, op, path=folder) if op == "symbols" else _query_code(
            ctx, op, query=f"module_map {folder}", root="system_repo")
        lost = folder != "empty" and policy is not admitted
        assert ("enumeration_entries_not_admitted" in answer) == lost, answer
        assert ("listed.py" in answer) == (policy is admitted), answer
        if op == "architecture":  # module_map also says in words that a listing is complete
            assert ("(enumeration complete)" in answer) == (folder == "empty"), answer
            assert ("QUERY_CODE_TRUNCATED" in answer) == lost, answer


def test_a_folder_that_cannot_be_listed_is_not_an_empty_one(tmp_path, monkeypatch):
    """Both filesystem walks say that they missed one, without its name, and their counts become lower bounds."""
    plain = tmp_path / "plain"  # no Git here: the inventory walks the folders itself
    for path in ("a.py", "locked/b.py"):
        write(plain, path, "def needle(): pass\n")
    ctx, listing = ToolContext(repo_dir=plain, drive_root=tmp_path / "data"), os.scandir

    def denied(path="."):
        if os.path.basename(str(path)) == "locked":
            raise PermissionError(13, "listing denied", str(path))
        return listing(path)

    for op, query, note in (("symbols", "needle", "limits: directory_read_error; "),
                            ("structural", "FunctionDef", "structural_limit: directory_read_error=1")):
        whole = _query_code(ctx, op, query=query)
        assert "locked/b.py:1" in body(whole) and "read_error" not in whole, whole
        with monkeypatch.context() as unreadable:
            unreadable.setattr(os, "scandir", denied)
            partial = _query_code(ctx, op, query=query)
        assert "a.py:1" in body(partial) and "locked" not in partial, partial
        assert note in partial and "1 of at least 1" in partial, partial


def test_an_unsettled_read_is_never_a_missing_map_or_source(project, monkeypatch):
    """``WorkDomainUnsettled`` is an ``OSError``: whichever read beside a stored map meets it, the tool says so."""
    repo, ctx = project
    _needle_project(repo)
    _query_code(ctx, "digest")
    domain, asked, fails = ci.work_domain, [0], [0]

    def failing(original):
        def read(*args, **kwargs):
            asked[0] += 1
            if asked[0] == fails[0]:
                raise domain.WorkDomainUnsettled("exit unconfirmed")
            return original(*args, **kwargs)
        return read

    for name in ("kind", "exists", "is_file", "is_dir", "read_bytes", "run"):
        monkeypatch.setattr(domain, name, failing(getattr(domain, name)))
    for options in (dict(op="digest", path="a.py"), dict(op="symbols", query="needle"),
                    dict(op="callers", query="needle", path="a.py")):
        asked[0] = fails[0] = 0
        assert "a.py" in _query_code(ctx, **options)
        for fails[0] in range(1, asked[0] + 1):
            asked[0] = 0
            assert "QUERY_CODE_ERROR: WorkDomainUnsettled" in _query_code(ctx, **options), (options, fails)


def test_an_edit_that_keeps_size_and_time_changes_every_answer(project):
    repo, ctx = project
    _needle_project(repo)
    _query_code(ctx, "digest")
    source = repo / "a.py"
    before = source.stat()
    write(repo, "a.py", "def noodle():\n    return 1\n")
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = source.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    write(repo, "late.py", "from a import noodle\n")  # a file the stored map has never seen
    for op in ("symbols", "definition", "references", "relevant_files", "impact"):
        assert "a.py" in body(_query_code(ctx, op, query="noodle")), op
        assert "a.py:" not in body(_query_code(ctx, op, query="needle")), op
    for op in ("references", "relevant_files", "impact"):
        assert "late.py" in body(_query_code(ctx, op, query="noodle late")
                                 if op == "relevant_files" else _query_code(ctx, op, query="noodle")), op


def test_the_map_is_rewritten_once_a_hundredth_of_its_outlined_source_differs(project, monkeypatch):
    """One edit in a large tree is outlined again by each query; rewriting the whole map for it costs more."""
    repo, ctx = project
    for index in range(200):
        write(repo, f"m{index:03}.py", f"def name{index:03}():\n    pass\n")
    write(repo, "notes.txt", "no outline, however large\n" * 40_000)  # weighs nothing: a map saves no parse of it
    _query_code(ctx, "digest")
    cache = ci.inventory_cache_path(repo, ctx.drive_root)
    stored, parsed = cache.read_bytes(), count_parses(monkeypatch)

    def ranked(query):
        return body(_query_code(ctx, "relevant_files", query=query))

    with monkeypatch.context() as moved:
        moved.setattr(ci, "_git_head", lambda root: "another commit")  # nobody reads the stored head
        assert "m007.py" in ranked("name007") and not parsed and cache.read_bytes() == stored
        write(repo, "m000.py", "def edited0():\n    pass\n")
        assert "m000.py" in ranked("edited0") and "m000.py" not in ranked("name000")
    assert parsed == Counter({"m000.py": 2}) and cache.read_bytes() == stored
    (repo / "m001.py").unlink()  # the second of two hundred: a deletion wears the map like an edit
    assert "m001.py" not in ranked("name001") and cache.read_bytes() != stored
    parsed.clear()
    assert "m000.py" in ranked("edited0") and not parsed
    assert "m001.py" not in {file.path for file in ci.load_cached_inventory(repo, ctx.drive_root).files}


@pytest.mark.parametrize("reach", [20_000, 5])
def test_a_cut_pass_keeps_every_new_outline_and_a_complete_one_waits_for_a_hundredth(project, monkeypatch, reach):
    """Slow outlines below a hundredth are kept from a pass cut by time and from the one that finishes its work, for
    new files and for edits to a complete map, or later passes would spend their time on them again; from then on
    small changes leave the map alone."""
    repo, ctx = project
    write(repo, "a.py", "def large():\n    pass\n" + "#" * 100_000 + "\n")
    for index in range(4):
        write(repo, f"b{index}.py", f"def small{index}():\n    pass\n")
    write(repo, "c.txt", "beyond the shorter walk\n")
    monkeypatch.setattr(ci, "_MAX_ENUMERATION_PATHS", reach)
    clock, cost = fake_clock(monkeypatch), [30.0]  # the second outline of a pass meets its 45 s limit
    parsed = count_parses(monkeypatch, clock, cost)

    def digest():
        clock[0] = 0.0
        answer = _query_code(ctx, "digest")
        assert ("enumeration_entry_limit" in answer) == (reach == 5), answer
        return answer

    assert ["inventory_time_limit" in digest() for _ in range(3)] == [True, True, False]
    kept = {file.path: file for file in ci.load_cached_inventory(repo, ctx.drive_root).files}
    assert [symbol.name for symbol in kept["b3.py"].symbols] == ["small3"]  # the only outline of the third, complete answer
    assert "small3" in digest() and parsed == Counter(["a.py", "b0.py", "b1.py", "b2.py", "b3.py"]), parsed
    parsed.clear()
    for index in range(3):  # the map is complete now, and one pass has time for two of these
        write(repo, f"b{index}.py", f"def edited{index}():\n    pass\n")
    assert ["inventory_time_limit" in digest() for _ in range(3)] == [True, False, False]
    assert parsed == Counter(["b0.py", "b1.py", "b2.py"]), parsed
    cache = ci.inventory_cache_path(repo, ctx.drive_root)
    stored = cache.read_bytes()
    write(repo, "b3.py", "def edited3():\n    pass\n")
    assert all("edited3" in digest() for _ in range(2)) and parsed["b3.py"] == 2 and cache.read_bytes() == stored


def test_a_map_that_cannot_be_sized_costs_only_its_facts(project, monkeypatch):
    """The map is optional: collected between two looks or with its metadata refused, it leaves a narrow view its
    answer, outlined anew. A path to it that could not be settled is no such absence."""
    repo, ctx = project
    write(repo, "a.py", "def needle():\n    return 1\n" + "#" * 4_000 + "\n")  # large enough to load the map for it
    asked = [dict(op="digest", path="a.py"), dict(op="symbols", query="needle")]
    fresh = [_query_code(ctx, **options) for options in asked]
    _query_code(ctx, "digest")
    cache, original = ci.inventory_cache_path(repo, ctx.drive_root), pathlib.Path.stat
    stored, parsed = cache.read_bytes(), count_parses(monkeypatch)

    def collected(path, **kwargs):
        facts = original(path, **kwargs)
        if path == cache:
            path.unlink()
        return facts

    def refused(path, **kwargs):
        if path == cache:
            raise PermissionError(13, "metadata refused")
        return original(path, **kwargs)

    for stat, outlined in ((original, 0), (collected, 1), (refused, 1)):
        for options, answer in zip(asked, fresh):
            cache.write_bytes(stored)
            parsed.clear()
            with monkeypatch.context() as metadata:
                metadata.setattr(pathlib.Path, "stat", stat)
                assert _query_code(ctx, **options) == answer, (stat.__name__, options)
            assert parsed["a.py"] == outlined, (stat.__name__, options)

    def unsettled(*_args):
        raise ci.work_domain.WorkDomainUnsettled("exit unconfirmed")

    monkeypatch.setattr(ci, "inventory_cache_path", unsettled)
    for options in asked:
        assert "QUERY_CODE_ERROR: WorkDomainUnsettled: exit unconfirmed" in _query_code(ctx, **options), options


def test_a_small_view_is_outlined_without_loading_a_large_map(project, monkeypatch):
    """A view is weighed by the bytes it outlines: two small files are outlined anew, a large one is taken from the map."""
    repo, ctx = project
    write(repo, "large/gen.py", "".join(f"def generated_name_{index:05}():\n    pass\n" for index in range(12_000)))
    write(repo, "large/absent.py", "def absent():\n    pass\n")
    git(repo, "add", "large/absent.py")
    (repo / "large/absent.py").unlink()  # Git still lists it, before the large file
    for name in ("one", "two"):
        write(repo, f"few/{name}.py", f"def {name}():\n    pass\n")
    scoped = [("symbols", "", "few/one.py"), ("digest", "", "few"), ("relevant_files", "two", "few")]
    before = [_query_code(ctx, op, query=query, path=path) for op, query, path in scoped]
    _query_code(ctx, "digest")
    cache = ci.inventory_cache_path(repo, ctx.drive_root)
    stored, parsed, loaded, original = cache.read_bytes(), count_parses(monkeypatch), [], ci._file_from_json
    assert 1_000_000 < len(stored) < 10_000_000
    monkeypatch.setattr(ci, "_file_from_json", lambda raw: loaded.append(raw["path"]) or original(raw))
    assert [_query_code(ctx, op, query=query, path=path) for op, query, path in scoped] == before
    assert parsed == Counter({"few/one.py": 3, "few/two.py": 2}) and not loaded
    parsed.clear()
    for options in (dict(op="digest", path="large"), dict(op="symbols", query="generated_name_00001")):
        loaded.clear()
        assert "large/gen.py" in body(_query_code(ctx, **options)) and loaded and not parsed, options
    # A whole pass that stops early must still keep the facts of the files it did not reach.
    monkeypatch.setattr(ci, "_MAX_ENUMERATION_PATHS", 1)
    assert "few/one.py" in _query_code(ctx, "digest") and cache.read_bytes() == stored


def test_path_only_views_equal_parsed_views_with_admission_and_ordering(project):
    repo, ctx = project
    write(repo, "lib/a.py", "def needle():\n    return 1\n")
    write(repo, "use.py", "from lib.a import needle\nneedle()\n")
    write(repo, "other.py", "def needle():\n    pass\nneedle()\n")
    write(repo, "notes.md", "needle is documented here\n")
    write(repo, "api_token.json", '{"needle": "fixture"}\n')  # sensitive by name: never read
    write(repo, "big.py", "needle()\n" + "#" * 1_500_000 + "\n")  # beyond the scan size limit
    (repo / "blob.py").write_bytes(b"needle()\n\x00binary\n")
    protected = repo / "oracle.py"
    write(repo, "oracle.py", "needle()\n")
    for op in ("references", "callers"):
        for selector in ("", "lib/a.py"):
            views = [nav.inventory_view(ci.build_code_inventory(repo, parse=parse, exclude_paths=[protected]),
                                        op=op, query="needle", path=selector) for parse in (True, False)]
            parsed, paths = views
            assert paths.rows == parsed.rows and paths.limits == parsed.limits, (op, selector)
            assert paths.notes == parsed.notes and paths.incomplete == parsed.incomplete
            assert not any(path in "\n".join(paths.rows) for path in ("api_token", "big.py", "blob.py", "oracle"))
            assert {"sensitive: 1", "oversized: 1", "binary: 1"} <= set(paths.limits), paths.limits
    ordered = nav.inventory_view(ci.build_code_inventory(repo, parse=False), op="callers", query="needle",
                                 path="lib/a.py")
    assert [row.split(":")[0] for row in ordered.rows][:2] == ["use.py", "other.py"], ordered.rows
    assert ("2 outline declarations share this name; selected file lib/a.py; "
            "count covers outlined token-hit files only") in ordered.notes


def test_missing_grammar_parses_current_python_calls_without_text_callers(project, monkeypatch):
    repo, ctx = project
    write(repo, "a.py", "def needle():\n    return 1\n")
    write(repo, "b.py", "import a\n\n\ndef run():\n    return a.needle()\n")
    write(repo, "c.py", "# needle() is only mentioned here\nTEXT = 'needle()'\n")
    write(repo, "broken.py", "def needle(:\n    needle()\n")
    monkeypatch.setattr(ci, "_ts_parser", lambda grammar: None)
    inventory = ci.build_code_inventory(repo, parse=False)
    assert {file.path: file.disposition for file in inventory.files} == dict.fromkeys(
        ("a.py", "b.py", "broken.py", "c.py"), "not_parsed")
    scan = occ.scan_occurrences(inventory, "needle", mode="callers")
    assert [(row.path, row.line, row.slot, row.enclosing) for row in scan.rows] == [
        ("b.py", 5, "ast.Call.func", "run")]
    assert "python ast local calls" in scan.methods and not scan.incomplete
    assert scan.limits["syntax error (no Python AST calls)"] == 1
    full = occ.scan_occurrences(ci.build_code_inventory(repo), "needle", mode="callers")
    assert [row.render() for row in full.rows] == [row.render() for row in scan.rows]
    result = _query_code(ctx, "callers", query="needle")
    assert body(result).splitlines() == ["b.py:5 ast.Call.func call? in run |     return a.needle()"], result


def test_bounded_refresh_keeps_unvisited_cache_entries_as_disposable_facts(project, monkeypatch):
    repo, ctx = project
    data = ctx.drive_root
    for name in ("a.py", "b.py", "c.py"):
        write(repo, name, f"def {name[0]}_needle():\n    pass\n")
    full = ci.build_code_inventory(repo, drive_root=data)
    with monkeypatch.context() as bounded:
        bounded.setattr(ci, "_MAX_ENUMERATION_PATHS", 1)
        partial = ci.build_code_inventory(repo, drive_root=data)
    assert [f.path for f in partial.files] == ["a.py"]  # returned rows: only what this refresh saw
    assert any(note.startswith("enumeration_entry_limit") for note in partial.enumeration_limits)
    stored = ci.load_cached_inventory(repo, data)
    assert stored.files == full.files and stored.coverage == full.coverage  # unvisited tail retained
    calls, original = [], ci._file_fact

    def counted(root, path, **reuse):
        calls.append(path.name)
        return original(root, path, **reuse)

    monkeypatch.setattr(ci, "_file_fact", counted)
    again = ci.build_code_inventory(repo, drive_root=data)
    assert calls == [] and again.files == full.files  # baseline reparsed b.py and c.py here
    with monkeypatch.context() as bounded:  # every reuse rechecks path and hash
        bounded.setattr(ci, "_MAX_ENUMERATION_PATHS", 1)
        ci.build_code_inventory(repo, drive_root=data)
    write(repo, "c.py", "def changed_needle():\n    pass\n")
    (repo / "b.py").unlink()
    refreshed = ci.build_code_inventory(repo, drive_root=data)
    assert calls == ["c.py"], calls
    assert [f.path for f in refreshed.files] == ["a.py", "c.py"]
    assert refreshed.files[1].symbols[0].name == "changed_needle"
    assert [f.path for f in ci.load_cached_inventory(repo, data).files] == ["a.py", "c.py"]  # deletion dropped


def test_deadline_cut_refresh_keeps_only_walked_unvisited_entries(project, monkeypatch):
    repo, ctx = project
    data = ctx.drive_root
    for name in ("a.py", "b.py", "c.py", "d.py"):
        write(repo, name, "x = 1\n")
    ci.build_code_inventory(repo, drive_root=data)
    for name in ("a.py", "b.py", "c.py"):
        write(repo, name, "x = 2\n")
    (repo / "d.py").unlink()  # a complete walk proves this deletion
    clock = fake_clock(monkeypatch)
    enumerate_files, file_fact = ci._enumerate_files, ci._file_fact

    def slow_walk(*args, **kwargs):
        found = enumerate_files(*args, **kwargs)
        clock[0] += 44
        return found

    def slow_fact(root, path, **reuse):
        clock[0] += 2
        return file_fact(root, path, **reuse)

    monkeypatch.setattr(ci, "_enumerate_files", slow_walk)
    monkeypatch.setattr(ci, "_file_fact", slow_fact)
    partial = ci.build_code_inventory(repo, drive_root=data)
    assert [f.path for f in partial.files] == ["a.py"]
    assert any(note.startswith("inventory_time_limit") for note in partial.enumeration_limits)
    stored = {f.path: f for f in ci.load_cached_inventory(repo, data).files}
    assert sorted(stored) == ["a.py", "b.py", "c.py"]
    assert stored["a.py"] == partial.files[0]
    monkeypatch.setattr(ci, "_enumerate_files", enumerate_files)
    monkeypatch.setattr(ci, "time", __import__("time"))
    calls = []

    def counted(root, path, **reuse):
        calls.append(path.name)
        return file_fact(root, path, **reuse)

    monkeypatch.setattr(ci, "_file_fact", counted)
    current = ci.build_code_inventory(repo, drive_root=data)
    assert calls == ["b.py", "c.py"]  # stale tail facts are rechecked, never served as current
    assert [f.path for f in current.files] == ["a.py", "b.py", "c.py"]


def test_scoped_and_restricted_bounded_views_never_replace_the_full_cache(project, monkeypatch):
    repo, ctx = project
    data = ctx.drive_root
    for name in ("a.py", "sub/b.py", "sub/c.py"):
        write(repo, name, "x = 1\n")
    ci.build_code_inventory(repo, drive_root=data)
    cache = ci.inventory_cache_path(repo, data)
    before = cache.read_bytes()
    write(repo, "sub/b.py", "x = 2\n")
    with monkeypatch.context() as bounded:
        bounded.setattr(ci, "_MAX_ENUMERATION_PATHS", 1)
        assert ci.build_code_inventory(repo, drive_root=data, scope="sub").enumeration_limits
        ci.build_code_inventory(repo, drive_root=data, path_allowed=lambda path: path.name != "a.py")
    assert cache.read_bytes() == before
    with monkeypatch.context() as bounded:
        bounded.setattr(ci, "_MAX_ENUMERATION_PATHS", 1)
        ci.build_code_inventory(repo, drive_root=data, parse=False)
    assert cache.read_bytes() == before


def test_a_changed_file_is_read_and_hashed_once_per_inventory_pass(project, monkeypatch):
    """#3742 п.5: the bytes the cache check already resolved are the bytes the parse uses.

    Freshness stays hash-validated, so every file still costs ONE read and ONE hash per pass;
    that single read is the guarantee, not the defect. What must not happen is a SECOND read or
    hash of the same just-resolved bytes on the way to parsing a changed file, or of a file a
    ``name`` search selected. Bytes a cold ``name`` miss discards are never hashed at all:
    they are read to decide, then dropped. Unchanged files are still not reparsed.
    """
    import hashlib

    import ouroboros.work_domain as wd

    class HashProxy:
        """A module-local sha256 counter: only code_intelligence's own hashing is observed."""

        def __init__(self, original):
            self._original = original.sha256
            self.payloads = []

        def sha256(self, data=b"", *args, **kwargs):
            if isinstance(data, (bytes, bytearray)):
                self.payloads.append(bytes(data))
            return self._original(data, *args, **kwargs)

    repo, ctx = project
    data = ctx.drive_root
    write(repo, "keep.py", "def keep():\n    pass\n")
    write(repo, "edit.py", "def before():\n    pass\n")
    ci.build_code_inventory(repo, drive_root=data)  # warm the cache

    keep_bytes = (repo / "keep.py").read_bytes()
    reads, original_read = Counter(), wd.read_bytes

    def counted_read(path, **kwargs):
        reads[path.name] += 1
        return original_read(path, **kwargs)

    proxy = HashProxy(hashlib)
    monkeypatch.setattr(ci.work_domain, "read_bytes", counted_read)
    monkeypatch.setattr(ci, "hashlib", proxy)
    edited = (repo / "edit.py")
    new_bytes = b"def after():\n    pass\n"
    edited.write_bytes(new_bytes)  # same directory, changed content
    reads.clear()
    proxy.payloads.clear()

    touched = ci.build_code_inventory(repo, drive_root=data)

    assert reads == Counter({"keep.py": 1, "edit.py": 1}), reads  # no second read of resolved bytes
    assert proxy.payloads.count(keep_bytes) == 1, proxy.payloads  # unchanged warm file: one hash
    assert proxy.payloads.count(new_bytes) == 1, proxy.payloads
    changed = next(file for file in touched.files if file.path == "edit.py")
    assert changed.sha256 == hashlib.sha256(new_bytes).hexdigest()
    assert [symbol.name for symbol in changed.symbols] == ["after"]  # the fresh parse really ran
    assert changed.disposition == "indexed"

    # A file the cache has never seen, whose bytes CAN hold the name: read once, hashed once.
    cold = repo / "cold.py"
    cold_bytes = b"def cold_fn():\n    pass\n"
    cold.write_bytes(cold_bytes)
    reads.clear()
    proxy.payloads.clear()
    cold_view = ci.build_code_inventory(repo, drive_root=data, name="cold_fn")
    assert reads["cold.py"] == 1, reads  # the name-selected file is not read twice
    assert proxy.payloads.count(cold_bytes) == 1, proxy.payloads
    cold_fact = next(file for file in cold_view.files if file.path == "cold.py")
    assert cold_fact.disposition == "indexed"
    assert [symbol.name for symbol in cold_fact.symbols] == ["cold_fn"]

    # A cold miss by name: the bytes are read to decide, then discarded — never hashed.
    reads.clear()
    proxy.payloads.clear()
    ci.build_code_inventory(repo, drive_root=data, name="absent_symbol")
    assert reads["cold.py"] == 1, reads
    assert proxy.payloads.count(cold_bytes) == 0, proxy.payloads


def test_definition_outline_follows_an_ordinary_edit_and_the_old_name_ends_empty(project):
    """The exact outline row follows the edit; the old name ends as a successful empty answer."""
    from ouroboros.tools.registry import ToolRegistry

    repo, ctx = project
    registry = ToolRegistry(repo_dir=repo, drive_root=ctx.drive_root)
    write(repo, "target.py", "def target_fn():\n    return 1\n")
    write(repo, "other.py", "VALUE = 2\n")
    registry.execute("query_code", {"op": "digest"})  # warm the shared inventory cache

    before = registry.execute("query_code", {"op": "definition", "query": "target_fn"})
    assert "QUERY_CODE_ERROR" not in before
    assert body(before) == "target.py:1 function target_fn() [outline]", before

    write(repo, "target.py", "def renamed_fn():\n    return 3\n")
    after = registry.execute("query_code", {"op": "definition", "query": "renamed_fn"})
    assert "QUERY_CODE_ERROR" not in after
    assert body(after) == "target.py:1 function renamed_fn() [outline]", after

    stale = registry.execute("query_code", {"op": "definition", "query": "target_fn"})
    assert "QUERY_CODE_ERROR" not in stale
    assert "definition `target_fn` — 0 of 0" in stale, stale
    assert body(stale) == "", stale
