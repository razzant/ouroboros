#!/usr/bin/env python3
"""Which browser tests a change touches, and which jobs of .github/workflows/change-check.yml it needs.

    python3 -I -S scripts/browser_select.py --base SHA --systems "linux windows" [--tests="TEST ..."]

`scripts/run_tests.py --whose --screens` runs what `plan` chooses for this checkout against BASE, uncommitted work
included (owner's choice, 2026-12-22: a change's own screens, before its merge). Release CI runs the full
`ui_browser` lane and a few named `browser` modules. This check takes both marks:

- a changed `browser` or `ui_browser` module, or direct browser-tool consumers on a browser tool edit;
- a module whose name holds the stem of a changed interface file (`web/room_work.css`: `test_room_work_browser.py`);
- a module that names a changed interface file, test helper or fixture.

For a name more than WIDE modules hold (`chat.js`, `style.css`), keep only exact module names and report omissions.
Count Python helpers separately per mark so a fixture widely used by one group still selects its callers in the other.
A change that touches the interface, or a file browser tests load, also runs the SENTINELS. What a machine lacks
(the proxy a few tests start) skips them, or is red on the starting commit too, so it is no reason to leave a test out here.

Stdlib only: the workflow asks for its jobs on the runner's bare interpreter.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path, PurePosixPath

REPO = Path(__file__).resolve().parents[1]
WIDE = 10
MIN_STEM = 4  # shorter stems (`app`, `ws`) match by accident
# The 7.12.0 release lane found these WebKit-only product regressions (web/modules/chat_cards.js, web/room_work.css).
SENTINELS = (
    "tests/test_living_cards_browser.py::test_chat_repaint_keeps_place_across_face_switch_and_temp_rows",
    "tests/test_room_work_browser.py::test_a_queued_row_says_behind_which_work_it_stands_and_never_overflows",
)
SHARED = ("tests/browser_lane.py", "tests/conftest.py", "conftest.py")  # every browser test loads these
# Together these are preflight_runner.LANE_EXCLUSION_EXPR. The on-demand browser job takes both screen marks.
SCREENS = ("browser", "ui_browser")
ELSEWHERE = ("integration", "ui_browser_docker", "portable_detail", "skill_smoke", "size_ratchet")
SCREEN_EXPR = f"({' or '.join(SCREENS)})" + "".join(f" and not {mark}" for mark in ELSEWHERE)


def changed_files(base: str) -> list[str]:
    """What this checkout holds otherwise than BASE, untracked files included; NUL-delimited, so git quotes no path."""
    def listed(*args):
        done = subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True)
        return done.stdout.decode("utf-8", "replace").split("\0")

    return sorted({*listed("diff", "--name-only", "--no-renames", "-z", base, "--"),
                   *listed("ls-files", "--others", "--exclude-standard", "-z")} - {""})


def _arguments(function):
    args = function.args
    return {arg.arg for arg in args.posonlyargs + args.args + args.kwonlyargs} - {"self", "cls"}


def _bindings(body):
    """Static aliases and pytestmark assignments, without importing the test on the planning machine."""
    aliases, marks, fixtures = {}, [], {}
    for statement in body:
        if isinstance(statement, ast.ImportFrom) and statement.module == "pytest":
            aliases.update({name.asname or name.name: name for name in statement.names})
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in statement.decorator_list:
                if isinstance(decorator, ast.Call) and _attribute(decorator.func, aliases) == "fixture" and any(
                        kw.arg == "params" for kw in decorator.keywords):
                    alias = next((kw.value for kw in decorator.keywords if kw.arg == "name"), None)
                    name = alias.value if isinstance(alias, ast.Constant) and isinstance(alias.value, str) else statement.name
                    fixtures[name] = (decorator, _arguments(statement) - {"request"})
        elif isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and statement.value:
            for target in getattr(statement, "targets", None) or [statement.target]:
                if isinstance(target, ast.Name):
                    if target.id == "pytestmark":
                        marks.append(statement.value)
                    else:
                        aliases[target.id] = statement.value
    return aliases, marks, fixtures


def _resolve(node, aliases):
    seen = set()
    while isinstance(node, ast.Name) and node.id in aliases and node.id not in seen:
        seen.add(node.id)
        node = aliases[node.id]
    return node


def _attribute(node, aliases):
    target = _resolve(node, aliases)
    return target.name if isinstance(target, ast.alias) else getattr(target, "attr", None)


def _marks(expressions, aliases):
    """Only a decorator itself or a listed mark counts. Arguments such as patch.object(app.browser, ...) do not."""
    for expression in expressions:
        node = _resolve(expression, aliases)
        if isinstance(node, (ast.List, ast.Tuple)):
            yield from _marks(node.elts, aliases)
        elif name := _attribute(node.func if isinstance(node, ast.Call) else node, aliases):
            yield name, node


def _cases(call, aliases, case):
    """Filter only a complete set of distinct literal ids. Pytest can rename even an eligible row when an
    excluded neighbour has the same id, so check the whole axis before dropping anything."""
    options = {kw.arg: _resolve(kw.value, aliases) for kw in call.keywords}
    values = _resolve(call.args[1], aliases) if len(call.args) > 1 else options.get("argvalues", options.get("params"))
    ids = options.get("ids")
    if not isinstance(values, (ast.List, ast.Tuple)):
        yield set()
        return
    rows, labels = [], set()
    for index, value in enumerate(values.elts):
        value = _resolve(value, aliases)
        param = isinstance(value, ast.Call) and _attribute(value.func, aliases) == "param"
        kwargs = {kw.arg: kw.value for kw in value.keywords} if param else {}
        label = None
        if case is not None:
            label = kwargs.get("id")
            if label is None and ids is None:
                label = value.args[0] if param and len(value.args) == 1 else value
            elif label is None and index < len(getattr(ids, "elts", ())):
                label = ids.elts[index]
            label = str(label.value) if isinstance(label, ast.Constant) and isinstance(label.value, (str, int)) else None
            # Escaping, callable ids and automatic suffixes belong to pytest.
            if not label or not label.isascii() or not label.isprintable() or "\\" in label or label in labels or None in kwargs:
                case = None
            labels.add(label)
        marks = {name for name, _ in _marks([kwargs.get("marks")], aliases)}
        if not marks.intersection(ELSEWHERE):
            rows.append((label, marks))
    for label, marks in rows:
        if case is None or label == case:
            yield marks


def _lanes(item, outer, aliases, fixtures, case):
    args = _arguments(item)
    direct = [fixtures[arg] for arg in args if arg in fixtures]
    expressions = [*reversed(item.decorator_list), *outer, *(axis for axis, _ in direct)]
    whole, axes = set(), []
    for name, node in _marks(expressions, aliases):
        if name in ("parametrize", "fixture") and isinstance(node, ast.Call):
            axes.append(node)
        else:
            whole.add(name)
    if "usefixtures" in whole or any(kw.arg == "autouse" for axis, _ in fixtures.values() for kw in axis.keywords):
        case = None
    if whole.intersection(ELSEWHERE) or case is not None and not axes and not args:
        return set()
    # A fixture from another module or a dependency of a local fixture can contribute another id component.
    # Compare a whole node suffix only when the one known axis accounts for the complete signature.
    if case is not None:
        if len(axes) != 1 or len(args) != 1 or any(deps for _, deps in direct):
            case = None
        elif not direct:
            axis = axes[0]
            if (len(axis.args) not in (1, 2) or not isinstance(axis.args[0], ast.Constant)
                    or axis.args[0].value not in args or any(kw.arg in (None, "indirect") for kw in axis.keywords)):
                case = None
    # A screen mark on any axis is enough. The default job needs a plain choice on every axis.
    screens = whole.intersection(SCREENS)
    plain = not screens
    for axis in axes:
        choices = {frozenset(row.intersection(SCREENS)) for row in _cases(axis, aliases, case)}
        if not choices:
            return set()
        screens.update(*choices)
        plain &= frozenset() in choices
    return screens | ({"systems"} if plain else set())


def _test_lanes(text: str, case: str | None = None) -> dict[str, set] | None:
    """Keep eligible screen marks distinct until the plan has applied WIDE."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    found = {}
    aliases, everywhere, fixtures = _bindings(tree.body)
    for node in tree.body:
        held = isinstance(node, ast.ClassDef) and node.name.startswith("Test")
        local, marks, local_fixtures = _bindings(node.body) if held else ({}, [], {})
        outer = [*reversed(node.decorator_list), *marks, *everywhere] if held else everywhere
        for item in node.body if held else [node]:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test_"):
                found[f"{node.name}::{item.name}" if held else item.name] = _lanes(
                    item, outer, aliases | local, fixtures | local_fixtures, case)
    return found


def lane_tests(text: str, case: str | None = None) -> dict[str, set] | None:
    """Jobs per test or parameter: screens, the default systems or neither. None means the module does not parse."""
    tests = _test_lanes(text, case)
    if tests is None:
        return None
    return {name: {"screens" if lane in SCREENS else lane for lane in lanes} for name, lanes in tests.items()}


def browser_modules(*, by_mark=None) -> dict[str, str]:
    """Source by module, optionally indexing by mark. Count a broken module by its text so its collection error surfaces."""
    found = {}
    for path in sorted((REPO / "tests").rglob("test_*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "browser" not in text:
            continue
        tests = _test_lanes(text)
        marks = (set().union(*tests.values()).intersection(SCREENS) if tests is not None
                 else set(re.findall(r"\bmark\s*\.\s*((?:ui_)?browser)\b", text)))
        if marks:
            module = path.relative_to(REPO).as_posix()
            found[module] = text
            if by_mark is not None:
                for mark in marks:
                    by_mark.setdefault(mark, set()).add(module)
    return found


def _interface(path: str) -> bool:
    return path.startswith("web/") and not path.startswith("web/tests/")


def _browser_module(name: str) -> bool:
    return name.startswith("ouroboros.tools.browser") or name in {
        "ouroboros.browser_policy", "ouroboros.browser_output", "ouroboros.chromium_runtime"}


def _uses_browser_tool(text: str) -> bool:
    """Direct imports, registry calls and scripted model calls. A Playwright page alone uses none of these."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return False
    tools = {"browse_page", "browser_action"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            module = getattr(node, "module", None)
            prefix = module + "." if module else ""
            if _browser_module(module or "") or any(_browser_module(prefix + name.name) for name in node.names):
                return True
        elif isinstance(node, ast.Call):
            names = node.args[:1] + [kw.value for kw in node.keywords if kw.arg in ("name", "tool", "tool_name")]
            if any(isinstance(name, ast.Constant) and name.value in tools for name in names):
                return True
        elif isinstance(node, ast.Dict):
            if any(isinstance(key, ast.Constant) and key.value == "tool" and isinstance(value, ast.Constant)
                   and value.value in tools for key, value in zip(node.keys, node.values)):
                return True
        elif isinstance(node, ast.Constant) and node.value == "browser_quiet.js":
            return True
    return False


def plan(base: str) -> tuple[list[str], list[str]]:
    """``(what to run, what the change also reaches and does not run)``; nothing to run when it touches no screen."""
    by_mark = {}
    changed, modules = changed_files(base), browser_modules(by_mark=by_mark)
    words = {module: set(re.findall(r"[\w.-]+", text)) | set(re.findall(r"\w+", text)) for module, text in modules.items()}
    chosen, broad = {path for path in changed if path in modules}, []
    if any(path == "ouroboros/tools/browser_quiet.js" or path.endswith(".py") and _browser_module(path[:-3].replace("/", "."))
           for path in changed):
        chosen.update(module for module, text in modules.items() if _uses_browser_tool(text))
    for path in changed:
        file, stem = PurePosixPath(path), PurePosixPath(path).stem.replace("-", "_").lower()
        called = {module for module in modules if f"_{stem}_" in PurePosixPath(module).stem + "_"} if (
            _interface(path) and len(stem) >= MIN_STEM) else set()
        word = file.stem if file.suffix == ".py" else file.name  # a Python file is named by its module
        naming = {module for module in modules if word in words[module]} if _interface(path) or path.startswith("tests/") else set()
        for found, how in ((called, "are called after"), (naming, "name")):
            if len(found) <= WIDE:
                chosen |= found
                continue
            broad.append((found, how, path))
            chosen |= found & {f"tests/test_{stem}.py", f"tests/test_{stem}_browser.py"}
            if path.startswith("tests/") and file.suffix == ".py":
                for group in by_mark.values():
                    if len(matches := group & found) <= WIDE:
                        chosen |= matches
    notes = [f"{len(found)} browser modules {how} {path}. Name the {len(omitted)} omitted modules explicitly to run them."
             for found, how, path in broad if (omitted := found - chosen)]
    if chosen or notes or any(_interface(path) or path in SHARED for path in changed):
        chosen.update(test for test in SENTINELS if test.split("::", 1)[0] in modules)
    return sorted(chosen), notes


def named_jobs(tests: list[str]) -> dict[str, set]:
    """Keep the answer per request. A neighbouring test with a job cannot cover one without any."""
    jobs, modules, errors = {}, {}, []
    for name in tests:
        module, separator, test = name.partition("::")
        module = PurePosixPath(module).as_posix()
        path = REPO / module
        if not path.is_file():
            errors.append(f"this checkout has no {name}")
            continue
        jobs[name] = set()
        if separator and not test:
            continue
        if re.fullmatch(r"web/tests/[^/]+\.test\.js", module):
            jobs[name].add("systems")
        elif module.startswith("tests/") and path.match("test_*.py"):
            target, bracket, tail = test.partition("[")
            if bracket and not tail.endswith("]"):
                continue
            case = tail.removesuffix("]") if bracket else None
            if (module, case) not in modules:
                modules[module, case] = lane_tests(path.read_text(encoding="utf-8", errors="replace"), case)
            held = modules[module, case]
            if held is None:  # let collection errors reach the comparison on both jobs
                jobs[name].update(("systems", "screens"))
            else:
                for found, owners in held.items():
                    if not test or found == target or found.startswith(test + "::"):
                        jobs[name].update(owners)
                # A function can span both jobs, but only one can run a particular case.
                if bracket and jobs[name] == {"systems", "screens"}:
                    errors.append(f"ambiguous job for {name}. Request the whole function {module}::{target} without brackets.")
    if errors:
        errors.extend(f"no change-check job runs {name}" for name, owners in jobs.items() if not owners)
        raise ValueError("\n".join(errors))
    return jobs


def reconcile(named, met, screens):
    """Return (not run here, unfinished). Only a request owned by another job may be missing."""
    notes, unfinished = [], []
    for name, jobs in named.items():
        if not jobs:
            unfinished.append(f"no change-check job runs {name}")
        # A collector can answer for its module alone. Node titles and parametrized ids must match exactly.
        if name in met or (not name.startswith("web/") and "[" not in name and any(
                item.startswith((name + "::", name + "[")) for item in met)):
            continue
        notes.append(f"{name}: this job has no such test")
        if ("screens" if screens else "systems") in jobs:
            unfinished.append(f"{name} was not collected")
    return notes, unfinished


def legs(base: str, systems: list[str], tests: list[str]) -> list[str]:
    """The jobs one check needs. A mixed module goes to both, each running its own cases."""
    if not tests:
        return [*systems, *(["screens"] if plan(base)[0] else [])]
    named = named_jobs(tests)
    if missing := [name for name, owners in named.items() if not owners]:
        raise ValueError("no change-check job runs: " + ", ".join(missing))
    jobs = set.union(*named.values())
    return [*(systems if "systems" in jobs else []), *(["screens"] if "screens" in jobs else [])]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="browser_select.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True)
    parser.add_argument("--systems", type=str.split, default=["linux", "windows"])
    parser.add_argument("--tests", type=str.split, default=[])
    args = parser.parse_args(argv)
    try:
        jobs = legs(args.base, args.systems, args.tests)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    print(f"legs={json.dumps(jobs)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
