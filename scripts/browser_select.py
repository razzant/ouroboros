#!/usr/bin/env python3
"""Which browser tests a change touches, and which jobs of .github/workflows/change-check.yml it needs.

    python3 -I -S scripts/browser_select.py --base SHA --systems "linux windows" [--tests="TEST ..."]

`scripts/run_tests.py --whose --screens` runs what `plan` chooses for this checkout against BASE, uncommitted work
included (owner's choice, 2026-12-22: a change's own screens, before its merge; the full browser lane stays with the
release and with whoever starts it):

- a changed `ui_browser` module;
- a module whose name holds the stem of a changed interface file (`web/room_work.css`: `test_room_work_browser.py`);
- a module that names a changed interface file, test helper or fixture.

A name more than WIDE modules hold (`chat.js`, `style.css`) says little about any of them: only the module called exactly
after it runs, and the plan says so. A change that touches the interface, or a file browser tests load, also runs the
SENTINELS. What a machine lacks (the proxy a few tests start) skips them, or is red on the starting commit too, so it is
no reason to leave a test out here.

Stdlib only: the workflow asks for its jobs on the runner's bare interpreter.
"""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
WIDE = 10
MIN_STEM = 4  # shorter stems (`app`, `ws`) match by accident
# The 7.12.0 release lane found these WebKit-only product regressions (web/modules/chat_cards.js, web/room_work.css).
SENTINELS = (
    "tests/test_living_cards_browser.py::test_chat_repaint_keeps_place_across_face_switch_and_temp_rows",
    "tests/test_room_work_browser.py::test_a_queued_row_says_behind_which_work_it_stands_and_never_overflows",
)
SHARED = ("tests/browser_lane.py", "tests/conftest.py", "conftest.py")  # every browser test loads these
# The marks of tests that run in neither job (`preflight_runner.LANE_EXCLUSION_EXPR`, less `ui_browser`).
ELSEWHERE = ("integration", "browser", "ui_browser_docker", "portable_detail", "skill_smoke", "size_ratchet")


def changed_files(base: str) -> list[str]:
    """What this checkout holds otherwise than BASE, untracked files included; NUL-delimited, so git quotes no path."""
    def listed(*args):
        done = subprocess.run(["git", *args], cwd=REPO, check=True, capture_output=True)
        return done.stdout.decode("utf-8", "replace").split("\0")

    return sorted({*listed("diff", "--name-only", "--no-renames", "-z", base, "--"),
                   *listed("ls-files", "--others", "--exclude-standard", "-z")} - {""})


def _marks(expressions) -> tuple[set, set]:
    """The marks expressions give a test, whatever names `pytest.mark` (`m.ui_browser`), called or listed, and those they
    give only some of its parameters (`marks=` of a `parametrize`)."""
    whole, some, left = set(), set(), list(expressions)
    while left:
        expression = left.pop()
        if isinstance(expression, (ast.List, ast.Tuple)):
            left.extend(expression.elts)
            continue
        names = {part.attr for part in ast.walk(expression) if isinstance(part, ast.Attribute)}
        (some if "parametrize" in names else whole).update(names)
    return whole, some


def _pytestmarks(body) -> list:
    return [statement.value for statement in body if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and statement.value
            and any(isinstance(target, ast.Name) and target.id == "pytestmark"
                    for target in getattr(statement, "targets", None) or [statement.target])]


def lane_tests(text: str) -> dict[str, set] | None:
    """Each test of a module (`test_x`, `TestK::test_x`) with the jobs that run it: `screens` (`-m ui_browser` keeps it, or
    some of its parameters), `systems` (the default lanes do), none when a mark sends it elsewhere. A string or a comment
    that mentions a mark gives none. None: the module does not parse."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    found, everywhere = {}, _pytestmarks(tree.body)
    for node in tree.body:
        held = isinstance(node, ast.ClassDef) and node.name.startswith("Test")
        outer = everywhere + ([*node.decorator_list, *_pytestmarks(node.body)] if held else [])
        for item in node.body if held else [node]:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name.startswith("test"):
                whole, some = _marks(outer + item.decorator_list)
                found[f"{node.name}::{item.name}" if held else item.name] = {
                    *(["screens"] if "ui_browser" in whole | some else []),
                    *(["systems"] if "ui_browser" not in whole and not whole.intersection(ELSEWHERE) else [])}
    return found


def browser_modules() -> dict[str, str]:
    """{path: source} of the `ui_browser` test modules of this checkout; one that does not parse counts by its text, so
    its collection error surfaces."""
    found = {}
    for path in sorted((REPO / "tests").glob("test_*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        if "ui_browser" in text and (any("screens" in jobs for jobs in tests.values()) if (tests := lane_tests(text)) is not None
                                     else re.search(r"\bmark\s*\.ui_browser\b(?!_)", text)):
            found[f"tests/{path.name}"] = text
    return found


def _interface(path: str) -> bool:
    return path.startswith("web/") and not path.startswith("web/tests/")


def plan(base: str) -> tuple[list[str], list[str]]:
    """``(what to run, what the change also reaches and does not run)``; nothing to run when it touches no screen."""
    changed, modules = changed_files(base), browser_modules()
    words = {module: set(re.findall(r"[\w.-]+", text)) | set(re.findall(r"\w+", text)) for module, text in modules.items()}
    chosen, notes = {path for path in changed if path in modules}, []
    for path in changed:
        file, stem = PurePosixPath(path), PurePosixPath(path).stem.replace("-", "_").lower()
        called = {module for module in modules if f"_{stem}_" in PurePosixPath(module).stem + "_"} if (
            _interface(path) and len(stem) >= MIN_STEM) else set()
        word = file.stem if file.suffix == ".py" else file.name  # a Python file is named by its module
        naming = {module for module in modules if word in words[module]} if _interface(path) or path.startswith("tests/") else set()
        for found, how in ((called, "are called after"), (naming, "name")):
            if len(found) > WIDE:
                notes.append(f"{len(found)} browser modules {how} {path}, too many to say which it touches: the full browser lane has them")
                found &= {f"tests/test_{stem}.py", f"tests/test_{stem}_browser.py"}
            chosen |= found
    if chosen or notes or any(_interface(path) or path in SHARED for path in changed):
        chosen.update(test for test in SENTINELS if test.split("::", 1)[0] in modules)
    return sorted(chosen), notes


def legs(base: str, systems: list[str], tests: list[str]) -> list[str]:
    """The jobs one check needs: ``systems`` for the default lanes, ``screens`` for browser tests. Of named tests a
    module may hold both kinds, and each job runs those that are its own."""
    if not tests:
        return [*systems, *(["screens"] if plan(base)[0] else [])]
    jobs = set()
    for name in tests:
        module, _, test = name.partition("::")
        path = REPO / module
        if path.suffix != ".py" or not path.is_file():  # a web test, or a name the check itself refuses
            jobs.add("systems")
            continue
        held = lane_tests(path.read_text(encoding="utf-8", errors="replace"))
        for found, run_it in ({"": {"systems", "screens"}} if held is None else held).items():
            if not test or not found or found == test.split("[", 1)[0] or found.startswith(test + "::"):
                jobs |= run_it
    return [*(systems if "systems" in jobs or not jobs else []), *(["screens"] if "screens" in jobs else [])]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="browser_select.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", required=True)
    parser.add_argument("--systems", type=str.split, default=["linux", "windows"])
    parser.add_argument("--tests", type=str.split, default=[])
    args = parser.parse_args(argv)
    print(f"legs={json.dumps(legs(args.base, args.systems, args.tests))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
