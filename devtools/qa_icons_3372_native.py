"""Eight named synthetic icon scenarios in the existing Ubuntu UI fixtures."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from unittest.mock import patch


HERE = Path(__file__).resolve()
SELECTION = "qa_icons_3372_cases.json"
EDITIONS = ("before", "after")
# Pre/post SHA-256 from the three independently authored frame insertions.
FRAME_EDITS = {
    "tests/test_emoji_free_controls_browser.py": (
        "45a978867a68111aa34d9c8bbdf96bea997171c86e0bf90187d73c819906ad6e",
        "3eff54305377642b514cf3982d5cb79c719ea0fe8127a82edde1b882140ebe55"),
    "tests/test_circle_model_browser.py": (
        "89394c554072d0efb88b25730c2b63f1d27c113247da76250c229aa694457825",
        "f1849fb30de8fe20a3f5581de60e7f70629b9f5db24180f357d615e5a388c4e1"),
    "tests/test_widgets_ui_browser_widths.py": (
        "d54a6fa2d16c621f8c97d282dc8e660f5803208f2ccf389b1919103a8bc0c337",
        "f4e4c207fc792d0071e62f5a3a76b9f41ad40e2c8a874802634e7bf2c5c8903a"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], env={
        **os.environ, "GIT_NO_REPLACE_OBJECTS": "1", "GIT_NO_LAZY_FETCH": "1",
    })


def cases():
    """Expand the literal pytest suffixes and the producer's exact private PNG names."""
    selected = {}
    for group in read(HERE.with_name(SELECTION)):
        for case in group["cases"]:
            node = group["stem"]
            if case["param"] is not None:
                node += "[" + case["param"] + "]"
            producer = group["producer"]
            directory = (Path("pytest") / node.split("::")[1]
                         if producer == "pytest-node" else Path(producer))
            require(node not in selected, "Duplicate icon case")
            selected[node] = (group["id"], case["engine"], directory, case["png"])
    return selected


def plan():
    return {node: {"group": group, "expected_engine": engine, "status": "not_run",
                   "launched": [], "phases": {}, "frames": {png: {"status": "not_run"} for png in names}}
            for node, (group, engine, _, names) in cases().items()}


def prepare(root):
    # This checkout still contains the guarded QA overlay. Keep only the measuring
    # tools and the three frame edits outside it while the runner selects each subject.
    sys.path.insert(0, str(HERE.parent))
    from qa_icons_3372 import BASE, BASE_TREE, PRODUCT_TREE, guard, initialize

    head, product = guard()
    require(not root.exists() and not root.is_relative_to(Path.cwd()), "Need fresh runner scratch")
    control = root / "control"
    control.mkdir(parents=True)
    for name in (HERE.name, SELECTION):
        shutil.copyfile(HERE.with_name(name), control / name)
    for path, (pre, post) in FRAME_EDITS.items():
        require(all(digest(git("show", f"{ref}:{path}")) == pre for ref in (BASE, product)),
                "Frame input differs between editions")
        data = Path(path).read_bytes()
        require(digest(data) == post, "Frame overlay changed")
        (control / Path(path).name).write_bytes(data)
    native = root / "public/native"
    native.mkdir(parents=True)
    revisions = {"before": {"commit": BASE, "tree": BASE_TREE},
                 "after": {"commit": product, "tree": PRODUCT_TREE}}
    save(native / "index.json", {
        "status": "not_run", "qa_commit": head, "qa_tree": git("rev-parse", "HEAD^{tree}").decode().strip(),
        "selection_sha256": digest(HERE.with_name(SELECTION).read_bytes()), "revisions": revisions,
        "editions": {side: {"status": "not_run", "cases": plan()} for side in EDITIONS},
        "visual_review": "not_run",
    })
    initialize(root / "public/addressed", head, product)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        print(f"product={product}", file=output)


def check_subject(revision, edited):
    require(git("rev-parse", "HEAD").decode().strip() == revision["commit"], "Wrong subject commit")
    require(git("rev-parse", "HEAD^{tree}").decode().strip() == revision["tree"], "Wrong subject tree")
    require(not git("ls-files", "--others", "--exclude-standard"), "Extra untracked subject files")
    git("diff", "--cached", "--quiet", "HEAD", "--")
    changed = git("diff", "--no-ext-diff", "--no-renames", "--name-only", "HEAD", "--").decode().splitlines()
    require(set(changed) == (set(FRAME_EDITS) if edited else set()), "Unexpected subject delta")
    for name, hashes in FRAME_EDITS.items():
        require(digest(Path(name).read_bytes()) == hashes[int(edited)], "Unexpected capture module")


def run_subject(root, side):
    index = root / "public/native/index.json"
    manifest = read(index)
    revision = manifest["revisions"][side]
    check_subject(revision, False)
    raw = root / "private" / side
    raw.mkdir(parents=True, exist_ok=False)
    save(raw / "progress.json", {"status": "preparing_fixtures"})
    originals = {name: Path(name).read_bytes() for name in FRAME_EDITS}
    try:
        for name in FRAME_EDITS:
            Path(name).write_bytes((root / "control" / Path(name).name).read_bytes())
        check_subject(revision, True)
        # safe_test keeps both UI output keys and RUN_UI_SMOKE. The emoji fixture
        # chooses --ci-evidence-dir / request.node.name before its private fallback.
        env = {**os.environ, "OUROBOROS_RUN_UI_SMOKE": "1", "OUROBOROS_UI_BROWSER_ENGINE": "chromium",
               "OUROBOROS_UI_EVIDENCE_DIR": str(raw / "ui"), "OUROBOROS_UI_EVIDENCE_OUT": str(raw / "repeat")}
        cmd = [sys.executable, "-I", "-S", "scripts/safe_test.py", "--timeout", "2400",
               "--evidence-dir", str(raw / "safe-test"), "--", sys.executable, "-I", "-B",
               str(HERE), "record", str(root), side]
        save(raw / "progress.json", {"status": "started"})
        with (raw / "safe-test.log").open("xb") as log:
            code = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        check_subject(revision, True)
    finally:
        for name, data in originals.items():
            Path(name).write_bytes(data)
    check_subject(revision, False)
    # Safe-test's raw record distinguishes command outcome from containment/source gaps.
    # Only these status values cross the export boundary.
    receipts = list((raw / "safe-test").glob("*/result.json"))
    receipt = read(receipts[0]) if len(receipts) == 1 else {}
    complete = (receipt.get("execution") == "executed" and isinstance(receipt.get("cleanup"), dict) and receipt.get("returncode") == code
                and not any(receipt.get(field) for field in ("containment_error", "launch_error", "source_gap",
                                                            "evidence_error", "stopped", "evidence_fallback")))
    save(raw / "progress.json", {"status": "finished", "exit_code": code, "source_and_teardown": complete})
    return 0 if complete and code == 0 else 1


def record(root, side):
    """Inside safe_test, use the normal conftest and observe only successful browser launches."""
    import pytest
    from playwright.sync_api import BrowserType

    raw = root / "private" / side
    selected = cases()
    results = {}
    # -I keeps the measuring script's directory out of imports. Only the selected
    # checkout supplies the suite, its oracle helpers and the product under test.
    sys.path.insert(0, str(Path.cwd()))

    class Recorder:
        current = None

        def pytest_collection_finish(self, session):
            found = [item.nodeid for item in session.items]
            if len(found) != len(selected) or set(found) != set(selected):
                raise pytest.UsageError("The collected icon cases differ from the named selection")

        def pytest_runtest_logstart(self, nodeid, location):
            self.current = nodeid
            results[nodeid] = {"phases": {}, "launched": []}
            save(raw / "observed.json", results)

        def pytest_runtest_logreport(self, report):
            case = results[report.nodeid]
            case["phases"][report.when] = "xfail_or_xpass" if hasattr(report, "wasxfail") else report.outcome
            save(raw / "observed.json", results)

        def pytest_runtest_logfinish(self, nodeid, location):
            self.current = None

    observer = Recorder()
    launch = BrowserType.launch

    def observed_launch(browser_type, *args, **kwargs):
        browser = launch(browser_type, *args, **kwargs)
        if observer.current in results:
            results[observer.current]["launched"].append({
                "name": browser.browser_type.name, "version": browser.version,
            })
            save(raw / "observed.json", results)
        return browser

    opts = ["-o", "addopts=", "-q", "--tb=short", "--ci-evidence-dir", str(raw / "pytest")]
    with patch.object(BrowserType, "launch", observed_launch):
        return int(pytest.main([*opts, *selected], plugins=[observer]))


def copy_png(source, output):
    if not source.is_file() or source.is_symlink():
        return {"status": "missing"}
    data = source.read_bytes()
    if not (data.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR") and
            data.endswith(b"\x00\x00\x00\x00IEND\xaeB\x60\x82") and len(data) > 45):
        return {"status": "invalid_png"}
    width, height = struct.unpack(">II", data[16:24])
    if min(width, height) == 0:
        return {"status": "invalid_png"}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)
    return {"status": "captured", "sha256": digest(data), "pixels": [width, height]}


def export(root):
    public = root / "public/native"
    manifest = read(public / "index.json")
    complete = True
    for side, edition in manifest["editions"].items():
        raw = root / "private" / side
        progress = read(raw / "progress.json") if (raw / "progress.json").exists() else {"status": "not_run"}
        results = read(raw / "observed.json") if (raw / "observed.json").exists() else {}
        edition["producer"] = progress
        ready = progress.get("source_and_teardown") and progress.get("exit_code") == 0
        for node, (group, engine, directory, names) in cases().items():
            row = edition["cases"][node]
            if node not in results:
                ready = False
                continue
            row.update(results[node])
            phases = row["phases"]
            if "failed" in phases.values():
                row["status"] = "failed"
            elif any(value in ("skipped", "xfail_or_xpass") for value in phases.values()):
                row["status"] = "skipped_or_expected_failure"
            elif phases == dict(setup="passed", call="passed", teardown="passed"):
                row["status"] = "passed"
            else:
                row["status"] = "interrupted"
            actual = [b["name"] for b in row["launched"]]
            for name in names:
                relative = Path(side, group, engine, name)
                frame = {"status": "engine_mismatch" if actual else "no_observed_browser"}
                if actual == [engine]:
                    frame = copy_png(raw / directory / name, public / relative)
                    if frame["status"] == "captured":
                        frame["path"] = relative.as_posix()
                row["frames"][name] = frame
            frames_complete = all(frame["status"] == "captured" for frame in row["frames"].values())
            ready = ready and row["status"] == "passed" and frames_complete
        edition["status"] = "ready_for_visual_review" if ready else (
            "not_run" if progress["status"] == "not_run" else "failed_or_incomplete")
        complete = complete and bool(ready)
    manifest["status"] = "ready_for_visual_review" if complete else (
        "not_run" if all(e["status"] == "not_run" for e in manifest["editions"].values())
        else "failed_or_incomplete")
    save(public / "index.json", manifest)
    addressed = read(root / "public/addressed/index.json")
    combined = complete and addressed["status"] == "measurements_ready_for_visual_review"
    save(root / "public/index.json", {"qa_commit": manifest["qa_commit"], "qa_tree": manifest["qa_tree"],
         "revisions": manifest["revisions"], "addressed": {"index": "addressed/index.json", "status": addressed["status"]},
         "native": {"index": "native/index.json", "status": manifest["status"]}, "visual_review": "not_run",
         "status": "ready_for_visual_review" if combined else (
             "not_run" if addressed["status"] == manifest["status"] == "not_run" else "failed_or_incomplete")})
    print("Icon scene measurements:", "ready for visual review" if combined else "incomplete")
    return 0 if combined else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "run", "record", "export"))
    parser.add_argument("root", type=Path)
    parser.add_argument("edition", choices=EDITIONS, nargs="?")
    args = parser.parse_args()
    root = args.root.resolve()
    require(root == Path(os.environ["RUNNER_TEMP"]).resolve() / "icon-3372",
            "Use this dispatch's runner directory")
    if args.operation == "prepare":
        prepare(root)
    elif args.operation == "export":
        return export(root)
    else:
        require(args.edition is not None, "Choose an edition")
        if args.operation == "record":
            return record(root, args.edition)
        return run_subject(root, args.edition)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
