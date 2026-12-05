"""One serial archive qualification. Public output is allowlisted; no raw evidence is copied out.

Run from the repository root with the shipped Python, after binding:
    python -I -S scripts/run_archive_qa.py expected
    python -I -S scripts/run_archive_qa.py check
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "qa_binding.json").read_text(encoding="utf-8"))
BINDING = CONFIG["binding"]
NODES = CONFIG["nodes"]
BROWSER_NODES = CONFIG["browser_nodes"]
FRAMES = CONFIG["frames"]
ALL_NODES = [*NODES, *BROWSER_NODES]
PASSED = CONFIG["expected_phases"]
TMP = Path(os.environ["RUNNER_TEMP"])
PUBLIC, RAW = TMP / "archive-public", TMP / "archive-private"


def write(name, obj):
    (PUBLIC / name).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def bound():
    if BINDING.get("status") != "BOUND":
        raise SystemExit("qa_binding.json is not bound; run scripts/bind_archive_qa.py first")
    for field in ("qa_branch", "product_commit", "product_tree", "base", "reader"):
        value = BINDING.get(field, "")
        if not value or "REPLACE_WITH" in value:
            raise SystemExit(f"qa_binding.json binding.{field} is not bound")
    if len(ALL_NODES) != len(set(ALL_NODES)):
        raise SystemExit("qa_binding.json contains duplicate nodeids")
    if set(BROWSER_NODES) != set(FRAMES):
        raise SystemExit("browser_nodes and frame keys differ")
    if set(NODES) & set(BROWSER_NODES):
        raise SystemExit("a node is listed both as ordinary and browser")
    return BINDING


def subject():
    return {
        "qa_commit": git("rev-parse", "HEAD"),
        "product_commit": git("rev-parse", "HEAD^"),
        "product_tree": git("rev-parse", "HEAD^^{tree}"),
        "base": git("rev-parse", "HEAD^^"),
        "reader": git("rev-parse", f"{BINDING.get('reader_ref', 'v7.6.0')}^{{commit}}"),
        "reader_ref": BINDING.get("reader_ref", "v7.6.0"),
    }


def verify_binding():
    binding = bound()
    sha = os.environ.get("GITHUB_SHA", "")
    if not sha or git("rev-parse", "HEAD") != sha:
        raise SystemExit("HEAD is not the triggering GITHUB_SHA")
    if git("rev-parse", "HEAD^") != binding["product_commit"]:
        raise SystemExit("HEAD^ is not the bound product commit")
    if git("rev-parse", "HEAD^^{tree}") != binding["product_tree"]:
        raise SystemExit("HEAD^ tree is not the bound product tree")
    if git("rev-parse", "HEAD^^") != binding["base"]:
        raise SystemExit("HEAD^^ is not the bound base commit")
    actual = subject()
    if actual["reader"] != binding["reader"]:
        raise SystemExit("the pinned reader commit differs")
    subprocess.run(["git", "cat-file", "-e", f"{actual['reader_ref']}:ouroboros/observability.py"], cwd=ROOT, check=True)
    expected_files = sorted("A\t" + name for name in CONFIG["qa_files"])
    actual_files = sorted(git("diff", "--name-status", "--no-renames", "HEAD^", "HEAD").splitlines())
    if actual_files != expected_files:
        raise SystemExit("QA commit files differ from qa_binding.json qa_files:\n" + "\n".join(actual_files))
    subprocess.run(["sha256sum", "--check", "QA-SHA256SUMS"], cwd=ROOT, check=True)
    return actual


def main():
    if sys.argv[1:] == ["expected"]:
        binding = verify_binding()
        PUBLIC.mkdir()
        write("expected.json", dict(**binding, nodes=ALL_NODES, phases=PASSED, frames=FRAMES))
        return
    if sys.argv[1:] != ["check"]:
        sys.exit("Expected one of: expected, check")
    verify_binding()
    if git("status", "--porcelain"):
        raise SystemExit("The checkout differs from the bound QA commit")
    RAW.mkdir()
    rc = subprocess.run([
        sys.executable, "-I", "-S", "scripts/safe_test.py", "--timeout", "2400",
        "--evidence-dir", str(TMP / "archive-wrapper"), "--",
        "/usr/bin/env", "OURO_SIZE_RATCHET_BASE_REF=" + BINDING["base"],
        sys.executable, "-m", "pytest", "-o", "addopts=", "-o", "faulthandler_timeout=50",
        "--timeout=300", "-q", "--tb=short", "--ci-evidence-dir", str(RAW), *ALL_NODES,
    ], cwd=ROOT).returncode

    observed, unexpected = {}, 0
    events = RAW / "events.jsonl"
    rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()] if events.exists() else []
    for row in rows:
        event, node = row["event"], row.get("nodeid")
        if event == "session":
            continue
        if node not in ALL_NODES or event not in ("start", "report", "finish"):
            unexpected += 1
            continue
        phase = event
        if event == "report":
            phase = row["phase"] + ":" + row["outcome"]
            if row.get("is_subtest") or "wasxfail" in row:
                phase += ":marked"
        observed.setdefault(node, []).append(phase)
    result = RAW / "results.json"
    final = json.loads(result.read_text(encoding="utf-8")) if result.exists() else {}
    session = final.get("session")
    same_session = bool(session and [r.get("session") for r in rows if r["event"] == "session"] == [session])

    actual_frames, origins = {}, {}
    for node, frames in FRAMES.items():
        folder = RAW / node.split("::")[-1]  # request.node.name, including [engine]
        subject_file = folder / "subject.json"
        origin = json.loads(subject_file.read_text(encoding="utf-8")) if subject_file.exists() else {}
        engine = node.rsplit("[", 1)[-1][:-1]
        if (origin.get("engine") == engine
                and re.fullmatch(r"[0-9a-f]{64}", origin.get("candidate_identity", ""))
                and re.fullmatch(r"[0-9a-f]{64}", origin.get("sentinel_sha256", ""))
                and origin.get("browser_version") and origin.get("runtime_version")):
            origins[node] = {key: origin[key] for key in (
                "engine", "browser_version", "runtime_version", "candidate_identity", "sentinel_sha256")}
        for name in frames:
            source = folder / Path(name).name
            if not source.is_file():
                continue
            data = source.read_bytes()
            if data[:8] != b"\x89PNG\r\n\x1a\n" or data[12:16] != b"IHDR" or data[16:24] != struct.pack(">II", 1050, 679):
                continue
            dest = PUBLIC / name
            dest.parent.mkdir(exist_ok=True)
            dest.write_bytes(data)
            actual_frames[name] = hashlib.sha256(data).hexdigest()

    selected = final.get("selected_nodeids", [])
    binding = subject()
    expected = json.loads((PUBLIC / "expected.json").read_text(encoding="utf-8"))
    same_subject = all(expected.get(key) == value for key, value in binding.items())
    ok = (
        same_subject
        and rc == 0
        and final.get("session_exit_code") == 0
        and same_session
        and not unexpected
        and sorted(selected) == sorted(ALL_NODES)
        and not final.get("collection_failures")
        and not final.get("collection_skips")
        and all(observed.get(node) == PASSED for node in ALL_NODES)
        and origins.keys() == FRAMES.keys()
        and len({(o["candidate_identity"], o["sentinel_sha256"]) for o in origins.values()}) == 1
        and actual_frames.keys() == {name for names in FRAMES.values() for name in names}
    )
    write("observed.json", dict(
        **binding,
        same_subject=same_subject,
        wrapper_exit=rc,
        pytest_exit=final.get("session_exit_code"),
        same_session=same_session,
        unexpected_events=unexpected,
        cases=observed,
        origins=origins,
        frames=actual_frames,
        exact_selection=(sorted(selected) == sorted(ALL_NODES)),
        complete=ok,
    ))
    if not ok:
        sys.exit("Incomplete or failed archive qualification: see observed.json")


if __name__ == "__main__":
    main()
