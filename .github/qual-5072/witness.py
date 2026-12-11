#!/usr/bin/env python3
"""#5072 branch-only qualification: the same small test through the baseline and the candidate product.

The workflow prepares a private mount namespace on a disposable runner; this script mounts nothing.

  --mode disk      /tmp is tmpfs, /var/tmp is on ext4/xfs/btrfs: the candidate's default scratch moves to /var/tmp
  --mode fallback  /tmp and /var/tmp are both tmpfs: the candidate keeps /tmp
  --mode windows   a clean Windows runner: the ordinary temp stays where it was, selected reports survive

--repo holds the QA commit, whose only parent is the product commit, whose only parent is the baseline.
Writes result.json and summary.md under --out. Exits 1 if any check did not run or did not hold.

Linux checks: the paired fixture runs (gate / manual-default / manual-explicit / nested-gate) measure where
the product puts bulky scratch; the candidate's own tests, named below by node id, must each pass (absent,
skipped or failed is red); the retained-record case asks the candidate's own API about a deliberately
retained gate root. Windows: the same explicit selected-output ids, plus one direct look at the temp parent.

THE ONE PLACE TO EDIT when the product's tests move or are renamed: the node-id lists in the workflow YAML.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET

QA_DIR = ".github/qual-5072/"
QA_PATHS = (QA_DIR + "witness.py", ".github/workflows/qual-5072-scratch-witness.yml")
DISK_FS = ("ext4", "xfs", "btrfs")
# The node ids each platform job must see PASS are bound in the workflow YAML (one list per job, passed as
# --ids FILE and --once-ids FILE), not here. Absent from the candidate, skipped, failed or errored is red.
EXPECTED_PAYLOAD_SHA256 = "610e5baf837ce2ab8c43f74b1e5fd43a0960e55ae0a65748cbcbefd0e1b3b0fb"  # independent of the driver
EXPECTED_PAYLOAD_BYTES = 102400
GATE_ROUNDS = 3
SENTINEL = b"".join(hashlib.sha256(index.to_bytes(4, "big")).digest() for index in range(1 << 18))  # 8 MiB

# The whole content of the tracked test both products run. It reports from inside the workload.
FIXTURE_TEST = '''\
import hashlib, importlib.util, json, os, shutil, socket, subprocess, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
FILES, SIZE = 64, 1 << 20


def fstype(path):
    return subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", str(path)], text=True).strip()


def write_and_read(folder, block, sync):
    began = time.perf_counter()
    for index in range(FILES):
        with (folder / str(index)).open("wb") as stream:
            stream.write(block)
            if sync:
                stream.flush()
                os.fsync(stream.fileno())
    for index in range(FILES):
        assert (folder / str(index)).read_bytes() == block
    return time.perf_counter() - began


def test_witness():
    began = time.perf_counter()
    scratch = Path(os.environ["OUROBOROS_TEST_TEMP_ROOT"]).resolve()
    temp = Path(tempfile.gettempdir()).resolve()
    assert scratch in temp.parents, (scratch, temp)
    sentinel = (HERE / "sentinel.bin").read_bytes()
    work = Path(tempfile.mkdtemp(prefix="w-", dir=temp))
    try:
        buffered = write_and_read(work, sentinel[:SIZE], False)
        synced = write_and_read(work, sentinel[:SIZE], True)
        used = {path: shutil.disk_usage(path).used for path in ("/tmp", "/var/tmp")}  # while the files exist
    finally:
        shutil.rmtree(work)
    # A real listener where multiprocessing would put one: below the selected scratch.
    holder = Path(tempfile.mkdtemp(prefix="pymp-", dir=temp))
    address = str(holder / "listener-12345678")
    try:
        with socket.socket(socket.AF_UNIX) as server, socket.socket(socket.AF_UNIX) as client:
            server.settimeout(10)
            client.settimeout(10)
            server.bind(address)
            server.listen(1)
            client.connect(address)
            peer, _ = server.accept()
            with peer:
                client.sendall(b"ping")
                assert peer.recv(4) == b"ping"
                peer.sendall(b"pong")
                assert client.recv(4) == b"pong"
        socket_fs = fstype(holder)
    finally:
        shutil.rmtree(holder)
    spec = importlib.util.find_spec("ouroboros")
    fact = {
        "scratch": str(scratch), "temp": str(temp), "cwd": str(Path.cwd().resolve()), "checkout": str(HERE),
        "fstype": {"scratch": fstype(scratch), "temp": fstype(temp), "checkout": fstype(HERE), "socket": socket_fs},
        "socket": address, "socket_exchange": "ping/pong",
        "product": str(Path(spec.origin).resolve()) if spec and spec.origin else "",
        "sentinel_sha256": hashlib.sha256(sentinel).hexdigest(), "sentinel_bytes": len(sentinel),
        "written_bytes": FILES * SIZE, "buffered_s": buffered, "fsync_s": synced, "used": used,
        "test_s": time.perf_counter() - began,
    }
    Path((HERE / "fact_path.txt").read_text()).write_text(json.dumps(fact))
'''

# Calls the real hermetic gate of exactly one product checkout on the fixture repository.
GATE_DRIVER = '''\
import sys
from pathlib import Path

product, source = Path(sys.argv[1]).resolve(), sys.argv[2]
sys.path.insert(0, str(product))
from ouroboros import preflight_runner

assert product in Path(preflight_runner.__file__).resolve().parents, preflight_runner.__file__
verdict = preflight_runner.run_hermetic_pytest(
    source, timeout=600, phase="pre_commit", pytest_args=["-q", "-p", "no:cacheprovider", "tests/test_witness.py"])
print("WITNESS_GATE_VERDICT", repr(verdict), flush=True)
raise SystemExit(0 if verdict is None else 1)
'''

# The retained-record case: the candidate's own fresh allocator, its own finisher, its own custody
# reader, and nothing of the witness's except the empty data root and the task id it is given. No
# monkeypatching of the temp parent, so the container lands where THIS Linux host really puts it
# (/var/tmp when /tmp is tmpfs and /var/tmp is a disk, /tmp otherwise), and the marker is the one the
# allocator wrote, not one this script placed.
RETAINED_DRIVER = r'''\
import hashlib, json, sys
from pathlib import Path
from types import SimpleNamespace

product, data_root, task_id, out = (Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(),
                                    sys.argv[3], Path(sys.argv[4]).resolve())
sys.path.insert(0, str(product))
from ouroboros import preflight_runner, session_scratch, test_environment, test_evidence

origin = str(Path(preflight_runner.__file__).resolve())
assert origin.startswith(str(product)), origin

run = {"path": out / "evidence", "containment_tokens": ["witness-lane", ""]}
run["path"].mkdir(parents=True, exist_ok=True)
root = test_environment.gate_root(evidence=run)
container = root.parent
payload = root / "witness-payload.bin"
payload.write_bytes(b"WITNESS-RETAINED-PAYLOAD\n" * 4096)
reason = "witness: this gate root is deliberately retained to check the record it saves"
assert test_environment.retain_tree(root, reason)
worktree = root / "repo"
worktree.mkdir()
run["cleanup"] = (str(product), root, worktree, False, "")
ctx = SimpleNamespace(task_id=task_id, drive_root=str(data_root))
test_evidence.finish_gate(run, None, "pre_commit", preflight_runner._release_hermetic_tree, ctx=ctx)
result = json.loads((run["path"] / "result.json").read_text())
record = data_root / "task_drives" / task_id / "session_scratch_owners" / container.name / "scratch.json"
row = json.loads(record.read_text()) if record.is_file() else None
reader, reader_error = None, ""
if row is not None:
    try:
        reader = str(session_scratch.recorded_scratch(record))
    except Exception as exc:
        reader_error = f"{type(exc).__name__}: {exc}"
marker = container / ".ouroboros-scratch"
print("WITNESS_RETAINED " + json.dumps({
    "gate_root": str(root), "container": str(container), "identity": dict(run.get("scratch_ownership") or {}),
    "marker": marker.read_text() if marker.is_file() else "", "evidence": str(run["path"]),
    "result": result, "record": row, "record_path": str(record), "reader": reader, "reader_error": reader_error,
    "payload_sha256": hashlib.sha256(payload.read_bytes()).hexdigest() if payload.is_file() else "",
    "payload_bytes": payload.stat().st_size if payload.is_file() else 0,
}), flush=True)
'''


# Windows: the product's temp parent is the ordinary OS temp and a gate root lives directly in it.
WINDOWS_DRIVER = r'''\
import json, re, shutil, sys, tempfile
from pathlib import Path

product = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(product))
from ouroboros import test_environment as te

assert product in Path(te.__file__).resolve().parents, te.__file__
temp = Path(tempfile.gettempdir()).resolve()  # the OS's own temp, read from tempfile, never forced
assert te.default_temp_parent().resolve() == temp, (te.default_temp_parent(), temp)
evidence = {}
root = te.gate_root(evidence=evidence)  # a top-level gate allocation by the product's own code
container = root.parent
try:
    assert root.name == "w" and re.fullmatch(r"obs-preflight-[^/\\]+", container.name), (root.name, container.name)
    assert container.parent.resolve() == temp, (container.parent, temp)
    identity = evidence.get("scratch_ownership") or {}
    assert identity.get("schema_version") == 2 and identity.get("path") == str(container), identity
    nonce = identity.get("nonce", "")
    assert len(nonce) == 32 and all(c in "0123456789abcdef" for c in nonce), "no nonce"
    assert (container / te.SCRATCH_CONTAINER_MARKER).read_text().strip() == nonce, "marker differs from the identity"
    assert (container / te.PREFLIGHT_OWNER_MARKER).is_file(), "no preflight owner record"
finally:
    shutil.rmtree(container, ignore_errors=True)  # the witness's own cleanup of its probe, not the product's
print("WITNESS_WINDOWS " + json.dumps({"temp": str(temp), "shape": "obs-preflight-*/w",
                                       "probe_removed_by_witness": not container.exists()}), flush=True)
'''


class CheckFailed(Exception):
    def __init__(self, message, detail=None):
        super().__init__(message)
        self.detail = detail or {"fault": "assertion_failed"}


def check(condition, message, detail=None):
    if not condition:
        raise CheckFailed(message, detail)


def check_record(record):
    flags = {"diagnostics_incomplete": record.get("diagnostics_incomplete") is not False,
             "has_evidence_errors": record.get("evidence_errors") != []}
    check(not any(flags.values()), "gate evidence is incomplete", {"fault": "incomplete_gate_record", **flags})


def git(repo, *args):
    done = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, encoding="utf-8", errors="replace",
                          timeout=120)
    check(done.returncode == 0, f"git {' '.join(args)}: {done.stderr.strip()}")
    return done.stdout.strip()


def fstype(path):
    return subprocess.check_output(["findmnt", "-n", "-o", "FSTYPE", "-T", str(path)], text=True).strip()


def prepare_pair(repo, destination, ids):
    """Baseline and candidate checkouts, taken from the QA commit's own immutable ancestry."""
    def only_parent(commit, what):
        parents = git(repo, "rev-list", "--parents", "-n", "1", commit).split()[1:]
        check(len(parents) == 1, f"the {what} commit must have exactly one parent, has {len(parents)}")
        return parents[0]

    qa = git(repo, "rev-parse", "HEAD")
    candidate = only_parent(qa, "QA")
    baseline = only_parent(candidate, "product")
    qa_changes = git(repo, "diff", "--no-renames", "--name-only", candidate, qa).splitlines()
    check(sorted(qa_changes) == sorted(QA_PATHS), "HEAD must change exactly the two witness files")
    changed = git(repo, "diff", "--name-only", baseline, candidate).splitlines()
    for path in ("ouroboros/test_environment.py", "scripts/safe_test.py"):
        check(path in changed, f"the product commit does not change {path}")
    check(not any(p in QA_PATHS or p.startswith(QA_DIR) for p in changed), "the product commit carries QA files")
    # Existing tests are fine as controls: only that each id's file is in the candidate. The exact node id
    # must then run and pass (pytest + JUnit), which is the real check; no second test-name parser here.
    check(len(set(ids)) == len(ids), "a node id is listed twice")
    for path in sorted({nodeid.split("::")[0] for nodeid in ids}):
        known = subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{candidate}:{path}"], capture_output=True)
        check(known.returncode == 0, f"{path} is not in the candidate")
    check(git(repo, "rev-parse", f"{baseline}:uv.lock") == git(repo, "rev-parse", f"{candidate}:uv.lock"),
          "uv.lock differs: one environment cannot serve both products")
    pair = {"qa_commit": qa, "product_paths_changed": changed}
    for label, commit in (("baseline", baseline), ("candidate", candidate)):
        root = destination / label
        git(repo, "worktree", "add", "--detach", str(root), commit)
        pair[label] = {"commit": commit, "tree": git(root, "rev-parse", "HEAD^{tree}"),
                       "version": git(root, "show", f"{commit}:VERSION"), "root": str(root.resolve())}
    return pair


def make_fixture(source, fact_path):
    (source / "tests").mkdir(parents=True)
    (source / "sentinel.bin").write_bytes(SENTINEL)
    (source / "fact_path.txt").write_text(str(fact_path))
    (source / "pytest.ini").write_text("[pytest]\naddopts =\n")
    (source / "tests" / "test_witness.py").write_text(FIXTURE_TEST)
    git(source, "init", "-q")
    git(source, "config", "user.name", "witness")
    git(source, "config", "user.email", "witness@example.invalid")
    git(source, "add", ".")
    git(source, "commit", "-qm", "witness fixture")
    return git(source, "rev-parse", "HEAD^{tree}")


class Witness:
    def __init__(self, mode, out, python, pair, ids=(), once_ids=()):
        self.mode, self.out, self.python, self.pair = mode, out, python, pair
        self.ids, self.once_ids = ids, once_ids
        self.source, self.fact_path = out / "source", out / "fact.json"
        self.cases = []
        self.logs = out / "logs"
        self.logs.mkdir()
        disk = mode == "disk"
        self.default_parent = {"baseline": "/tmp", "candidate": "/var/tmp" if disk else "/tmp"}
        # An explicit parent is the one the candidate would NOT have picked by itself.
        self.explicit_parent = "/tmp" if disk else "/var/tmp"

    def run(self, label, command, cwd, evidence, timeout=900, extra_env=None):
        env = {**os.environ, "OUROBOROS_AGENT_PYTHON": self.python,
               "OUROBOROS_APP_ROOT": str(self.out / "app"), "OUROBOROS_DATA_DIR": str(self.out / "app" / "data"),
               "OUROBOROS_TEST_EVIDENCE_ROOT": str(evidence), **(extra_env or {})}
        log = self.logs / f"{label}.log"
        began = time.monotonic()
        with log.open("wb") as stream:
            done = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
        wall = time.monotonic() - began
        return done.returncode, log.read_text(encoding="utf-8", errors="replace"), wall

    def safe_test(self, root, evidence, parent, command):
        chosen = ["--temp-parent", parent] if parent else []
        return [self.python, "-I", "-S", str(Path(root) / "scripts" / "safe_test.py"),
                "--evidence-dir", str(evidence), *chosen, "--", *command]

    def observe(self, label, kind, variant, parent):
        """One run of the fixture test. KIND: gate | manual-default | manual-explicit | nested-gate."""
        root = self.pair[variant]["root"]
        evidence = self.out / "evidence" / label
        evidence.mkdir(parents=True)
        gate = [self.python, "-c", GATE_DRIVER, root, str(self.source)]
        pytest = [self.python, "-m", "pytest", "-c", str(self.source / "pytest.ini"), "--rootdir", str(self.source),
                  "-p", "no:cacheprovider", "-q", str(self.source / "tests" / "test_witness.py")]
        if kind == "gate":
            command = gate
        else:
            command = self.safe_test(root, evidence, parent if kind == "manual-explicit" else None,
                                     gate if kind == "nested-gate" else pytest)
        self.fact_path.unlink(missing_ok=True)
        before = {path: shutil.disk_usage(path).used for path in ("/tmp", "/var/tmp")}
        code, output, wall = self.run(label, command, root, evidence)
        check(code == 0, f"exit {code}", {"fault": "child_exit", "exit": code})
        check(self.fact_path.is_file(), "exit 0 but the fixture test did not run")
        fact = json.loads(self.fact_path.read_text())

        scratch = Path(fact["scratch"])
        wanted = fstype(parent)
        check(fact["sentinel_sha256"] == hashlib.sha256(SENTINEL).hexdigest(), "the tracked sentinel differs")
        for place in ("scratch", "temp", "socket"):
            check(fact["fstype"][place] == wanted, f"{place} is on {fact['fstype'][place]}, expected {wanted}")
        check(scratch in Path(fact["socket"]).parents, f"socket {fact['socket']} is outside scratch {scratch}")
        check(len(os.fsencode(fact["socket"])) < 108, "socket path exceeds AF_UNIX")

        if kind in ("gate", "nested-gate"):
            check(fact["checkout"] == fact["cwd"] == str(scratch / "repo"),
                  f"the test did not run in the gate's own worktree: {fact['checkout']}, cwd {fact['cwd']}")
            check(fact["fstype"]["checkout"] == wanted, f"worktree is on {fact['fstype']['checkout']}, not {wanted}")
            check(not fact["product"], f"the gate's test can import a product it should not see: {fact['product']}")
        else:
            check(fact["cwd"] == root, f"manual command ran in {fact['cwd']}, not the {variant} checkout")
            check(Path(root) in Path(fact["product"]).parents,
                  f"manual command imports {fact['product'] or 'no product'}, not the {variant} checkout")

        if kind == "gate":
            container = scratch.parent
            check(scratch.name == "w" and container.name.startswith("obs-preflight-")
                  and str(container.parent) == parent, f"gate root {scratch} is not obs-preflight-*/w under {parent}")
            (record,) = evidence.glob("*/result.json")
            record = json.loads(record.read_text())
            check(record["verdict"] is None and record["cleanup"] == "released",
                  f"gate verdict {record['verdict']!r}, cleanup {record['cleanup']!r}")
            check(not container.exists(), f"gate scratch still exists: {container}")
            if variant == "candidate":  # the owner is recorded: the issued identity names this very container
                owner_id = record.get("scratch_ownership") or {}
                check(owner_id.get("path") == str(container) and owner_id.get("schema_version") == 2,
                      f"the gate's record does not name its owner {container}: {owner_id}")
                check_record(record)
        else:
            # Under safe_test the owner root is ob-*; a nested gate lives one level below it.
            owner = scratch.parent if kind == "nested-gate" else scratch
            check(owner.name.startswith("ob-") and str(owner.parent) == parent,
                  f"safe_test owner {owner} is not ob-* under {parent}")
            if kind == "nested-gate":
                check(scratch.name.startswith("c"), f"nested gate root {scratch.name} is not the owner's process temp")
            ends = [line for line in output.splitlines()
                    if line.startswith(("SAFE_TEST_RELEASED ", "SAFE_TEST_RETAINED "))]
            check(len(ends) == 1 and ends[0].split(" ", 1)[1] == str(owner), f"safe_test final line: {ends}")
            fact["owner_end"] = ends[0].split(" ", 1)[0]
            # The last line is the tree's own state: a released tree is gone, a retained one is there.
            word = fact["owner_end"]
            check((word == "SAFE_TEST_RETAINED") == owner.exists(),
                  f"safe_test says {word} for {owner}, but the tree "
                  f"{'is' if owner.exists() else 'is not'} there")

        return {"parent": parent, "fstype": wanted, "wall_s": wall, "test_s": fact["test_s"],
                "buffered_s": fact["buffered_s"], "fsync_s": fact["fsync_s"],
                "fixture_bytes": {"tracked_sentinel": fact["sentinel_bytes"], "written_by_test": fact["written_bytes"]},
                "held_mib": {path: round((fact["used"][path] - before[path]) / 2**20, 1) for path in before},
                "socket_path_bytes": len(os.fsencode(fact["socket"])), "socket_exchange": fact["socket_exchange"],
                **({"owner_end": fact["owner_end"]} if "owner_end" in fact else {})}

    def product_tests(self, label, ids, timeout=1200, native_default=False):
        """The candidate's own tests, by node id: each must run and pass on this platform."""
        root = self.pair["candidate"]["root"]
        evidence = self.out / "evidence" / label
        evidence.mkdir(parents=True)
        junit = self.out / f"{label}-junit.xml"  # raw report stays on the runner: never uploaded or printed
        command = self.safe_test(root, evidence, None, [  # no --temp-parent: the launcher picks its own default
            self.python, "-m", "pytest", "-o", "addopts=", "-v", "-rs", "-p", "no:cacheprovider",
            f"--junitxml={junit}", *ids])
        code, output, wall = self.run(label, command, root, evidence, timeout=timeout)
        detail = {"exit": code, "wall_s": round(wall, 1)}
        check(junit.is_file(), "no JUnit report", {**detail, "fault": "junit_missing"})
        try:
            report = read_junit(junit, ids)
        except (OSError, ET.ParseError) as exc:
            raise CheckFailed("cannot read JUnit", {**detail, "fault": "junit_unreadable"}) from exc
        check(code == 0 and report["total"] == report["passed"] == len(ids)
              and not report["missing_required"] and not report["not_passed"],
              "selected cases did not all pass exactly once",
              {**detail, "fault": "selected_tests_not_passed", "total": report["total"],
               "passed": report["passed"], "failed_ids": report["required_not_passed"],
               "missing_ids": report["missing_required"]})
        extra = {}
        if native_default:  # the launcher's own default parent is the OS temp; its final line is the tree's state
            ends = [line for line in output.splitlines() if line.startswith(("SAFE_TEST_RELEASED ", "SAFE_TEST_RETAINED "))]
            check(len(ends) == 1, f"safe_test printed {len(ends)} final lines")
            word, owner = ends[0].split(" ", 1)
            owner = Path(owner)
            check(owner.parent.resolve() == Path(tempfile.gettempdir()).resolve() and owner.name.startswith("ob-"),
                  "the launcher's owner root is not ob-* directly under the OS temp")
            check((word == "SAFE_TEST_RETAINED") == owner.exists(),
                  f"safe_test says {word}, but the owner tree {'is' if owner.exists() else 'is not'} there")
            extra = {"launcher_end": word, "launcher_parent_is_os_temp": True}
        return {**report, "wall_s": wall, "ids": len(ids), **extra}

    def windows_temp(self, label):
        root = self.pair["candidate"]["root"]
        code, output, wall = self.run(label, [self.python, "-c", WINDOWS_DRIVER, root], root, self.out / "evidence" / label)
        check(code == 0, f"exit {code}", {"fault": "child_exit", "exit": code})
        line = next((row for row in output.splitlines() if row.startswith("WITNESS_WINDOWS ")), None)
        check(line is not None, "the Windows temp driver printed no result")
        facts = json.loads(line[len("WITNESS_WINDOWS "):])
        check(facts["probe_removed_by_witness"], "the probe's allocation could not be cleaned")
        return {"gate_root_shape": facts["shape"], "temp": facts["temp"], "wall_s": wall}

    def run_windows(self):
        label = f"{len(self.cases):02d}-windows-temp-candidate"
        self.case("windows-temp", "candidate", lambda: self.windows_temp(label))
        label = f"{len(self.cases):02d}-product-tests-candidate"
        self.case("product-tests", "candidate",
                  lambda: self.product_tests(label, self.ids, native_default=True))

    def retained_record(self, label):
        """The candidate's own record of a deliberately retained gate root, on this Linux host.

        The candidate's fresh allocator picks the parent (its own mount table, no monkeypatching), the
        candidate's finisher saves the outcome, the candidate's custody reader reads the saved record
        back. The witness checks the facts itself: the issued identity, the record's own fields, the
        container's real parent and filesystem, the reader's answer, and the bytes that stayed.
        """
        variant = "candidate"
        root = self.pair[variant]["root"]
        data_root, task_id = self.out / "retained-data", "witness-retained"
        data_root.mkdir(parents=True, exist_ok=True)
        out = self.out / "retained"
        out.mkdir(parents=True, exist_ok=True)
        command = [self.python, "-c", RETAINED_DRIVER, str(root), str(data_root), task_id, str(out)]
        code, output, wall = self.run(label, command, root, out / "evidence")
        check(code == 0, f"exit {code}", {"fault": "child_exit", "exit": code})
        line = next((row for row in output.splitlines() if row.startswith("WITNESS_RETAINED ")), None)
        check(line is not None, "the retained-record driver printed no result")
        facts = json.loads(line[len("WITNESS_RETAINED "):])

        identity, result, row = facts["identity"], facts["result"], facts["record"]
        container, gate_root = Path(facts["container"]), Path(facts["gate_root"])
        parent = Path(self.default_parent[variant])
        # The real parent on this host: the container sits under the parent the candidate picked for itself.
        check(container.parent == parent,
              f"the retained container {container} is not under {parent}, the parent this host chose")
        check(gate_root.parent == container and gate_root.name == "w",
              f"the gate root {gate_root} is not the container's own workspace")
        check(fstype(container) == fstype(parent),
              f"the retained container is on {fstype(container)}, not {fstype(parent)}")
        # The issued identity: the allocator's own, carried by the record and by the container's marker.
        check(identity.get("schema_version") == 2 and identity.get("path") == str(container),
              f"the issued identity does not name this container: {identity}")
        check(len(identity.get("nonce", "")) == 32 and all(c in "0123456789abcdef" for c in identity["nonce"]),
              f"the issued identity has no nonce: {identity}")
        check(facts["marker"].strip() == identity["nonce"],
              "the container's nonce marker differs from the issued identity")
        # The saved record: the gate's own outcome, and the task's scratch record beside it.
        check_record(result)
        check(result["cleanup"] == "retained", f"the gate did not retain its root: cleanup {result['cleanup']!r}")
        check(bool(result["retention_reason"]), "the gate recorded no retention reason")
        check(result.get("scratch_ownership") == identity,
              "the gate's record carries another identity than the one the allocator issued")
        check(result["kept"] and result["kept"][0]["path"] == str(gate_root),
              f"the gate recorded other kept paths: {result['kept']}")
        check(row is not None, f"no scratch record was saved at {facts['record_path']}")
        check({key: row.get(key) for key in identity} == identity,
              f"the saved record carries another identity: {row}")
        check(row.get("kept") == result["kept"], "the saved record and the gate's record disagree on what stayed")
        check(not facts["reader_error"], f"the custody reader refused the saved record: {facts['reader_error']}")
        check(facts["reader"] == str(container),
              f"the custody reader names {facts['reader']}, not the container {container}")
        # The saved bytes: the payload the retained tree still holds, read by the witness itself.
        payload = gate_root / "witness-payload.bin"
        check(payload.is_file(), f"the retained tree holds no payload: {payload}")
        check(hashlib.sha256(payload.read_bytes()).hexdigest() == facts["payload_sha256"],
              "the retained bytes differ from the ones the driver wrote")
        check(facts["payload_sha256"] == EXPECTED_PAYLOAD_SHA256 and facts["payload_bytes"] == EXPECTED_PAYLOAD_BYTES,
              f"the retained payload is {facts['payload_bytes']} B / {facts['payload_sha256']}, not the expected ones")
        check(payload.stat().st_size == EXPECTED_PAYLOAD_BYTES
              and hashlib.sha256(payload.read_bytes()).hexdigest() == EXPECTED_PAYLOAD_SHA256,
              "the bytes on disk differ from the independently expected payload")
        return {"parent": str(parent), "fstype": fstype(parent), "wall_s": wall, "test_s": 0.0,
                "buffered_s": 0.0, "fsync_s": 0.0,
                "fixture_bytes": {"tracked_sentinel": 0, "written_by_test": facts["payload_bytes"]},
                "held_mib": {"/tmp": 0.0, "/var/tmp": 0.0}, "socket_path_bytes": 0, "socket_exchange": "",
                "retained_container": str(container), "retained_root": str(gate_root),
                "identity": identity, "record_path": facts["record_path"], "kept": result["kept"],
                "retention_reason": result["retention_reason"], "cleanup": result["cleanup"],
                "payload_sha256": facts["payload_sha256"], "reader": facts["reader"]}

    def final_check(self):
        root = Path(self.pair["candidate"]["root"])
        base = Path(self.pair["baseline"]["root"])
        porcelain = ("status", "--porcelain", "--untracked-files=all")
        env = {"PYTHONDONTWRITEBYTECODE": "1", "OURO_BOOK_GROWTH_MODE": "block",
               "OURO_SIZE_RATCHET_BASE_REF": self.pair["baseline"]["commit"]}
        check(not any(git(p, *porcelain) for p in (root, base)), "dirty input tree",
              {"fault": "dirty_checkout_before"})

        def run(label, at, *args):
            return self.run(label, [self.python, *args], at, self.out, extra_env=env)

        def pytest_at(label, at, args):
            xml = self.out / f"{label}.xml"
            rc, _, wall = run(label, at, "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider",
                              "-q", f"--junitxml={xml}", *args)
            try:
                cases = list(ET.parse(xml).getroot().iter("testcase"))
                rows = {(c.get("classname", ""), c.get("name", "")):
                        next((tag for tag in ("error", "failure", "skipped") if c.find(tag) is not None), "passed")
                        for c in cases}
                return rc, round(wall, 1), rows if len(rows) == len(cases) else {}
            except (OSError, ET.ParseError):
                return rc, round(wall, 1), {}

        def node_id(key):
            parts = key[0].split(".")
            for n in range(len(parts), 0, -1):
                path = "/".join(parts[:n]) + ".py"
                if path.startswith("tests/") and (root / path).is_file():
                    return "::".join((path, *parts[n:], key[1]))
            return None

        structure = ("tests/test_docs_sync.py", "tests/test_domain_manifest.py", "tests/test_domain_report.py",
                     "tests/test_architecture_facts.py", "tests/test_generated_inventories.py")
        code, output, _ = run("final-size-modules", root, "-c",
                              "import json; from pathlib import Path; "
                              "from scripts.post_merge_check import size_modules; "
                              "print(json.dumps(size_modules(Path.cwd())))")
        try:
            size = json.loads(output) if code == 0 else None
        except ValueError:
            size = None

        detail = {"pytest": {}, "baseline_comparison": {}}
        ok = True
        for lane, args in (("structure", structure), ("size", ("-m", "size_ratchet", *size) if size else ())):
            if not args:
                detail["pytest"][lane] = {"fault": "size_modules_unavailable"}
                ok = False
                continue
            rc, wall, rows = pytest_at(f"final-{lane}", root, args)
            bad = {key: result for key, result in rows.items() if result != "passed"}
            detail["pytest"][lane] = {"exit": rc, "wall_s": wall, "cases": len(rows),
                                      "not_passed": {node_id(k) or "::".join(k): v for k, v in bad.items()}}
            ok = ok and rc == 0 and bool(rows) and not bad
            for index, (key, result) in enumerate(bad.items()):
                node = node_id(key)
                if node is None:
                    continue  # collector/unnamed failure; there is no exact test to replay
                old_rc, old_wall, old_rows = pytest_at(f"baseline-{lane}-{index}", base, [node])
                old = old_rows.get(key) if len(old_rows) == 1 else None
                classification = "baseline_inconclusive"
                if result == "failure" and old == "passed" and old_rc == 0:
                    classification = "candidate_only_failure"
                elif result == old == "failure" and old_rc == 1:
                    classification = "also_failed_on_baseline"
                detail["baseline_comparison"][node] = {
                    "candidate": result, "baseline": old, "baseline_exit": old_rc,
                    "baseline_wall_s": old_wall, "classification": classification}

        rc, output, wall = run("final-ruff-f", root, "-m", "ruff", "check", ".", "--select", "F",
                               "--no-cache", "--output-format", "json")
        try:
            lint = [(r["code"], Path(r["filename"]).resolve().relative_to(root).as_posix(),
                     r["location"]["row"]) for r in json.loads(output)]
        except (TypeError, ValueError, KeyError):
            lint = None
        detail["ruff_f"] = {"exit": rc, "wall_s": round(wall, 1), "findings": lint}
        detail["dirty_checkout"] = any(git(p, *porcelain) for p in (root, base))
        check(ok and rc == 0 and lint == [] and not detail["dirty_checkout"], "final checks not clean", detail)
        return {"detail": detail}

    def case(self, name, variant, action):
        began = time.monotonic()
        try:
            row = {"case": name, "product": variant, "ok": True, **action()}
        except Exception as exc:
            row = {"case": name, "product": variant, "ok": False,
                   "detail": exc.detail if isinstance(exc, CheckFailed) else {"fault": type(exc).__name__}}
        row["case_s"] = round(time.monotonic() - began, 1)
        self.cases.append(row)
        print("WITNESS_CASE", name, variant, "PASS" if row["ok"] else "FAIL", row["case_s"], flush=True)

    def run_all(self):
        def fixture(kind, variant, parent):
            label = f"{len(self.cases):02d}-{kind}-{variant}"
            self.case(kind, variant, lambda: self.observe(label, kind, variant, parent))

        for round_index in range(GATE_ROUNDS):  # alternate which product goes first
            order = ("baseline", "candidate") if round_index % 2 == 0 else ("candidate", "baseline")
            for variant in order:
                fixture("gate", variant, self.default_parent[variant])
        for variant in ("baseline", "candidate"):
            fixture("manual-default", variant, self.default_parent[variant])
            fixture("manual-explicit", variant, self.explicit_parent)
            fixture("nested-gate", variant, self.default_parent[variant])
        label = f"{len(self.cases):02d}-product-tests-candidate"
        self.case("product-tests", "candidate", lambda: self.product_tests(label, self.ids))
        if self.once_ids:  # the real nested Node + manager gate with two workers: once, on the disk job only
            label = f"{len(self.cases):02d}-nested-node-candidate"
            self.case("nested-node", "candidate", lambda: self.product_tests(label, self.once_ids, timeout=1500))
        # The retained record: the candidate only, once per mode, on the host's real Linux carrier.
        label = f"{len(self.cases):02d}-retained-record-candidate"
        self.case("retained-record", "candidate", lambda: self.retained_record(label))


def junit_key(nodeid):
    """tests/test_x.py::Cls::test_y[p] -> JUnit (classname, name)."""
    path, *middle, name = nodeid.split("::")
    return ".".join([path[:-3].replace("/", "."), *middle]), name


def read_junit(path, ids):
    cases = list(ET.parse(path).getroot().iter("testcase"))
    key = lambda case: (case.get("classname"), case.get("name"))
    bad = {key(case): tag for case in cases for tag in ("failure", "error", "skipped") if case.find(tag) is not None}
    seen = {key(case) for case in cases}
    wanted = {junit_key(nodeid): nodeid for nodeid in ids}
    return {"total": len(cases), "passed": len([c for c in cases if key(c) not in bad]),
            "not_passed": {f"{k[0]}::{k[1]}": tag for k, tag in bad.items()},
            "missing_required": [wanted[k] for k in wanted if k not in seen],
            "required_not_passed": [wanted[k] for k in wanted if k in bad]}


def summary(mode, mounts, pair, cases, fatal):
    if mode == "windows":
        required = [("windows-temp", "candidate"), ("product-tests", "candidate")]
    elif mode == "final":
        required = [("final-check", "candidate")]
    else:
        required = [(case, variant) for variant in ("baseline", "candidate")
                    for case in ("gate",) * GATE_ROUNDS + ("manual-default", "manual-explicit", "nested-gate")]
        required += [("product-tests", "candidate"), ("retained-record", "candidate")]
        if mode == "disk":
            required.append(("nested-node", "candidate"))
    actual = [(r["case"], r["product"]) for r in cases if r["ok"]]
    ok = not fatal and len(cases) == len(required) and sorted(actual) == sorted(required)
    lines = [f"## #5072 witness, {mode}: {'PASS' if ok else 'FAIL'}", ""]
    if mounts:
        lines.append(f"`/tmp` {mounts['/tmp']} · `/var/tmp` {mounts['/var/tmp']}")
    if pair:
        for label in ("baseline", "candidate"):
            p = pair[label]
            lines.append(f"- {label}: commit `{p['commit']}`, tree `{p['tree']}`, VERSION `{p['version']}`")
    if fatal:
        lines += ["", f"Stopped before the cases: {fatal}"]
    good = [row for row in cases if row["ok"] and row["case"] not in ("product-tests", "nested-node", "retained-record", "windows-temp", "final-check")]
    if good:
        lines += ["", "Same 8 MiB tracked checkout; the test writes 64 MiB twice (buffered, then fsync per file).",
                  "Times are seconds, medians where runs > 1. \"Held\" is the growth of each filesystem's used",
                  "space while the test's files exist (approximate on the shared disk).", "",
                  "| run | product | scratch under | runs | buffered | fsync | whole test | wall | held /tmp MiB | held /var/tmp MiB |",
                  "|---|---|---|--:|--:|--:|--:|--:|--:|--:|"]
        groups = {}
        for row in good:
            groups.setdefault((row["case"], row["product"]), []).append(row)
        for (name, variant), rows in sorted(groups.items()):
            def median(get):
                return statistics.median(get(row) for row in rows)
            lines.append(
                f"| {name} | {variant} | `{rows[0]['parent']}` ({rows[0]['fstype']}) | {len(rows)} "
                f"| {median(lambda r: r['buffered_s']):.2f} | {median(lambda r: r['fsync_s']):.2f} "
                f"| {median(lambda r: r['test_s']):.2f} | {median(lambda r: r['wall_s']):.1f} "
                f"| {median(lambda r: r['held_mib']['/tmp']):.0f} | {median(lambda r: r['held_mib']['/var/tmp']):.0f} |")
    for row in cases:
        if row["ok"] and row["case"] in ("product-tests", "nested-node"):
            lines += ["", f"Candidate {row['case']}: {row['ids']} named node ids, {row['passed']}/{row['total']} "
                          f"cases passed, none skipped, {row['wall_s']:.0f} s."]
            if "launcher_end" in row:
                lines += [f"safe_test default parent was the OS temp; its owner root ended {row['launcher_end']} "
                          "(removal by the product's own release)."]
        if row["ok"] and row["case"] == "windows-temp":
            lines += ["", f"Windows: a top-level gate allocated `{row['gate_root_shape']}` directly in the OS temp with a "
                          "schema-2 identity and its nonce marker; that probe was removed by the witness, not by the "
                          "product."]
        if row["ok"] and row["case"] == "retained-record":
            lines += ["", f"Retained root on {row['fstype']}: clean diagnostics, matching schema-2 custody "
                          f"record, {row['fixture_bytes']['written_by_test']} B, sha256 `{row['payload_sha256']}`."]
        if row["case"] == "final-check" or not row["ok"]:
            state = "PASS" if row["ok"] else "FAIL"
            facts = row.get("detail") or {}
            lines.append(f"- {row['case']} / {row['product']}: {state}, {row['case_s']} s")
            if facts:
                lines.append("  - " + json.dumps(facts, sort_keys=True))
    return ok, "\n".join(lines) + "\n\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("disk", "fallback", "windows", "final"), required=True)
    parser.add_argument("--ids", type=Path, help="node ids that must pass on this platform, one per line")
    parser.add_argument("--once-ids", type=Path, help="node ids run once (real nested Node/manager gate), disk mode only")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--python", required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    mounts, pair, witness, fatal, tree = {}, {}, None, "", ""
    try:
        read = lambda path: tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                                  if line.strip() and not line.lstrip().startswith("#")) if path else ()
        ids, once_ids = read(args.ids), read(args.once_ids)
        check(bool(ids) == (args.mode != "final"), "ids are required except in final mode")
        check(bool(once_ids) == (args.mode == "disk"),
              "the once-only ids are required in the disk-mode job and forbidden in every other mode")
        check(all("::" in nodeid and nodeid.startswith("tests/") for nodeid in ids + once_ids),
              "every id must look like tests/<file>.py::<test>")
        if args.mode == "windows":
            check(sys.platform == "win32", "Windows only")
        else:
            check(sys.platform.startswith("linux"), "Linux only")
            check(os.getuid() != 0, "run as an unprivileged user")
        if args.mode not in ("windows", "final"):
            mounts = {path: fstype(path) for path in ("/tmp", "/var/tmp")}
            check(mounts["/tmp"] == "tmpfs", f"/tmp is {mounts['/tmp']}, not tmpfs")
            wanted = DISK_FS if args.mode == "disk" else ("tmpfs",)
            check(mounts["/var/tmp"] in wanted, f"/var/tmp is {mounts['/var/tmp']}, not {'/'.join(wanted)}")
            check(os.stat("/tmp").st_dev != os.stat("/var/tmp").st_dev, "/tmp and /var/tmp share a filesystem")
        installed = subprocess.run([args.python, "-I", "-c",
                                    "import importlib.util as u; raise SystemExit(u.find_spec('ouroboros') is not None)"])
        check(installed.returncode == 0, "the environment has ouroboros installed: both products could resolve to it")
        pair = prepare_pair(args.repo.resolve(), out / "src", ids + once_ids)
        witness = Witness(args.mode, out, args.python, pair, ids, once_ids)
        if args.mode == "windows":
            witness.run_windows()
        elif args.mode == "final":
            witness.case("final-check", "candidate", witness.final_check)
        else:
            tree = make_fixture(out / "source", out / "fact.json")
            witness.run_all()
    except Exception as exc:
        fatal = type(exc).__name__
    cases = witness.cases if witness else []
    ok, text = summary(args.mode, mounts, pair, cases, fatal)
    (out / "summary.md").write_text(text)
    (out / "result.json").write_text(json.dumps(
        {"ok": ok, "mode": args.mode, "mounts": mounts, "pair": pair, "fixture_tree": tree, "fatal": fatal,
         "cases": cases}, indent=2))
    print(text)
    print(f"WITNESS_{'PASS' if ok else 'FAIL'} {args.mode}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
