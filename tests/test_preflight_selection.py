"""Selected execution, honest inventory and the full-only consumer boundaries."""
import json
import pathlib
from types import SimpleNamespace

import pytest

from ouroboros import commit_admission as admission, preflight_runner as pr, test_selection as selection
from ouroboros.preflight_qualification import adoption_test_evidence
from tests.test_preflight_runner import _make_repo, _commit_all
from tests._preflight_gate import _git, _usable_node, receipt_python  # noqa: F401 -- dependency-only lane fixture
from tests.test_selected_test_cli import TEMPLATE_FIELDS, plugin_values
from ouroboros.preflight_qualification import full_proof_error
from tests.test_selected_test_cli import refuse_long_pytest_launches



@pytest.fixture
def candidate(tmp_path, monkeypatch, receipt_python):  # noqa: F811 -- pytest fixture injection
    monkeypatch.setenv("OUROBOROS_AGENT_PYTHON", receipt_python)
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TEST_WORKERS", "2")
    monkeypatch.setenv("OURO_TEST_WORKER_BUDGET", "2")  # nested slots: the selected gate must really run two workers
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_TIMEOUT_SEC", raising=False)
    monkeypatch.setattr(selection, "FLOOR_TESTS", {"tests/test_floor.py": "floor witness"})
    repo = _make_repo(tmp_path, {
        ".gitignore": "__pycache__/\n.pytest_cache/\n",
        "tests/test_floor.py": "def test_floor(): assert True\n",
        "leaf.py": "value = 1\n",
        "tests/test_leaf.py": "from leaf import value\ndef test_leaf(): assert value == 2\n",
        "tests/test_unrelated.py": "raise AssertionError('unrelated collection must be skipped')\n",
    })
    (repo / "leaf.py").write_text("value = 2\n", encoding="utf-8")
    return SimpleNamespace(repo_dir=repo, drive_root=tmp_path / "data", task_id="selected-proof",
                           task_metadata={}, current_task_type="task", emit_progress_fn=lambda *a: None)


def test_real_selected_run_records_inventory_and_cannot_qualify_managed_update(candidate, monkeypatch):
    from ouroboros import preflight_receipts
    from ouroboros.tools import git

    ctx = candidate
    assert pr.run_hermetic_pytest(ctx.repo_dir, ctx=ctx, selected=True, phase=pr.PRE_COMMIT_PHASE) is None
    proof = ctx._preflight_test_proof
    assert proof and proof.tier == "selected"
    assert not admission.preflight_test_proof_matches(ctx, ctx.repo_dir)
    assert admission.preflight_test_proof_matches(ctx, ctx.repo_dir, require_full=False)
    assert not admission.preflight_test_workload_unchanged(proof, ctx.repo_dir, timeout=None, pytest_args=None)
    assert full_proof_error(ctx, ctx.repo_dir)
    monkeypatch.setattr(git, "_authorized_managed_update_resolver", lambda c: True)
    assert git._managed_candidate_needs_proof(ctx)  # it was not measured from the official version
    row = ctx._preflight_test_disclosure
    assert row["tier"] == "selected" and row["candidate"] == proof.tree
    assert row["base"] == proof.head and row["policy"] == proof.selection.policy
    assert row["expected_files"] == ["tests/test_floor.py", "tests/test_leaf.py"]
    assert row["omitted_files"] == 1
    assert row["receipt"]["status"] == "declined"
    assert "selected" in row["receipt"]["reason"]
    assert not list(ctx.drive_root.glob("state/preflight_receipts/*.json"))
    inventory = row["inventory"]  # durable records keep counts, a digest and only the ids worth reading
    assert inventory["parallel"]["expected"] == inventory["parallel"]["executed"] == 2
    assert inventory["parallel"]["missing"] == inventory["parallel"]["unexpected"] == []
    assert len(inventory["parallel"]["digest"]) == 64 and inventory["serial"]["expected"] == 0
    exhibit = preflight_receipts.execution_exhibit(ctx)
    assert exhibit["tier"] == "selected" and exhibit["inventory"] == inventory
    assert "selected" in preflight_receipts.execution_section(exhibit)
    monkeypatch.setattr(pr, "_execute_pytest_pass", lambda *a: pytest.fail("unchanged selected proof should reuse"))
    assert pr.run_hermetic_pytest(ctx.repo_dir, ctx=ctx, selected=True, phase=pr.PRE_COMMIT_PHASE) is None
    assert ctx._preflight_test_disclosure["action"] == "reused"
    assert ctx._preflight_test_disclosure["inventory"] == inventory


@pytest.mark.skipif(not _usable_node(), reason="no Node.js >= 20.11 here, so the Node lane cannot run")
def test_a_server_change_runs_the_node_floor_never_a_red_web_test_beside_it_and_its_proof_binds_the_six(candidate,
                                                                                                       monkeypatch):
    """#5253 over the real gate and ``preflight_test_workload``: the base carries the six Node floor tests and a red
    seventh web test, the candidate changes one ordinary server file. The selected run is green because its Node lane
    ran the floor alone; its proof binds those six (a workload naming every web test, or a lane running them, would
    run the seventh red or fail the scope match), the disclosure and the reviewer exhibit name the floor, and the
    unchanged candidate reuses the proof without starting a lane."""
    from ouroboros import preflight_receipts

    ctx, floor = candidate, sorted(selection.NODE_FLOOR_TESTS)
    for path in floor:
        (ctx.repo_dir / "web" / path).parent.mkdir(parents=True, exist_ok=True)
        (ctx.repo_dir / "web" / path).write_text("const test = require('node:test');\ntest('floor', () => {});\n",
                                                 encoding="utf-8")
    (ctx.repo_dir / "web/tests/zz_red_sentinel.test.js").write_text(
        "const test = require('node:test');\nconst assert = require('node:assert');\n"
        "test('beyond the floor', () => assert.fail('a server change ran a web test beyond the Node floor'));\n",
        encoding="utf-8")
    _git(ctx.repo_dir, "add", "web")  # on the base: leaf.py stays the candidate's only change
    _git(ctx.repo_dir, "commit", "-qm", "web suite")
    assert pr.run_hermetic_pytest(ctx.repo_dir, ctx=ctx, selected=True, phase=pr.PRE_COMMIT_PHASE) is None
    proof = ctx._preflight_test_proof
    assert proof.selection.changed == ("leaf.py",) and proof.selection.node_tests == tuple(floor)
    assert proof.workload[4][1] == tuple(floor)  # what the proof covers: the floor, never the seventh
    row = ctx._preflight_test_disclosure
    assert (row["action"], row["tier"], row["node_tests"]) == ("created", "selected", floor)
    exhibit = preflight_receipts.execution_exhibit(ctx)
    assert exhibit["node_lane"] == {"web_test_files": len(floor), "scope": "floor"} and exhibit["lanes"][0] == "node"
    assert "the selection's floor" in preflight_receipts.execution_section(exhibit)
    for lane in ("run_node_tests", "_execute_pytest_pass"):
        monkeypatch.setattr(pr, lane, lambda *a, **kw: pytest.fail("an unchanged selected proof is reused"))
    assert pr.run_hermetic_pytest(ctx.repo_dir, ctx=ctx, selected=True, phase=pr.PRE_COMMIT_PHASE) is None
    assert ctx._preflight_test_disclosure["action"] == "reused" and ctx._preflight_test_proof == proof
    again = preflight_receipts.execution_exhibit(ctx)
    assert (again["evidence"], again["node_lane"]) == ("process_proof", exhibit["node_lane"])


def test_selected_widening_executes_the_named_consumer(candidate):
    (candidate.repo_dir / "tests/test_unrelated.py").write_text(  # it read leaf.py's old value by path
        "import pathlib\nassert 'value = 1' in pathlib.Path('leaf.py').read_text(), 'unrelated collection'\n", encoding="utf-8")
    _git(candidate.repo_dir, "add", "tests/test_unrelated.py")
    _git(candidate.repo_dir, "commit", "-qm", "an indirect consumer")
    error = pr.run_hermetic_pytest(candidate.repo_dir, ctx=candidate, selected=True, phase=pr.PRE_COMMIT_PHASE,
                                  extra_tests=["tests/test_unrelated.py"], test_reason="dynamic dispatch")
    assert error and "unrelated collection" in error
    assert candidate._preflight_test_proof is None


def test_a_long_selected_scope_reaches_every_gate_pass_off_the_command_line(candidate, monkeypatch):
    """The gate launches its passes as the CLI does. A scope of non-ASCII names past one command line (on Windows
    WinError 206, which the gate would report as a missing pytest) still starts: each pass carries it in its
    inventory plugin and runs exactly the selection. The bound is far below Windows' 32,767 so that the fixture
    stays small; the property is the same."""
    from contextlib import contextmanager
    import subprocess
    import sys
    import threading

    from ouroboros import preflight_inventory as inventory
    from ouroboros.tools import shell_process
    from supervisor import update_candidate

    repo = candidate.repo_dir
    for n in range(40):
        (repo / f"tests/test_область_{n:02d}_имя_делающее_вектор_каждого_прохода_длиннее.py").write_text(
            "from leaf import value\n\n\ndef test_it():\n    assert value == 2\n", encoding="utf-8")
    inline = inventory.selection_passes(selection.select_tests(repo))[0].args
    assert len(subprocess.list2cmdline([sys.executable, "-m", "pytest", *inline])) > 3_000  # the control
    launches = refuse_long_pytest_launches(monkeypatch, limit=3_000)
    snapshot, tracked_start = update_candidate.worktree_snapshot_tree, shell_process.tracked_start
    commands = (("read-tree", "HEAD"), ("add", "-A"), ("ls-files", "-t", "--stage", "-z", "--", ":/"), ("write-tree",))
    owner, snapshots = threading.get_ident(), []

    def record_snapshot(ref, *, cwd=None):
        if threading.get_ident() != owner:
            return snapshot(ref, cwd=cwd)
        assert cwd is not None and pathlib.Path(cwd).resolve() != repo.resolve()
        published = []

        @contextmanager
        def record_start():
            with tracked_start() as publish:
                def record(proc):
                    result = publish(proc)
                    if threading.get_ident() == owner:
                        published.append((proc, proc in shell_process._active_subprocesses))
                    return result
                yield record

        with monkeypatch.context() as hooks:
            hooks.setattr(shell_process, "tracked_start", record_start)
            result = snapshot(ref, cwd=cwd)
        snapshots.append([(tuple(proc.args[1:]), proc.returncode, registered,
                           proc in shell_process._active_subprocesses) for proc, registered in published])
        return result

    with monkeypatch.context() as hooks:
        hooks.setattr(update_candidate, "worktree_snapshot_tree", record_snapshot)
        assert pr.run_hermetic_pytest(repo, ctx=candidate, selected=True, phase=pr.PRE_COMMIT_PHASE) is None
    # The long-scope guard must leave these very Git handles tracked until they exit, then retire each one.
    assert snapshots == [[(command, 0, True, False) for command in commands]], snapshots
    row = candidate._preflight_test_disclosure
    assert row["tier"] == "selected" and len(row["expected_files"]) == 2 + 40
    assert sum(not path.isascii() for path in row["expected_files"]) == 40
    scoped = [launch for launch in launches if "tests/" in launch]
    assert len(scoped) == 2  # parallel, then serial
    for launch in scoped:
        assert not [arg for arg in launch if arg.startswith(inventory.SELECT)]
    inventory_rows = row["inventory"]
    assert inventory_rows["parallel"]["expected"] == inventory_rows["parallel"]["executed"] == 2 + 40
    assert inventory_rows["parallel"]["missing"] == inventory_rows["parallel"]["unexpected"] == []


def test_apparatus_change_executes_full_and_reports_actual_failure(candidate):
    with (candidate.repo_dir / "pytest.ini").open("a", encoding="utf-8") as stream:
        stream.write("\n# verifier changed\n")
    (candidate.repo_dir / "tests/test_beyond.py").write_text("def test_beyond(): assert 0\n", encoding="utf-8")
    error = pr.run_hermetic_pytest(candidate.repo_dir, ctx=candidate, selected=True, phase=pr.PRE_COMMIT_PHASE)
    # tests/test_unrelated.py, which no selection reads, did not import before the change either: named, not counted.
    broken, _heading, before = error.partition("RED WITHOUT THIS CHANGE TOO (1)")
    assert "tests/test_beyond.py::test_beyond" in broken and "tests/test_unrelated.py" not in broken
    assert "tests/test_unrelated.py" in before and candidate._preflight_test_proof is None


@pytest.mark.parametrize("mode", ["missing", "empty"])
def test_required_floor_cannot_silently_disappear(candidate, mode):
    (candidate.repo_dir / "tests/test_unrelated.py").write_text("def test_other(): pass\n", encoding="utf-8")
    path = candidate.repo_dir / "tests/test_floor.py"
    path.unlink() if mode == "missing" else path.write_text("# no witness\n", encoding="utf-8")
    error = pr.run_hermetic_pytest(candidate.repo_dir, ctx=candidate, selected=True, phase=pr.PRE_COMMIT_PHASE)
    assert error and "floor" in error
    assert candidate._preflight_test_proof is None


def test_a_selected_run_of_uncommitted_bytes_is_refused_durability_before_installation_probe(candidate, monkeypatch,
                                                                                               tmp_path):
    from ouroboros.preflight_receipts import GateReceipt
    plan = selection.select_tests(candidate.repo_dir)
    proof = admission.capture_preflight_test_subject(candidate.repo_dir, selection=plan)
    passes = pr._preflight_pass_specs(probe_module="nonce")
    monkeypatch.setattr("ouroboros.preflight_receipts._installation_identity", lambda *a: pytest.fail("selected proof"))
    receipt = GateReceipt.prepare(candidate, proof, passes, "nonce", "python", tmp_path, candidate.repo_dir)
    assert not receipt.covered() and receipt.path is None
    assert receipt.reason == "a selected run is durable only as an exact commit"


def test_undisclosed_execution_keeps_the_proofs_actual_tier_and_scope(tmp_path, monkeypatch):
    """#5253: with no disclosure the exhibit still states the proof's own scope, Python and Node apart (the
    selection's floor or every web test file, with their count, or no lane), in both forms; an exhibit frozen before it
    kept the Node scope says it is not recorded, never that no web test ran."""
    from ouroboros.preflight_receipts import execution_exhibit, execution_section
    from ouroboros.preflight_inventory import scope_record

    floor = tuple(sorted(selection.NODE_FLOOR_TESTS))
    custom = ((("custom", ("tests/test_leaf.py",), False),), 1800, "env", (), (), "probe")
    node = ("⟨node⟩",)
    plan = selection.TestSelection("selected", "base", ("tests/test_floor.py",), (), ("leaf.py",), "policy", 3,
                                   node_tests=floor)
    bare = admission.PreflightTestProof("tree", "index", custom, "head")
    every = admission.PreflightTestProof("tree", "index", (*custom[:4], (node, (*floor, "tests/x.test.js")), "probe"),
                                         "head")
    selected = admission.PreflightTestProof("tree", "index", (*custom[:4], (node, floor), "probe"), "head", plan)
    monkeypatch.setattr(admission, "preflight_test_proof_matches", lambda *a, **kw: True)
    exhibits = {}
    for scope, proof, count in (("none", bare, 0), ("every", every, len(floor) + 1), ("floor", selected, len(floor))):
        exhibits[scope] = execution_exhibit(SimpleNamespace(repo_dir=tmp_path, _preflight_test_proof=proof,
                                                            _preflight_tests_passed=True))
        assert (exhibits[scope]["tier"], exhibits[scope]["evidence"], exhibits[scope]["node_lane"]) == (
            "selected", "undisclosed", {"web_test_files": count, "scope": scope})
        assert "The selected hermetic test gate passed" in execution_section(exhibits[scope])
    exhibits["unrecorded"] = {key: value for key, value in exhibits["floor"].items() if key != "node_lane"}

    def node_line(text):
        return next(line for line in text.splitlines() if "Node lane" in line)
    for compact in (False, True):  # both forms tell the four apart, each stated count the proof's own
        lines = {scope: node_line(execution_section(exhibit, compact=compact)) for scope, exhibit in exhibits.items()}
        assert len(set(lines.values())) == len(lines), lines
        assert str(len(floor)) in lines["floor"] and str(len(floor) + 1) in lines["every"], lines
    assert scope_record(bare)["rule"] == "custom pytest selection" and "files" not in exhibits["none"]
    exhibit = exhibits["floor"]
    assert exhibit["files"] == ["tests/test_floor.py"] and exhibit["omitted_files"] == 2  # the proof's selection
    assert "over 1 selected Python test modules (2 not run; " in execution_section(exhibit)


def test_adoption_accepts_a_full_receipt_of_exactly_the_named_commit(candidate):
    from ouroboros.preflight_receipts import capture_executing_source_baseline

    capture_executing_source_baseline()  # receipts bind the loaded code generation, as server.py does at import
    repo = candidate.repo_dir
    (repo / "tests/test_unrelated.py").write_text("def test_other(): assert True\n", encoding="utf-8")
    _commit_all(repo)
    sha = pr._run_git(repo, ["rev-parse", "HEAD"]).stdout.strip()
    assert pr.run_hermetic_pytest(repo, ctx=candidate) is None  # a full green run mints the durable receipt
    [record] = [json.loads(path.read_text(encoding="utf-8")) for path in candidate.drive_root.glob(
        "state/preflight_receipts/*.json")]
    # A full record keeps exactly its historical shape, so receipts written before selected tiers still match.
    assert record["schema"] == 1 and "selection" not in record
    assert set(record["identity"]) == {"schema", "head", "tree", "index_tree", "workload", "installation", "source"}
    assert adoption_test_evidence(candidate.drive_root, repo, sha, ctx=candidate)["source"] == "proof"
    (repo / "leaf.py").write_text("value = 99\n", encoding="utf-8")  # later dirty bytes do not matter
    evidence = adoption_test_evidence(candidate.drive_root, repo, sha)
    assert evidence["tier"] == "full" and evidence["source"] == "receipt" and evidence["head"] == sha
    _commit_all(repo)
    later = pr._run_git(repo, ["rev-parse", "HEAD"]).stdout.strip()
    with pytest.raises(ValueError, match="no qualifying test run"):  # another commit has no full run on record
        adoption_test_evidence(candidate.drive_root, repo, later)


def test_a_green_run_of_uncommitted_bytes_never_qualifies_the_commit_beneath_them(candidate):
    from ouroboros.preflight_receipts import capture_executing_source_baseline

    capture_executing_source_baseline()
    repo = candidate.repo_dir
    (repo / "tests/test_unrelated.py").write_text("def test_other(): assert True\n", encoding="utf-8")
    (repo / "leaf.py").write_text("value = 3\n", encoding="utf-8")  # the committed body fails test_leaf
    _commit_all(repo)
    sha = pr._run_git(repo, ["rev-parse", "HEAD"]).stdout.strip()
    (repo / "leaf.py").write_text("value = 2\n", encoding="utf-8")  # an uncommitted repair turns the run green
    assert pr.run_hermetic_pytest(repo, ctx=candidate) is None and candidate._preflight_test_proof.head == sha
    with pytest.raises(ValueError, match="no qualifying test run"):  # neither the proof nor its receipt is that commit
        adoption_test_evidence(candidate.drive_root, repo, sha, ctx=candidate)


def test_a_run_admitted_one_worker_still_leaves_adoption_its_receipt(candidate, monkeypatch):
    from ouroboros.preflight_receipts import capture_executing_source_baseline

    capture_executing_source_baseline()
    monkeypatch.setenv("OURO_TEST_WORKER_BUDGET", "1")  # a small machine's budget admits one worker
    repo = candidate.repo_dir
    (repo / "tests/test_unrelated.py").write_text("def test_other(): assert True\n", encoding="utf-8")
    _commit_all(repo)
    sha = pr._run_git(repo, ["rev-parse", "HEAD"]).stdout.strip()
    assert pr.run_hermetic_pytest(repo, ctx=candidate) is None
    assert candidate._preflight_test_disclosure["receipt"]["status"] == "published"
    evidence = adoption_test_evidence(candidate.drive_root, repo, sha)  # the supervisor path has no task ctx
    assert evidence["source"] == "receipt" and evidence["head"] == sha


def test_evolution_publication_refuses_selected_but_accepts_full(candidate, monkeypatch):
    from ouroboros.tools import git
    from ouroboros.tools.git_evolution import _evolution_test_publication_stop

    ctx = candidate
    ctx.current_task_type = "evolution"
    monkeypatch.setattr(git, "_evolution_commit_authority", lambda *a, **k: ({}, {"ok": True}))
    assert pr.run_hermetic_pytest(ctx.repo_dir, ctx=ctx, selected=True, phase=pr.PRE_COMMIT_PHASE) is None
    assert "EVOLUTION_PUBLICATION_STOPPED" in _evolution_test_publication_stop(ctx, ctx._preflight_test_proof.head, "")
    ran = json.loads((pathlib.Path(ctx._preflight_test_evidence) / "result.json").read_text(encoding="utf-8"))
    assert ctx._preflight_test_proof.workload[1] is None is ran["budget_seconds"] and ran["elapsed_seconds"] > 0
    (ctx.repo_dir / "tests/test_unrelated.py").write_text("def test_other(): assert True\n", encoding="utf-8")
    _commit_all(ctx.repo_dir)  # evolution's forced full run follows its commit, on exactly that tree
    assert pr.run_hermetic_pytest(ctx.repo_dir, ctx=ctx) is None
    assert _evolution_test_publication_stop(ctx, ctx._preflight_test_proof.head, "") == ""


def test_adoption_without_full_evidence_is_refused_before_writing_handoff(tmp_path, monkeypatch):
    from ouroboros import body_adoption, preflight_qualification
    from tests.test_body_adoption import Scene

    real = preflight_qualification.adoption_test_evidence
    scene = Scene(tmp_path, monkeypatch)  # stubs the evidence for its miniature bodies
    scene.commit()
    monkeypatch.setattr(preflight_qualification, "adoption_test_evidence", real)  # nothing is on record here
    with pytest.raises(body_adoption.AdoptionRefused, match="full_tests=true") as caught:
        scene.authorize()
    assert caught.value.code == "ADOPTION_TESTS_REQUIRED"
    assert not body_adoption.read(scene.data)


def test_durable_records_carry_counts_not_the_whole_inventory():
    from ouroboros.preflight_inventory import compact_inventory

    ids = [f"tests/test_x.py::test_{i}" for i in range(500)]
    row = {"expected": ids, "executed": ids + [ids[0]], "skipped": [], "failed": [ids[2]], "exitcode": 1}
    compact = compact_inventory({"parallel": row})["parallel"]
    assert compact["expected"] == 500 and compact["executed"] == 501
    assert compact["unexpected"] == [ids[0]] and compact["missing"] == [] and compact["failed"] == [ids[2]]
    assert len(json.dumps(compact)) < 2000  # repeated in events, exhibits, ledgers and handoffs


@pytest.mark.parametrize("selected", [("tests/deep/test_b.py", "tests/test_a.py"), ("tests/node_modules/test_d.py",)],
                         ids=["reached", "unreachable"])
def test_a_selected_pass_walks_tests_once_and_collects_exactly_its_modules(tmp_path, selected):
    """A selected pass points pytest at ``tests/`` once (a module named as an argument costs a walk of the
    tree of its own) and keeps the selected modules before any is imported: it collects exactly their
    nodes. A selected module the walk cannot reach fails the pass instead of vanishing from it."""
    import os
    import sys

    from ouroboros import preflight_inventory as inventory
    from tests.group_run import run_in_group

    repo = tmp_path / "repo"
    for path, text in {"pytest.ini": "[pytest]\n", "tests/test_a.py": "def test_one(): pass\ndef test_two(): pass\n",
                       "tests/deep/test_b.py": "def test_three(): pass\n",
                       "tests/node_modules/test_d.py": "def test_four(): pass\n",
                       "tests/test_c.py": "raise AssertionError('an unselected module is never imported')\n"}.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text, encoding="utf-8")
    scratch = tmp_path / "scratch"
    first = inventory.selection_passes(SimpleNamespace(tier="selected", files=selected), temp_root=scratch)[0]
    scope = first.args[:first.args.index("tests/") + 1]
    assert scope == [f"--select-test={path}" for path in selected] + ["tests/"]  # the spec names the scope
    # A process is started with the scope off the command line, in the plugin it loads: the same walk.
    done = run_in_group([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider",
                         *inventory.launch_args(scope), "-p", first.args[-1]], timeout=120, cwd=repo,
                        env={**os.environ, "PYTHONPATH": str(pr.probe_dir(scratch))})
    expected = inventory.read_inventory(scratch, "parallel")[0].get("expected")
    if selected[0].startswith("tests/node_modules"):
        assert done.returncode != 0 and "never reached" in done.stdout + done.stderr, done.stdout + done.stderr
        assert not expected
    else:
        assert done.returncode == 0, done.stdout + done.stderr
        assert expected == ["tests/deep/test_b.py::test_three", "tests/test_a.py::test_one", "tests/test_a.py::test_two"]


def test_the_inventory_plugin_carries_any_scope_exactly_and_the_launch_leaves_it_off_the_command_line(tmp_path):
    """The spec still names every module (the workload a proof binds); only a process's command line drops them.
    What a path can hold travels escaped in the plugin source, and the plugin reads the same strings back: its
    scope and the file it logs to, also when a module name or the results directory spells every template field."""
    import re

    from ouroboros import preflight_inventory as inventory, preflight_probe
    # TEMPLATE_FIELDS must stay every field either template has, or "spells every field" below stops being true.
    assert sorted(set(re.findall(r"__[A-Z]+(?:_[A-Z]+)*__", inventory.SOURCE + preflight_probe.WORKER_PROBE_SOURCE))) == sorted(
        TEMPLATE_FIELDS)

    paths = ["tests/test_a.py", "tests/a dir/test_b.py", "tests/проверки/test_ü.py", "tests/日本語/test_c.py", "tests/test_😀.py",
             "tests/test_t\t.py", "tests/test_'q\".py", "tests/test_\\b.py", "tests/test_\n\r.py", "tests/test_\u2028.py",
             "tests/test_\udcff.py", "tests/test_" + "_and_".join(TEMPLATE_FIELDS) + ".py"]  # a name that spells every field
    for tier, files in (("selected", tuple(paths)), ("full", ())):
        scratch = tmp_path / tier
        results = scratch.joinpath(*TEMPLATE_FIELDS)  # a results directory that spells every field
        results.mkdir(parents=True)
        for kept in ({"temp_root": results}, {"temp_root": scratch, "inventory_dir": results}):  # the CLI, the gate
            for spec in inventory.selection_passes(SimpleNamespace(tier=tier, files=files), **kept):
                named = [arg for arg in spec.args if arg.startswith(inventory.SELECT + "=")]
                assert named == [f"{inventory.SELECT}={path}" for path in files]
                launched = inventory.launch_args(spec.args)
                assert launched == [arg for arg in spec.args if arg not in named] and launched[0] == "tests/"
                plugin = plugin_values(launched, pr.probe_dir(kept["temp_root"]))
                assert plugin["_scope"] == list(files)
                assert plugin["_path"] == results / f"inventory-{spec.label}.jsonl"


def test_the_worker_probe_reads_back_its_directories_where_the_root_spells_template_fields(tmp_path):
    """The selected CLI writes the worker probe under the caller's ``--evidence-dir``, as it does the inventory
    plugin. Its worker log, results pointer and collection count go where the runner reads them, even when the
    root spells every template field."""
    import runpy

    from ouroboros import preflight_probe

    for root in (tmp_path / "evidence", tmp_path.joinpath(*TEMPLATE_FIELDS)):
        module = pr.install_worker_probe(root)
        probe = runpy.run_path(str(pr.probe_dir(root) / f"{module}.py"))
        assert probe["_LOG"] == preflight_probe._worker_log_dir(root)
        assert probe["_RESULTS"] == preflight_probe._results_pointer(root)
        assert probe["_COLLECTION"] == preflight_probe._collection_path(root)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unfinished"])
def test_inventory_rejects_incomplete_or_duplicate_execution(tmp_path, mutation):
    from ouroboros.preflight_inventory import read_inventory
    rows = [{"event": "start"}, {"event": "collection", "ids": ["tests/test_x.py::test_x"]},
            {"event": "report", "nodeid": "tests/test_x.py::test_x", "when": "teardown", "outcome": "passed"},
            {"event": "finish", "exitcode": 0}]
    if mutation == "missing":
        rows.pop(2)
    elif mutation == "duplicate":
        rows.insert(2, rows[2])
    else:
        rows.pop()
    (tmp_path / "inventory-parallel.jsonl").write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    assert read_inventory(tmp_path, "parallel")[1]


def _coherent(schema=1, **identity):
    full = {"schema": schema, "head": "h", "tree": "t", "index_tree": "t", "workload": "w", "installation": "i",
            "source": "s", **identity}
    return {"schema": schema, "identity": full, "result": "passed", "authenticity": "unsigned",
            "lanes": {"node": "absent", "parallel_workers": 2, "admitted_workers": 2, "serial": "passed"},
            "pass_seconds": {"parallel": 1.0, "serial": 1.0}, "created_at": "now", "task_id": "t", "phase": "p"}


SCOPE = {"base": "b", "policy": "p", "changed": ["x.py"], "extra_tests": [], "full_tests": False, "test_reason": ""}


@pytest.mark.parametrize("document,problem", [
    (_coherent(), ""),
    (_coherent(2, tier="selected", scope=SCOPE), ""),
    (_coherent(1, tier="selected", scope=SCOPE), "schema does not match"),  # a selected record relabelled full
    (_coherent(2, tier="selected", scope={**SCOPE, "full_tests": True}), "the selection scope is incomplete"),
])
def test_record_coherence_keeps_the_tiers_apart(document, problem):
    from ouroboros.preflight_receipts import _record_problem

    assert _record_problem(document, document["identity"], False) == problem


def test_a_selected_scope_qualifies_only_its_exact_base_policy_paths_and_declared_widening(tmp_path):
    from ouroboros.preflight_qualification import _scope_gap

    repo = _make_repo(tmp_path, {"tests/test_kept.py": "def test_k(): pass\n"})
    sha = pr._run_git(repo, ["rev-parse", "HEAD"]).stdout.strip()
    scope = {**SCOPE, "base": "serving", "policy": selection.policy_digest(), "changed": ["a.py", "b.py"],
             "extra_tests": ["tests/test_kept.py"]}
    local = {"onto": "serving", "paths": ["a.py"], "widening": {"extra_tests": ["tests/test_kept.py"]}}
    assert _scope_gap(repo, sha, scope, local) == ""
    assert "not the serving HEAD" in _scope_gap(repo, sha, {**scope, "base": "older"}, local)
    assert "another selection policy" in _scope_gap(repo, sha, {**scope, "policy": "other"}, local)
    update = selection.select_tests(repo, base="HEAD", official=True)  # the same paths, chosen by an update's own rule
    assert "another selection policy" in _scope_gap(repo, sha, {**scope, "policy": update.scope()["policy"]}, local)
    assert "did not cover c.py" in _scope_gap(repo, sha, scope, {**local, "paths": ["a.py", "c.py"]})
    assert "declared broad impact" in _scope_gap(repo, sha, scope, {**local, "widening": {"full_tests": True}})
    assert "declared indirect consumers tests/test_kept.py" in _scope_gap(repo, sha, {**scope, "extra_tests": []}, local)
    # A declared consumer the commit no longer carries has nothing left to run.
    gone = {**local, "widening": {"extra_tests": ["tests/test_gone.py"]}}
    assert _scope_gap(repo, sha, scope, gone) == ""


def test_a_selected_record_names_the_web_tests_its_node_lane_ran_and_a_full_one_keeps_its_old_lanes():
    """#5253: a selected run's Node lane may be its floor of the web tests, so its record states which (a count and
    a digest) and a reader requiring another set rejects it; a full record ran every one and names none."""
    from ouroboros.preflight_receipts import _node_facts, _record_problem

    floor = ["tests/a b.test.js", "tests/floor.test.js"]
    every = [*floor, "tests/x.test.js"]
    selected = _coherent(2, tier="selected", scope=SCOPE)
    ran = {**selected, "lanes": {**selected["lanes"], "node": "passed", "node_tests": _node_facts(floor)}}
    assert _record_problem(ran, ran["identity"], floor) == _record_problem(ran, ran["identity"], floor[::-1]) == ""
    assert "did not run the web tests" in _record_problem(ran, ran["identity"], every)
    legacy = {**ran, "lanes": {key: value for key, value in ran["lanes"].items() if key != "node_tests"}}
    assert "did not run the web tests" in _record_problem(legacy, legacy["identity"], floor)  # names none
    assert "node lane does not match" in _record_problem(ran, ran["identity"], [])  # no web tests: no lane
    full = _coherent()
    full = {**full, "lanes": {**full["lanes"], "node": "passed"}}
    assert _record_problem(full, full["identity"], every) == ""


def test_a_published_record_states_the_web_tests_its_lane_proved_never_the_ones_its_identity_owes(tmp_path,
                                                                                                    monkeypatch):
    """#5253: a record's Node facts come from the files the lane proved (the gate matched them to the workload
    first), so a record of other files than its identity owes, even as many, is never reused."""
    from ouroboros import preflight_receipts as receipts

    floor = sorted(selection.NODE_FLOOR_TESTS)
    monkeypatch.setattr(pr, "observed_worker_ids", lambda *_args: {"gw0", "gw1"})
    monkeypatch.setattr(pr, "allocated_worker_count", lambda *_args: 2)
    monkeypatch.setattr(pr, "_preflight_env", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(receipts, "_source_status", lambda: ("source", ""))
    monkeypatch.setattr(receipts, "_installation_identity", lambda *_args: ("installation", ""))
    identity = {"schema": receipts.SELECTED_SCHEMA, "tier": "selected", "scope": SCOPE,
                "installation": receipts._digest("installation")}
    for name, ran, reused in (("same", floor[::-1], True), ("other", [*floor[:-1], "tests/other.test.js"], False)):
        written = receipts.GateReceipt(tmp_path / f"{name}.json", identity, node_tests=floor)
        written.publish(SimpleNamespace(task_id="t"), tmp_path, tmp_path, "python", [], pr.PRE_COMMIT_PHASE,
                        [("parallel", 1.0), ("serial", 1.0)], ran)
        lanes = json.loads(written.path.read_text(encoding="utf-8"))["lanes"]
        assert written.status == "published" and lanes["node"] == "passed"
        assert lanes["node_tests"] == receipts._node_facts(ran)  # what ran, never the identity's expectation
        assert receipts.GateReceipt(written.path, identity, node_tests=floor).covered() is reused, name


def test_a_commits_receipt_must_have_run_the_web_tests_its_tier_owes_named_as_the_lane_lists_them(tmp_path,
                                                                                                    monkeypatch):
    """The reader lists a commit's web tests as the lane does (names with spaces whole, nested and other files out),
    asks every one of a full record and the Node floor of a selected one whose changes leave it a floor, reads
    nothing more of another commit's record (malformed ones never stop the search), and a tree Git cannot list
    qualifies nothing."""
    from ouroboros import preflight_qualification as qualification
    from ouroboros.preflight_receipts import RECEIPTS_DIR, _node_facts

    floor = sorted(selection.NODE_FLOOR_TESTS)
    files = {f"web/{path}": "// floor\n" for path in floor}
    repo = _make_repo(tmp_path, {**files, "web/tests/a b.test.js": "// spaced\n", "web/tests/deep/x.test.js": "//\n",
                                 "web/tests/helper.js": "export {};\n"})
    sha = pr._run_git(repo, ["rev-parse", "HEAD"]).stdout.strip()
    every = sorted([*floor, "tests/a b.test.js"])
    assert qualification._web_tests(repo, sha) == every and qualification._web_tests(repo, "0" * 40) is None
    exact = {"head": sha, "tree": pr._run_git(repo, ["rev-parse", "HEAD^{tree}"]).stdout.strip()}
    exact["index_tree"] = exact["tree"]
    receipts = tmp_path / "data" / "state" / RECEIPTS_DIR
    receipts.mkdir(parents=True)

    def record(name, document, ran):
        lanes = {**document["lanes"], "node": "passed", **({"node_tests": _node_facts(ran)} if ran else {})}
        (receipts / f"{name}.json").write_text(json.dumps({**document, "lanes": lanes}), encoding="utf-8")

    scope = {**SCOPE, "base": "serving", "policy": selection.policy_digest()}
    for changed, owed in ((["ouroboros/leaf.py"], floor), (["web/app.js"], every)):  # the lane's input: every one
        for path in receipts.iterdir():
            path.unlink()
        document = _coherent(2, tier="selected", scope={**scope, "changed": changed}, **exact)
        record("a-floor", document, floor)
        record("b-every", document, every)
        local = {"onto": "serving", "paths": changed, "widening": {}}
        found = qualification.receipt_for_commit(tmp_path / "data", repo, sha, local=local)
        assert found["key"] == ("a-floor" if owed == floor else "b-every") and found["tier"] == "selected"
        assert qualification.receipt_for_commit(tmp_path / "data", repo, sha) == {}  # never a full one
    record("c-full", _coherent(**exact), None)  # a full record from before #5253 names no web tests
    malformed = {"0-list": "[]", "0-text": "not json", "0-scope": json.dumps(  # other commits' records, sorted first
        {"identity": {"schema": 2, "head": "f" * 40, "tree": "t", "index_tree": "t", "scope": {"changed": 7}}})}
    for name, text in malformed.items():
        (receipts / f"{name}.json").write_text(text, encoding="utf-8")
    assert qualification.receipt_for_commit(tmp_path / "data", repo, sha)["key"] == "c-full"
    monkeypatch.setattr(qualification, "_web_tests", lambda repo, commit: None)  # Git could not list the tree
    assert qualification.receipt_for_commit(tmp_path / "data", repo, sha) == {}
