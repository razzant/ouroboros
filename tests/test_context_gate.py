"""The context PR exception stays narrow, keyless and uses the local gate's list."""
import json
import re
from pathlib import Path

import pytest
import yaml

from scripts import context_gate as gate

ROOT = Path(__file__).resolve().parents[1]


def triggers(path, patterns):
    """Whether a change to ``path`` runs the workflow, read as GitHub reads a paths filter: ``*`` stays within one
    folder, ``**`` crosses them (fnmatch lets ``*`` cross folders: a filter GitHub never runs on a path could pass)."""
    assert not any(re.search(r"[?\[\]!+]", pattern) for pattern in patterns)  # no other wildcard is in use

    def regex(pattern):
        return "".join(".*" if part == "**" else "[^/]*" if part == "*" else re.escape(part)
                       for part in re.split(r"(\*\*|\*)", pattern))

    return any(re.fullmatch(regex(pattern), path) for pattern in patterns)


def _paths():
    workflow = yaml.load((ROOT / ".github/workflows/context-gate.yml").read_text(), Loader=yaml.BaseLoader)
    return workflow["on"]["pull_request"]["paths"]


def test_workflow_filters_cover_the_lane_and_request_builders():
    text = (ROOT / ".github/workflows/context-gate.yml").read_text()
    workflow = yaml.load(text, Loader=yaml.BaseLoader)
    assert set(workflow["on"]) == {"pull_request", "push", "workflow_dispatch"}
    paths = _paths()
    for path in (*(node.split("::", 1)[0] for node in gate.TESTS), "ouroboros/context.py", "ouroboros/llm_helper_window.py",
                 "ouroboros/tools/registry.py", "ouroboros/physical_attempt_context.py",
                 "ouroboros/reviewer_window.py", "ouroboros/review_native_episode.py",
                 "ouroboros/server_window.py", "ouroboros/_usage_response.py", "prompts/SYSTEM.md", "BIBLE.md",
                 "docs/architecture/06-1-loop-tools-and-safety.md", "docs/development/14-build-and-ci.md",
                 "tests/fixtures/size_refusals/manifest.json", "tests/_window_history.py",
                 "tests/_first_contact_server.py", "scripts/context_gate.py", "ouroboros/deployment_policy.py",
                 "ouroboros/gateway/settings.py", "ouroboros/pricing.py", "tests/fixtures/llm_golden/aux_routes.json",
                 "docs/inventories/UI_CONTROL_TEXT_INVENTORY.md", "docs/architecture/11-frozen-contracts-v1.md",
                 "ouroboros/code_intelligence_architecture.py", "scripts/regenerate_inventories.py",
                 # the call start's seam (tests/test_live_call_start_fit.py): the agent hands nano_base to the fit
                 "ouroboros/agent.py", "ouroboros/live_conversation.py",
                 "ouroboros/llm_ollama.py", "ouroboros/llm_ollama_wire.py", "ouroboros/llm_ollama_policy.py",
                 "ouroboros/llm_ollama_guard.py", "tests/_ollama.py", "tests/test_local_tool_parsing.py",
                 # what a Nano start's capacity depends on (the capacity lane): its producers and the route it resolves
                 "ouroboros/route_choice.py", "ouroboros/chronicle_store.py", "ouroboros/knowledge.py",
                 "ouroboros/held_notes.py", "ouroboros/skill_catalogue.py", "ouroboros/reference_books.py",
                 "ouroboros/subagent_runtime.py", "ouroboros/send_clock.py", "ouroboros/context_layout.py",
                 "ouroboros/capability_evidence.py", "scripts/nano_reference_capacity.py",
                 "scripts/nano_reference_requirements.txt",
                 # the Web frame it measures and the pinned instruction it installs (review 29.11)
                 "ouroboros/client_surface.py", "ouroboros/contracts/skill_manifest.py", "ouroboros/skill_loader.py",
                 "ouroboros/server_routing_context.py", "ouroboros/routing_dialogue.py", "ouroboros/project_routing_reads.py",
                 "ouroboros/queue_observation.py",
                 # the default-on built-ins a new install gets (Opus r1, K1), their tool registrations too (Astra r2)
                 "ouroboros/skill_builtin.py", "skills/builtin.json", "skills/ui_design/SKILL.md",
                 "skills/templates/SKILL.md", "skills/ui_look/plugin.py", "skills/unix_computer_use/plugin.py"):
        assert triggers(path, paths), path
    assert not triggers("web/styles.css", paths)
    # Owner, 27.11.2026: a pull request that changes only a live call's files runs the gate too; nothing wider.
    for path in ("supervisor/inline_carrier.py", "ouroboros/realtime_setup.py", "ouroboros/live_tool_lane.py",
                 "ouroboros/call_peers.py", "ouroboros/call_protocol.py", "ouroboros/composer_cognition.py",
                 "ouroboros/contracts/live_conversation.py", "tests/_memory_view_context.py",
                 "ouroboros/contracts/realtime.py", "ouroboros/observability.py", "ouroboros/live_works.py",
                 "ouroboros/host_notice.py", "skills/live_conversation/ui/call.js", "tests/_worlds.py",
                 "skills/live_conversation/plugin.py", "tests/_live_call_start.py", "tests/_memory_scale_fixture.py", "tests/_live_works_fixture.py",
                 # the engines' adapters serialize the call's request (pr2rev1 G20a)
                 "skills/openai_realtime/plugin.py", "skills/gemini_live/plugin.py", "skills/grok_realtime/plugin.py",
                 "tests/test_nano_call_memory_capacity.py"):
        assert triggers(path, paths), path
    assert not triggers("skills/weather/plugin.py", paths)
    assert text.startswith("# Owner exception, 2026-11-15:") and "Second exception, 2026-11-27:" in text
    assert workflow["permissions"] == {"contents": "read"}
    jobs = workflow["jobs"]
    assert set(jobs) == {"capacity", "context"} and {job["runs-on"] for job in jobs.values()} == {"ubuntu-latest"}
    # Keep both limits explicit and independent, including time for the retry and verdict.
    assert {name: int(job["timeout-minutes"]) for name, job in jobs.items()} == {"capacity": 10, "context": 20}
    assert not any("needs" in job for job in jobs.values())
    assert "secrets." not in text and text.count("persist-credentials: false") == 2

    def runs(job):
        return "\n".join(step.get("run", "") for step in jobs[job]["steps"])

    assert "python scripts/context_gate.py" in runs("context") and "--workers 4" in runs("context")
    assert "nano_reference_capacity" not in runs("context") and "context_gate.py" not in runs("capacity")
    # The Nano capacity lane: pinned public tokenizer wheels by hash.
    assert "python scripts/nano_reference_capacity.py --cache" in runs("capacity") and "--fetch" in runs("capacity")
    assert "--require-hashes" in runs("capacity") and "--no-deps" in runs("capacity")
    # Its pinned inputs are cached under a key that moves with each pin (they live in the script) (Opus r1, C2).
    [cache] = [step for step in jobs["capacity"]["steps"] if "actions/cache@" in step.get("uses", "")]
    assert cache["with"]["path"] == "${{ runner.temp }}/nano-reference-assets"
    assert cache["with"]["key"] == "nano-reference-${{ hashFiles('scripts/nano_reference_capacity.py') }}"
    assert '--cache "$RUNNER_TEMP/nano-reference-assets"' in runs("capacity")
    # The fresh frame the ratchet counts is kept whatever the lane decides, to compare two machines' counts (r10).
    assert '--dump "$RUNNER_TEMP/nano-capacity-frame"' in runs("capacity")
    # The call starts' memory evidence reads the lane's pins and wheels and runs whatever the lane decided.
    [calls] = [step for step in jobs["capacity"]["steps"]
               if "tests/test_nano_call_memory_capacity.py" in step.get("run", "")]
    assert calls["if"] == "${{ !cancelled() }}" and 'PYTHONPATH="$RUNNER_TEMP/nano-reference-wheels"' in calls["run"]
    assert calls["env"] == {"OUROBOROS_NANO_REFERENCE_ASSETS": "${{ runner.temp }}/nano-reference-assets"}
    [meter] = [step for step in jobs["capacity"]["steps"] if "tests/test_memory_budget.py::" in step.get("run", "")]
    assert "tests/test_memory_budget_counter.py::" in meter["run"] and meter["if"] == "${{ !cancelled() }}"
    assert meter["env"]["NANO_METER_REFERENCE_ASSETS"] == "${{ runner.temp }}/nano-reference-assets"
    [kept] = [step for step in jobs["capacity"]["steps"] if "actions/upload-artifact@" in step.get("uses", "")]
    assert kept["if"] == "${{ always() }}" and kept["with"]["path"] == "${{ runner.temp }}/nano-capacity-frame/"
    general = yaml.load((ROOT / ".github/workflows/ci.yml").read_text(), Loader=yaml.BaseLoader)
    assert "pull_request" not in general["on"] and set(general["on"]["push"]) == {"tags"}


def test_every_file_of_a_default_on_builtin_runs_the_lane():
    """A default-on built-in's card, manifest and the tools its plugin registers stand in the measured request (r6,
    Astra r2: a change to only skills/ui_look/plugin.py or skills/unix_computer_use/plugin.py ran nothing). The list
    is the reference profile's own source, skills/builtin.json, on every platform; a skill off by default stays out."""
    from ouroboros.skill_builtin import default_on_names

    paths = _paths()
    entries = json.loads((ROOT / "skills/builtin.json").read_text())["skills"]
    names = {entry["name"] for entry in entries if entry.get("default_on") is True}
    assert set(default_on_names(ROOT / "skills")) <= names and {"ui_look", "unix_computer_use"} <= names
    files = [path.relative_to(ROOT).as_posix() for name in sorted(names) for path in (ROOT / "skills" / name).rglob("*")
             if path.is_file() and "__pycache__" not in path.parts]
    assert {"skills/ui_look/plugin.py", "skills/unix_computer_use/plugin.py"} <= set(files)
    assert [path for path in files if not triggers(path, paths)] == []
    off = sorted({entry["name"] for entry in entries} - names)
    assert off and not any(triggers(f"skills/{name}/plugin.py", paths) for name in off)


def test_local_gate_preserves_failure_exit_and_uses_existing_retry(tmp_path, monkeypatch):
    calls = []
    def run(command, **kwargs):
        calls.append((command, kwargs))
        return 17
    monkeypatch.setattr(gate.subprocess, "call", run)
    assert gate.main(["--evidence-dir", str(tmp_path / "evidence")]) == 17
    command, options = calls[0]
    assert options["cwd"] == ROOT and str(ROOT / "scripts/ci_retry.py") in command
    assert [part for part in command if part.startswith("tests/")] == list(gate.TESTS)
    parallel = gate.command(ROOT, tmp_path, workers=2)
    assert parallel[parallel.index("-n") + 1] == "2"
    assert parallel[parallel.index("--dist") + 1] == "loadgroup"
    monkeypatch.setattr(gate, "TESTS", ("tests/test_context_gate.py::test_context_gate_has_recovery_homes",))
    assert gate.TESTS[0] in gate.command(ROOT, tmp_path)
    monkeypatch.setattr(gate, "TESTS", ())
    with pytest.raises(ValueError, match="empty or missing"):
        gate.command(ROOT, tmp_path)


def test_context_gate_has_recovery_homes():
    assert {
        "tests/test_local_tool_parsing.py", "tests/test_llm_ollama.py", "tests/test_llm_ollama_wire.py",
        "tests/test_llm_ollama_policy.py", "tests/test_llm_ollama_refusal.py", "tests/test_llm_ollama_composition.py",
        "tests/test_llm_ollama_gateway.py", "tests/test_window_projection.py", "tests/test_required_development_book.py",
        "tests/test_context_economy_window.py::test_a_chosen_read_on_an_unknown_window_stays_whole_after_an_unmeasured_engine_refusal",
        "tests/test_context_economy_window.py::test_an_account_reprepare_that_selects_nano_narrows_the_shown_low_view_and_keeps_its_provenance",
        "tests/test_context_economy_window.py::test_a_fallback_and_its_return_resend_the_shown_history_byte_for_byte_on_the_wire",
        "tests/test_context_refusal_passes.py::test_a_refused_first_send_retries_the_view_its_route_rebind_narrowed",
        # the Gemini cold start, held receipts, numbers and the engine's typed refusal (gwrev1 A7)
        "tests/test_gemini_live_window_cold_start.py", "tests/test_gemini_live_window_refusal.py",
        "tests/test_live_window_observations.py",
    }.issubset(gate.TESTS)


def test_cli_acquires_preimport_owner_before_running_gate(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(gate.os, "execv", lambda *args: calls.append(args))
    monkeypatch.setattr(gate.subprocess, "call", lambda command: calls.append((command[0], command)))
    args = ["--temp-parent", str(tmp_path), "--evidence-dir", str(tmp_path / "evidence")]
    gate.cli(args)
    executable, command = calls[0]
    assert command[:4] == [executable, "-I", "-S", str(ROOT / "scripts/safe_test.py")]
    assert command[4:8] == args
    bootstrap = command[command.index("-c") + 1]
    assert "run_path" in bootstrap and "['main']" in bootstrap
    assert command[-2:] == args[-2:]


_CONTEXT_GATE = '''
import importlib.util, pathlib, sys
spec = importlib.util.spec_from_file_location("context_gate", sys.argv[1])
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)
# The gate's own evidence path selection and launch; only its test list is replaced by one write of a report.
gate.command = lambda root, evidence, workers=0: [sys.executable, "-c",
    "import pathlib, sys; pathlib.Path(sys.argv[1], 'report.txt').write_text('context gate report')", str(evidence)]
raise SystemExit(gate.main([]))
'''


def test_an_unselected_context_gate_report_is_readable_at_its_printed_path_after_its_owner(tmp_path):
    """#5072: under safe_test the report goes beside the owner's evidence, outside the scratch it releases."""
    import os
    import subprocess
    import sys

    parent, evidence = tmp_path / "parent", tmp_path / "evidence"
    for path in (parent, evidence):
        path.mkdir()
    env = {key: value for key, value in os.environ.items()
           if key not in {"OUROBOROS_TEST_TEMP_ROOT", "OUROBOROS_TEST_EVIDENCE_ROOT", "PYTEST_XDIST_WORKER"}}
    result = subprocess.run([sys.executable, "-I", "-S", str(ROOT / "scripts" / "safe_test.py"), "--temp-parent",
                             str(parent), "--evidence-dir", str(evidence), "--", sys.executable, "-c", _CONTEXT_GATE,
                             str(ROOT / "scripts" / "context_gate.py")],
                            cwd=ROOT, text=True, capture_output=True, timeout=300, env=env)
    assert result.returncode == 0, result.stdout + result.stderr
    (printed,) = [line.split(": ", 1)[1] for line in result.stdout.splitlines() if line.startswith("Context gate evidence: ")]
    assert any(line.startswith("SAFE_TEST_RELEASED ") for line in result.stderr.splitlines()), result.stderr
    assert (Path(printed) / "report.txt").read_text() == "context gate report"
    assert Path(printed).parent.parent == evidence.resolve() and Path(printed).name.startswith("context-gate-")
