"""Installed interpreters carry a real script through dispatch and artifact delivery."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

import pytest

from ouroboros.artifacts import registered_task_artifact
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests._cases import case_folders



_PYTHON = "import sys\nfrom pathlib import Path\nprint(*sys.argv[1:], sep='\\n')\nwith Path('once.txt').open('a', newline='') as f: f.write('once\\n')\n"
_SCRIPTS = {
    "python3": _PYTHON,
    "python_absolute": _PYTHON,
    "node": "console.log(process.argv.slice(2).join('\\n')); require('node:fs').appendFileSync('once.txt', 'once\\n');",
    "perl": "print join(\"\\n\", @ARGV), \"\\n\"; open(my $f, '>>', 'once.txt') or die $!; binmode($f); print {$f} \"once\\n\"; close($f);",
    "zsh": "printf '%s\\n' \"$@\"\nprintf '%s\\n' once >> once.txt\n",
    "lua": "print(table.concat(arg, '\\n')); local f = assert(io.open('once.txt', 'a')); f:write('once\\n'); f:close()",
}


def test_installed_script_runs_once_and_delivers_its_output(subtests, tmp_path, monkeypatch):
    case_paths = case_folders(tmp_path)
    for runtime in list(_SCRIPTS):
        tmp_path = next(case_paths)
        with subtests.test(runtime=runtime), monkeypatch.context() as monkeypatch:
            interpreter = sys.executable if runtime == "python_absolute" else runtime
            if runtime not in {"python3", "python_absolute", "node"} and not shutil.which(interpreter):
                pytest.skip(f"{runtime} is not installed")
            repo = tmp_path / "repo"
            drive = tmp_path / "data"
            repo.mkdir()
            drive.mkdir()
            ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id="script-capability")
            monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
            monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
            monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off")
            monkeypatch.setattr(
                "ouroboros.safety._run_llm_check",
                lambda *_args, **_kwargs: pytest.fail("Safety Off must not call a model"),
            )
            registry = ToolRegistry(repo_dir=repo, drive_root=drive)
            registry.set_context(ctx)
            args = ["alpha beta", ";$(literal)", "--literal-flag"]

            result = registry.execute("run_script", {
                "interpreter": interpreter, "script": _SCRIPTS[runtime], "args": args,
                "cwd": "task_drive", "outputs": ["once.txt"],
            })

            assert "ARTIFACT_OUTPUTS" in result, result
            assert "\n".join(args) in result, result
            record = registered_task_artifact(drive, ctx.task_id, "once.txt")
            assert record and record["kind"] == "process_output"
            assert pathlib.Path(record["path"]).read_bytes() == b"once\n"
            assert not list(ctx.task_drive_root().glob("tmp_scripts/script_*"))


@pytest.fixture
def node_dispatch(tmp_path, monkeypatch):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is not on PATH")
    workspace = tmp_path / "project"
    workspace.mkdir()
    drive = tmp_path / "data"
    drive.mkdir()
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "off")
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_SAFETY_MODE", "off")
    monkeypatch.delenv("NODE_OPTIONS", raising=False)
    ctx = ToolContext(repo_dir=workspace, drive_root=drive, task_id="node-staging")
    registry = ToolRegistry(repo_dir=workspace, drive_root=drive)
    registry.set_context(ctx)
    return registry, ctx, workspace, node


@pytest.mark.parametrize("kind", ["module", "commonjs"])
def test_inline_node_uses_native_project_imports(node_dispatch, kind):
    registry, _, project, node = node_dispatch
    (project / "package.json").write_text(
        f'{{"type":"{kind}","imports":{{"#value":"./value.js"}}}}', encoding="utf-8",
    )
    nested = project / "src"
    nested.mkdir()
    if kind == "module":
        module, body = "export default 'project value';", "import value from '#value';"
    else:
        module, body = "module.exports = 'project value';", "const value = require('#value');"
    (project / "value.js").write_text(module, encoding="utf-8")
    result = registry.execute_result("run_script", {
        "interpreter": node, "cwd": "src", "args": ["two words", "", "--flag"],
        "script": body + "console.log(value, JSON.stringify(process.argv.slice(2)));",
    })
    assert result.meta["exit_code"] == 0, result.text
    assert 'project value ["two words","","--flag"]' in result.text.splitlines(), result.text
    assert not (nested / ".ouroboros").exists()


@pytest.mark.parametrize("cwd", ["active_workspace", "task_drive", "system_repo"])
@pytest.mark.parametrize("esm", [False, True], ids=["commonjs", "esm"])
def test_inline_node_matches_native_js_in_typeless_scope(node_dispatch, cwd, esm):
    registry, ctx, project, node = node_dispatch
    first_line = ("import { basename } from 'node:path';" if esm
                  else "const { basename } = require('node:path');")
    body = first_line + "console.log(basename('/a/b'), JSON.stringify(process.argv.slice(2)));"
    args = ["two words", "", "--flag"]
    # Use Node itself as the oracle: older versions did not syntax-detect a typeless .js file.
    reference = project / "reference.js"
    reference.write_text(body, encoding="utf-8")
    native = subprocess.run([node, str(reference), *args], capture_output=True, text=True, timeout=10)
    result = registry.execute_result("run_script", {
        "interpreter": node, "script": body, "args": args, "cwd": cwd,
    })
    # Don't accidentally certify two early refusals or failures with different causes.
    assert result.meta["exit_code"] == native.returncode, result.text
    if native.returncode == 0:
        assert native.stdout.strip() == 'b ["two words","","--flag"]'
        assert native.stdout.strip() in result.text.splitlines(), result.text
    else:
        assert esm and "Cannot use import statement outside a module" in native.stderr, native.stderr
        assert "Cannot use import statement outside a module" in result.text, result.text
    assert not (project / ".ouroboros").exists()
    assert not (ctx.task_drive_root() / "tmp_scripts").exists()


def test_inline_node_external_staging_keeps_cwd_and_its_own_package_scope(node_dispatch):
    registry, ctx, project, node = node_dispatch
    (project / "package.json").write_text(
        '{"type":"module","imports":{"#value":"./value.js"}}', encoding="utf-8",
    )
    (project / "value.js").write_text("export default 'project value';", encoding="utf-8")
    result = registry.execute_result("run_script", {
        "interpreter": node, "cwd": "system_repo",
        "script": "const {existsSync} = require('node:fs'); console.log(existsSync('value.js'));",
    })
    assert result.meta["exit_code"] == 0, result.text
    assert "true" in result.text.splitlines(), result.text
    assert str(ctx.task_drive_root() / "tmp_scripts") in result.text
    excluded = registry.execute_result("run_script", {
        "interpreter": node, "cwd": "system_repo", "script": "require('#value');",
    })
    assert excluded.meta["exit_code"] == 1, excluded.text
    assert "Cannot find module '#value'" in excluded.text, excluded.text


@pytest.mark.parametrize(
    "package_type,value_name,script,chosen_format",
    [
        ("commonjs", "value.js", "import value from '#value'; console.log(value);", "esm"),
        ("module", "value.cjs", "const value = require('#value'); console.log(value);", "commonjs"),
    ],
    ids=["import-in-commonjs-package", "require-in-module-package"],
)
def test_explicit_node_module_format_overrides_the_project_type(
    node_dispatch, package_type, value_name, script, chosen_format,
):
    """One call may pick the Node format the project's own type would reject.

    The value is reachable ONLY through the package's ``#imports`` map, so the
    success also shows the package scope survives the forced format.
    """
    registry, _, project, node = node_dispatch
    (project / "package.json").write_text(
        '{"type":"%s","imports":{"#value":"./%s"}}' % (package_type, value_name), encoding="utf-8",
    )
    (project / value_name).write_text("module.exports = 'project value';", encoding="utf-8")

    default = registry.execute_result("run_script", {
        "interpreter": node, "script": script,
    })
    assert default.meta.get("exit_code") not in (0, None), default.text
    assert "project value" not in default.text, default.text

    chosen_call = {"interpreter": node, "script": script, "module_format": chosen_format}
    if chosen_format == "esm":
        chosen_call.update(script=script + " console.log(JSON.stringify(process.argv.slice(2)));",
                           args=["two words", "", "--flag"])
    chosen = registry.execute_result("run_script", chosen_call)
    assert chosen.meta["exit_code"] == 0, chosen.text
    assert "project value" in chosen.text.splitlines(), chosen.text
    if chosen_format == "esm":
        assert '["two words","","--flag"]' in chosen.text.splitlines(), chosen.text


def test_module_format_outside_node_refuses_before_any_process(node_dispatch):
    registry, _, project, _node = node_dispatch
    result = registry.execute_result("run_script", {
        "interpreter": sys.executable, "module_format": "esm",
        "script": "open('ran.txt', 'w').write('ran')\n",
    })
    assert "TOOL_ARG_ERROR" in result.text, result.text
    assert "Node" in result.text, result.text
    assert not (project / "ran.txt").exists()


def test_unknown_module_format_is_refused(node_dispatch):
    registry, _, project, node = node_dispatch
    result = registry.execute_result("run_script", {
        "interpreter": node, "module_format": "module",
        "script": "require('node:fs').writeFileSync('ran.txt', 'ran')\n",
    })
    assert "TOOL_ARG_ERROR" in result.text, result.text
    assert "'esm'" in result.text and "'commonjs'" in result.text, result.text
    assert not (project / "ran.txt").exists()
