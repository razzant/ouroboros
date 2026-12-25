"""Structural contracts for the semantic-no-op shell tool extraction.

The output-audit helpers live in ``ouroboros.tools.shell_audit``. The owner
map names that module alongside the process, output and effects leaves;
the facade identity clause covers every moved helper. The leaves remain
non-catalog owners without backedges into the facade.
"""

from __future__ import annotations

import ast
import hashlib
import json
import pathlib

from ouroboros.tools import (
    process_facts,
    shell,
    shell_audit,
    shell_effects,
    shell_outputs,
    shell_process,
)


REPO = pathlib.Path(__file__).parents[1]
TOOLS = REPO / "ouroboros" / "tools"

_LEAVES = (shell_process, shell_outputs, shell_effects)

_MOVED_OWNERS = {
    "_RUN_SHELL_DEFAULT_TIMEOUT_SEC": shell_process,
    "_active_subprocesses": shell_process,
    "_executor_can_run_cwd": shell_process,
    "_format_process_output": process_facts,
    "_kill_process_group": shell_process,
    "_resolve_effective_timeout": shell_process,
    "_shell_env_for_cwd": shell_process,
    "_subprocess_lock": shell_process,
    "_tracked_subprocess_run": shell_process,
    "kill_all_tracked_subprocesses": shell_process,
    "_directory_fingerprint": shell_outputs,
    "_changed_path_covers": shell_outputs,
    "_directory_fingerprint_from_entries": shell_outputs,
    "_fingerprint_output": shell_outputs,
    "_protected_output_source_reason": shell_outputs,
    "_register_process_outputs": shell_outputs,
    "_resolve_declared_output": shell_outputs,
    "_scan_directory_output_members": shell_outputs,
    "_sensitive_output_component_reason": shell_outputs,
    "_snapshot_declared_outputs": shell_outputs,
    "_get_changed_files": shell_effects,
    "_record_scratch_fingerprints": shell_effects,
    "_resolve_git_root": shell_effects,
    "_resolve_scratch_abs": shell_effects,
    "_scratch_safety_reason": shell_effects,
    "_shallow_listing": shell_effects,
    "_status_snapshot": shell_effects,
    "_tree_fingerprint": shell_effects,
    "_user_files_run_had_effect": shell_effects,
    # Owners the reference assigned to shell_outputs that upstream itself
    # extracted into tools/shell_audit.py after the reference cutoff. The
    # facade identity contract below covers them all the same.
    "_EMBEDDED_OUTPUT_PATH_RE": shell_audit,
    "_OUTPUT_CALL_PATH_RE": shell_audit,
    "_OUTPUT_REDIRECT_PATH_RE": shell_audit,
    "_OUTPUT_STAT_SLACK_SEC": shell_audit,
    "_UNDECLARED_OUTPUTS_MARKER": shell_audit,
    "_USER_FILE_OPEN_WRITE_CALL_RE": shell_audit,
    "_USER_FILE_REDIRECT_RE": shell_audit,
    "_USER_FILE_WRITE_CALL_RE": shell_audit,
    "_allowed_output_roots": shell_audit,
    "_mentioned_user_file_outputs_without_declaration": shell_audit,
}


def test_shell_leaves_are_non_catalog_owners_without_shell_backedges():
    for module in _LEAVES:
        source_path = pathlib.Path(module.__file__)
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        assert not any(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == "get_tools"
            for node in tree.body
        )
        assert not any(
            isinstance(node, ast.ImportFrom)
            and node.module == "ouroboros.tools.shell"
            for node in ast.walk(tree)
        )
        assert not any(
            isinstance(node, ast.Import)
            and any(alias.name == "ouroboros.tools.shell" for alias in node.names)
            for node in ast.walk(tree)
        )


def test_shell_catalog_schema_bytes_and_handler_owners_are_stable():
    entries = shell.get_tools()
    assert tuple(entry.name for entry in entries) == ("run_command", "run_script")
    schema_bytes = json.dumps(
        [entry.schema for entry in entries],
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    # run_script accepts any installed file interpreter; its temporary file
    # lives in an ignored workspace directory or the existing task drive.
    # Workflow scope: explicit saved-setting references and lazy-output guidance.
    # run_command states its real contract: only a bare builtin as cmd[0] is
    # refused, a background child stalls the call and is never tracked after it
    # (tests/test_run_command_schema_truth.py). Rolled once more: the sentence no
    # longer says the child is never STOPPED, which is false where the timeout kill
    # still reaches the exited shell's process group (Linux). Rolled again for
    # source-addressed delivery (owner Q4): both tools gain the additive
    # `view_head_chars`/`view_tail_chars` first-view request (the complete output
    # stays an exact readable source either way); the handlers' **kwargs bind them.
    # Both cwd descriptions now say Docker backend aliases inside active_workspace
    # are accepted (#1515); restoring only those two strings reproduces 47e50519….
    # Rolled for owner decision 2A (issue #1772): a background child now lives until the
    # TASK ends and is then ended by scope (tests/test_run_command_schema_truth.py);
    # start_service with keep_alive=true is the path that outlives the task. Rolled again
    # (whole review, 2026-10-13): that task-end promise names its limit, local POSIX runs
    # only (Windows has no census; a Docker backend's children live in its container),
    # paid for inside the same description. Rolled for #1797 (owner decisions 18 Oct): both
    # outputs descriptions say a refused declaration stops the call before it starts and that
    # only outputs accept a relative '../', judged by resolved location. Rolled for the
    # tool-reuse sprint (20.10): run_script says the selected cwd is not on Python's
    # import path and that a reusable script lives in a skill payload run with run_command.
    # Rolled for the R1 platform-wait refusal: both timeout_sec descriptions say only the task's deadline or budget
    # narrows a timeout and that one this platform cannot wait on is refused. Rolled for #2916: both outputs
    # descriptions say an eligible path is captured even if this run left it unchanged, and that outside Cyber
    # Pro a system_repo file is eligible only while it has uncommitted changes. Audit 08.11 item12 names what
    # stop-by-pid/name reaches; cmd already describes argv. Result review adds capture after failure only for
    # outputs the command created or changed. Service-teardown=keep adds the clause that background children of
    # completed service_teardown=keep tasks also outlive the task. Safety hardening adds additive
    # `secret_files_from_settings` alongside `env_from_settings`: private 0600 files for a local macOS/Linux
    # foreground command. The full pin includes run_script's Node module format and the compact Settings help.
    # Rolled for #5201 (static-prefix prose trim across shell schemas; 643cacce... / 5a787f4e... before).
    # Rolled for repeat-only deduplication on run_script (points shared outputs/scratch/timeout_sec/env_from_settings/
    # bucket/skill_name to co-resident run_command and removes top-level module_format repeat while preserving the
    # override trigger) and RESULT_VIEW_PARAMS tightening (0 structure drift; 72b81900... before).
    # Rolled for run_command alone: cmd says that no shell reads it (the builtin rule moved there), outputs and scratch
    # say facts instead of orders, timeout_sec names the limit when omitted; 0 structure drift (b8004568... before).
    # Rolled for run_command.cmd and .scratch: three clauses that decided nothing left, to pay for a fact that came back to
    # write_file (3cc6ae80... before).
    assert hashlib.sha256(schema_bytes).hexdigest() == (
        "4ba6599e3d6a4e1290ff0042233db73d07f7178c44bf216f20b135d2d1722857"
    )
    original = json.loads(schema_bytes)
    for schema in original:
        schema["parameters"]["properties"].pop("env_from_settings")
        schema["parameters"]["properties"].pop("secret_files_from_settings")
        schema["parameters"]["properties"]["outputs"]["description"] = (
            "Generated file paths to copy/register into the task artifact store after success."
        )
    # That optional Node selector did not exist in the reference schema reconstructed here.
    del original[1]["parameters"]["properties"]["module_format"]
    original[1]["description"] = (
        "Run a short task-scoped temporary script with a declared interpreter. "
        "Use for multi-line diagnostics or harness helpers; generated script files live under the task drive. "
        "The underlying command result echoes the resolved cwd."
    )
    # The reconstruction keeps run_command's CURRENT description (the 2A background-child
    # sentence and its local-POSIX limit, the service_teardown=keep clause, the process-stop fact of audit 08.11 item 12), so this
    # derived digest rolled with the one above.
    assert hashlib.sha256(json.dumps(original, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest() == (
        "84dc3f089277322253bd704424284f40bb86ad258a1318dd7e26f12c30a5b9e7"
    )
    assert {
        entry.name: (entry.handler.__module__, entry.handler.__name__)
        for entry in entries
    } == {
        "run_command": ("ouroboros.tools.shell", "_run_shell"),
        "run_script": ("ouroboros.tools.shell", "_run_script"),
    }


def test_shell_facade_reexports_every_moved_identity():
    """``tools/shell.py`` keeps the exact objects, so existing importers — the
    supervisor, server panic paths, skill exec, verify, media and vision — see no
    identity change."""
    for name, owner in _MOVED_OWNERS.items():
        assert hasattr(shell, name), name
        assert getattr(shell, name) is getattr(owner, name), name
    owned = {name for module in _LEAVES for name in vars(module)}
    owned |= set(vars(shell_audit))
    assert set(_MOVED_OWNERS) <= owned
