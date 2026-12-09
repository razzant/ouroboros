#!/usr/bin/env python3
"""Strict JUnit XML must-pass judge for native Windows qualification pytest jobs (#4963, WP7).

Reads one or more pytest ``--junitxml`` files and verifies:
1. Every XML file exists, parses cleanly, has a JUnit ``<testsuite>`` / ``<testsuites>`` root, and contains at least
   one ``<testcase>`` (no empty or malformed report passes).
2. No ``<testcase>`` anywhere in any file has ``<failure>`` or ``<error>`` (unlisted portable tests included), and no
   single XML file repeats a test ID.
3. Every listed must-pass test ID (``classname::name``) ran and ``passed`` (missing, skipped, failed, or errored IDs
   fail with exit code 1). Across multiple XML files (a multi-leg union), a must-pass ID passes when at least one leg
   ran and passed it and no leg failed or errored on it.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import xml.etree.ElementTree as ET

# Pre-existing native Windows foundations (door listener handle inheritance, live TCP owner tables, DACL checks).
FOUNDATION_WINDOWS_IDS = (
    "tests.test_peer_door::test_r7_h2_native_a_contained_tunnel_child_alone_keeps_the_door_address",
    "tests.test_peer_door::test_r7_h2_native_the_door_address_outlives_the_process_that_bound_it",
    "tests.test_peer_win_ssh::test_live_channel_probe_verifies_the_real_listener_owner",
    "tests.test_peer_win_ssh::test_live_resolution_follows_the_product_rule",
    "tests.test_platform_tcp_owner::test_live_private_file_check_reads_the_dacl_of_the_open_handle",
    "tests.test_platform_tcp_owner::test_live_table_attributes_our_own_loopback_pair",
    "tests.test_platform_tcp_owner::test_exclusive_bind_blocks_a_second_binder",
    "tests.test_platform_tcp_owner::test_a_closed_duplicate_leaves_the_exclusive_bind_in_place",
    "tests.test_platform_tcp_owner::test_owner_sid_of_a_fresh_directory_is_this_account",
    "tests.test_platform_tcp_owner::test_live_table_reader_returns_rows_through_the_declared_signature",
    "tests.test_peer_state_files::test_live_registry_and_bindings_record_are_owner_only_on_windows",
    "tests.test_peer_state_files::test_live_verified_service_binding_checks_the_creation_time",
)

# WP2: TLS 1.3 door identity owner-only DACL and exclusive loopback listener on Windows.
WP2_WINDOWS_IDS = (
    "tests.test_peer_tls::test_live_pem_and_its_folder_are_owner_only_on_windows",
    "tests.test_peer_tls_door::test_live_windows_tls_listener_holds_the_loopback_address_exclusively",
)

# WP3: Main listener exclusive bind and accepted-connection owner proof for local CLI calls.
WP3_WINDOWS_IDS = (
    "tests.test_cli_peer_local::test_windows_main_listener_holds_its_address_exclusively",
    "tests.test_cli_peer_local::test_windows_main_port_call_is_decided_by_the_process_that_accepted_it",
)

# WP4: Return-port IPv4/IPv6 listener table proofs and Windows opener verified TLS end.
WP4_WINDOWS_IDS = (
    "tests.test_peer_channel_tls::test_live_an_exclusive_loopback_return_port_is_proven_and_promoted",
    "tests.test_peer_channel_tls::test_live_a_wildcard_ipv6_listener_on_the_return_port_refuses_it_before_any_dial",
    "tests.test_peer_channel_tls::test_live_a_windows_openers_verified_end_carries_pinned_tls",
    "tests.test_platform_tcp_owner::test_live_listener_tables_of_both_families_name_our_listeners",
    "tests.test_platform_tcp_owner::test_live_a_wildcard_listener_beside_the_loopback_listener_is_not_proven[exclusive-loopback-and-wildcard-ipv6]",
    "tests.test_platform_tcp_owner::test_live_a_wildcard_listener_beside_the_loopback_listener_is_not_proven[plain-loopback-and-wildcard-ipv4]",
)

# WP5: Real Windows shells (cmd, Windows PowerShell 5.1, PowerShell 7, Git Bash) and live Windows sshd v3 pairing.
WP5_WINDOWS_IDS = (
    "tests.test_peer_remote_cli::test_live_the_exact_probe_names_each_windows_shell[cmd-cmd]",
    "tests.test_peer_remote_cli::test_live_the_exact_probe_names_each_windows_shell[ps51-powershell]",
    "tests.test_peer_remote_cli::test_live_the_exact_probe_names_each_windows_shell[pwsh7-powershell]",
    "tests.test_peer_remote_cli::test_live_the_exact_probe_names_each_windows_shell[git_bash-remote_shell_unsupported]",
    "tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[cmd-cmd-local]",
    "tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[cmd-cmd-per_user]",
    "tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[cmd-cmd-machine]",
    "tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[cmd-cmd-path]",
    "tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[ps51-powershell-local]",
    "tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[ps51-powershell-per_user]",
    "tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[ps51-powershell-machine]",
    "tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[ps51-powershell-path]",
    "tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[pwsh7-powershell-local]",
    "tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[pwsh7-powershell-per_user]",
    "tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[pwsh7-powershell-machine]",
    "tests.test_peer_remote_cli::test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code[pwsh7-powershell-path]",
    "tests.test_peer_remote_cli::test_live_each_form_says_when_no_cli_is_installed[cmd-cmd]",
    "tests.test_peer_remote_cli::test_live_each_form_says_when_no_cli_is_installed[ps51-powershell]",
    "tests.test_peer_remote_cli::test_live_each_form_says_when_no_cli_is_installed[pwsh7-powershell]",
    "tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[cmd-powershell]",
    "tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[cmd-posix]",
    "tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[ps51-cmd]",
    "tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[ps51-posix]",
    "tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[pwsh7-cmd]",
    "tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[pwsh7-posix]",
    "tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[git_bash-cmd]",
    "tests.test_peer_remote_cli::test_live_a_form_the_shell_cannot_read_is_recognised[git_bash-powershell]",
    "tests.test_peer_win_opener_tls::test_live_a_lent_tls_door_listener_still_names_this_process",
    "tests.test_peer_win_opener_tls::test_live_two_windows_installations_link_over_sshd_and_letters_cross_both_ways",
    "tests.test_peer_win_opener_tls::test_live_a_host_door_on_a_new_port_is_found_again",
    "tests.test_peer_win_opener_tls::test_live_an_exposed_return_port_on_first_introduction_stops_ssh_exe_and_refuses_connect",
    "tests.test_peer_door::test_t2_windows_door_listens_for_its_ssh_channels_and_hosts_no_remote_invite",
    "tests.test_peer_door::test_t2_unsupported_platform_refuses_door_and_keeps_main_port_working",
    "tests.test_cli_peer::test_t7_cli_typed_refusals_when_door_stopped_or_unsupported",
)

# WP6 + Inbound Fix 1 / RR1 non-mutating Windows-only tests (PowerShell writers/parsers, Win32 token, folder pinning).
WP6_READONLY_WINDOWS_IDS = (
    "tests.test_win_hosting_keys::test_python_and_ps_writer_agree_on_fixtures",
    "tests.test_win_hosting_keys::test_ps_key_id_agrees_with_the_python_parser",
    "tests.test_win_hosting_windows::test_detect_unelevated_reads_service_rule_profile_and_config",
    "tests.test_win_hosting_windows::test_uac_admin_reads_real_token",
    "tests.test_win_hosting_windows::test_an_open_file_pins_its_folder_chain",
    "tests.test_win_hosting_windows::test_config_block_keeps_the_files_bytes[plain]",
    "tests.test_win_hosting_windows::test_config_block_keeps_the_files_bytes[bom]",
    "tests.test_win_hosting_windows::test_token_user_sid_survives_garbage_collection",
    "tests.test_win_hosting_windows::test_a_single_firewall_profile_serializes_as_a_list",
    "tests.test_win_hosting_windows::test_two_connections_of_one_network_change_and_check_together",
    "tests.test_win_hosting_windows::test_a_new_servers_first_start_closes_only_its_tcp_22_rule[TCP-22-Inbound-True]",
    "tests.test_win_hosting_windows::test_a_new_servers_first_start_closes_only_its_tcp_22_rule[UDP-22-Inbound-False]",
    "tests.test_win_hosting_windows::test_a_new_servers_first_start_closes_only_its_tcp_22_rule[TCP-2222-Inbound-False]",
    "tests.test_win_hosting_windows::test_a_new_servers_first_start_closes_only_its_tcp_22_rule[TCP-22-Outbound-False]",
)

# WP6 + Inbound Fix 1 mutating tests independent of stock AllowGroups vs own-install server origin.
WP6_MUTATE_COMMON_IDS = (
    "tests.test_win_hosting_windows::test_bootstrap_tampered_script_fails_before_any_setup_command",
    "tests.test_win_hosting_windows::test_elevated_setup_applies_on_adoptable_or_own_server",
    "tests.test_win_hosting_windows::test_admin_keys_file_sddl_is_O_BA_PAI_SY_BA",
    "tests.test_win_hosting_windows::test_result_file_owner_is_administrators_and_receipt_owner_only",
    "tests.test_win_hosting_windows::test_rerun_is_noop",
    "tests.test_win_hosting_windows::test_undo_restores_baseline_differences_empty",
    "tests.test_win_hosting_windows::test_pre_existing_foreign_server_config_and_rule_byte_identical",
    "tests.test_win_hosting_windows::test_a_result_file_the_account_created_first_is_never_read",
)

# WP6 standard-user OpenSSH Users (S-1-5-32-585) test: requires sshd_config with AllowGroups ... "openssh users".
WP6_585_GROUP_IDS = (
    "tests.test_win_hosting_windows::test_standard_user_refused_then_admitted_after_585",
)

# WP6 + Inbound Fix 1 mutating tests that execute on disposable windows-2025 as-found (OURO_WIN_HOSTING_MUTATE=1).
WP6_MUTATE_2025_ONLY_IDS = (
    *WP6_MUTATE_COMMON_IDS,
    *WP6_585_GROUP_IDS,
)

# WP6 own-install password-off test: requires a machine where Setup installs OpenSSH Server itself (windows-2022 leg).
WP6_OWN_INSTALL_IDS = (
    "tests.test_win_hosting_windows::test_password_and_kbdinteractive_refused_after_own_install",
)

SUITES: dict[str, tuple[str, ...]] = {
    "native": (
        *FOUNDATION_WINDOWS_IDS,
        *WP2_WINDOWS_IDS,
        *WP3_WINDOWS_IDS,
        *WP4_WINDOWS_IDS,
        *WP5_WINDOWS_IDS,
        *WP6_READONLY_WINDOWS_IDS,
    ),
    "wp6-mutate-2025": (
        *WP6_READONLY_WINDOWS_IDS,
        *WP6_MUTATE_2025_ONLY_IDS,
    ),
    "wp6-mutate-2022": (
        *WP6_READONLY_WINDOWS_IDS,
        *WP6_MUTATE_COMMON_IDS,
        *WP6_OWN_INSTALL_IDS,
    ),
    "wp6-mutate-full": (
        *WP6_READONLY_WINDOWS_IDS,
        *WP6_MUTATE_2025_ONLY_IDS,
        *WP6_OWN_INSTALL_IDS,
    ),
}

# Tests tracked as NOT PROVEN on a single leg (must still be collected and must never fail or error).
SUITE_TRACKED_NOT_PROVEN: dict[str, tuple[str, ...]] = {
    "wp6-mutate-2025": WP6_OWN_INSTALL_IDS,
    "wp6-mutate-2022": WP6_585_GROUP_IDS,
}


def _detail(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    msg = (elem.get("message") or "").strip()
    body = (elem.text or "").strip().splitlines()
    first = body[0].strip() if body else ""
    text = msg or first
    return " ".join(text.split())[:240]


def _classify_case(case: ET.Element) -> tuple[str, str]:
    err = case.find("error")
    if err is not None:
        return "errored", _detail(err)
    fail = case.find("failure")
    if fail is not None:
        return "failed", _detail(fail)
    skip = case.find("skipped")
    if skip is not None:
        return "skipped", _detail(skip)
    return "passed", ""


def parse_junit_file(path: str | pathlib.Path) -> tuple[list[dict], list[str]]:
    """Parse one JUnit XML file into ``(cases, problems)``. Fails closed on missing, empty, or non-JUnit files."""
    p = pathlib.Path(path)
    label = str(p)
    try:
        if not p.is_file():
            return [], [f"junit file absent: {label}"]
        raw = p.read_bytes()
    except OSError as exc:
        return [], [f"junit file unreadable ({label}): {type(exc).__name__}: {exc}"[:300]]
    if not raw.strip():
        return [], [f"junit file empty: {label}"]
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        return [], [f"junit file malformed XML ({label}): {exc}"[:300]]
    if root.tag not in ("testsuites", "testsuite"):
        return [], [f"junit file root tag is {root.tag!r}, expected 'testsuites' or 'testsuite' ({label})"]
    cases: list[dict] = []
    problems: list[str] = []
    seen_in_file: set[str] = set()
    suites = list(root.iter("testsuite"))
    if root.tag == "testsuites" and root.findall("testcase"):
        problems.append(f"malformed JUnit XML: <testcase> directly under <testsuites> in {label}")
    if not suites:
        return [], [f"junit file contains no <testsuite> elements: {label}"]
    for suite in suites:
        suite_failed = 0
        suite_errored = 0
        for elem in suite.findall("testcase"):
            classname = (elem.get("classname") or "").strip()
            name = (elem.get("name") or "").strip()
            if not classname or not name:
                problems.append(f"malformed <testcase> missing classname or name in {label}: "
                                f"classname={classname!r} name={name!r}")
                continue
            test_id = f"{classname}::{name}"
            outcome, detail = _classify_case(elem)
            if outcome == "failed":
                suite_failed += 1
            elif outcome == "errored":
                suite_errored += 1
            if test_id in seen_in_file:
                problems.append(f"duplicate testcase id in {label}: {test_id}")
            seen_in_file.add(test_id)
            cases.append({"id": test_id, "outcome": outcome, "detail": detail, "file": label})
        for attr, observed in (("failures", suite_failed), ("errors", suite_errored)):
            raw_val = suite.get(attr)
            if raw_val is None:
                continue
            try:
                declared = int(raw_val)
            except ValueError:
                problems.append(f"malformed <testsuite {attr}={raw_val!r}> in {label}")
                continue
            if declared < 0 or declared > observed:
                problems.append(f"testsuite header {attr}={declared} exceeds testcase {attr}={observed} in {label}")
    if not cases and not problems:
        problems.append(f"junit file contains no <testcase> elements: {label}")
    return cases, problems


def judge_junit(xml_paths: list[str | pathlib.Path], must_pass: list[str] | tuple[str, ...], *,
                tracked_not_proven: list[str] | tuple[str, ...] = (),
                require_files: int = 1) -> dict:
    """Pure fail-closed JUnit judge. Returns a dict with ``verdict`` (``PASS`` or ``FAIL``) and ``problems``."""
    paths_list = list(xml_paths or [])
    must_list = list(must_pass or [])
    tracked_list = list(tracked_not_proven or [])
    problems: list[str] = []
    if int(require_files) < 1:
        problems.append(f"invalid require_files={require_files}: must be >= 1")
    if not paths_list:
        problems.append("no JUnit XML files provided")
    elif len(paths_list) < max(int(require_files), 1):
        problems.append(f"expected at least {require_files} JUnit XML files, got {len(paths_list)}")
    seen_files: set[str] = set()
    for path in paths_list:
        norm = os.path.normcase(os.path.abspath(str(path)))
        if norm in seen_files:
            problems.append(f"duplicate JUnit XML path provided: {path}")
        seen_files.add(norm)
    if not must_list:
        problems.append("must-pass list is empty")
    if len(set(must_list)) != len(must_list):
        seen: set[str] = set()
        dups = sorted({t for t in must_list if t in seen or seen.add(t)})
        problems.append(f"duplicate IDs in must-pass configuration: {dups}")

    all_cases: list[dict] = []
    by_id: dict[str, list[dict]] = {}
    per_file: list[dict] = []
    for path in paths_list:
        cases, file_problems = parse_junit_file(path)
        problems.extend(file_problems)
        file_counts = {k: sum(1 for c in cases if c["outcome"] == k)
                       for k in ("passed", "failed", "errored", "skipped")}
        per_file.append({"file": str(path), "counts": file_counts, "problems": list(file_problems)})
        for case in cases:
            all_cases.append(case)
            by_id.setdefault(case["id"], []).append(case)

    counts = {k: sum(1 for c in all_cases if c["outcome"] == k)
              for k in ("passed", "failed", "errored", "skipped")}

    unexpected_bad: list[dict] = []
    must_set = set(must_list)
    for case in all_cases:
        if case["outcome"] in ("failed", "errored") and case["id"] not in must_set:
            unexpected_bad.append(case)
            problems.append(f"test {case['outcome']} in {case['file']}: {case['id']}"
                            + (f" ({case['detail']})" if case["detail"] else ""))

    passed_must: list[str] = []
    missing_must: list[str] = []
    skipped_must: list[dict] = []
    failed_must: list[dict] = []
    errored_must: list[dict] = []

    for test_id in must_list:
        entries = by_id.get(test_id)
        if not entries:
            missing_must.append(test_id)
            problems.append(f"must-pass test missing: {test_id}")
            continue
        outcomes = [e["outcome"] for e in entries]
        if "errored" in outcomes:
            first = next(e for e in entries if e["outcome"] == "errored")
            errored_must.append(first)
            problems.append(f"must-pass test errored in {first['file']}: {test_id}"
                            + (f" ({first['detail']})" if first["detail"] else ""))
        elif "failed" in outcomes:
            first = next(e for e in entries if e["outcome"] == "failed")
            failed_must.append(first)
            problems.append(f"must-pass test failed in {first['file']}: {test_id}"
                            + (f" ({first['detail']})" if first["detail"] else ""))
        elif "passed" in outcomes:
            passed_must.append(test_id)
        else:
            first = entries[0]
            files_skipped = ", ".join(e["file"] for e in entries)
            skipped_must.append(first)
            problems.append(f"must-pass test skipped ({files_skipped}): {test_id}"
                            + (f" ({first['detail']})" if first["detail"] else ""))

    not_proven_records: list[dict] = []
    for test_id in tracked_list:
        entries = by_id.get(test_id)
        if not entries:
            problems.append(f"tracked test missing from collection: {test_id}")
            continue
        outcomes = [e["outcome"] for e in entries]
        if "passed" not in outcomes and all(o == "skipped" for o in outcomes):
            not_proven_records.append({"id": test_id, "status": "NOT-PROVEN", "detail": entries[0]["detail"]})

    verdict = "PASS" if not problems and len(passed_must) == len(must_list) else "FAIL"
    return {
        "verdict": verdict,
        "files": [str(p) for p in paths_list],
        "per_file": per_file,
        "counts": counts,
        "must_pass_required": len(must_list),
        "must_pass_passed": len(passed_must),
        "missing": missing_must,
        "skipped_must_pass": skipped_must,
        "failed_must_pass": failed_must,
        "errored_must_pass": errored_must,
        "unexpected_failures": unexpected_bad,
        "not_proven_on_this_leg": not_proven_records,
        "problems": problems,
    }


def format_summary(result: dict, *, title: str = "Native Windows pytest must-pass judge") -> str:
    counts = result["counts"]
    lines = [
        f"## {title} — verdict: {result['verdict']}",
        "",
        f"- Total JUnit cases: {counts['passed']} passed, {counts['failed']} failed, "
        f"{counts['errored']} errored, {counts['skipped']} skipped",
        f"- Must-pass IDs: {result['must_pass_passed']} / {result['must_pass_required']} passed",
    ]
    if len(result.get("per_file") or []) > 1:
        lines.append("- Legs:")
        for leg in result["per_file"]:
            lc = leg["counts"]
            lines.append(f"  - `{leg['file']}`: {lc['passed']} passed, {lc['failed']} failed, "
                         f"{lc['errored']} errored, {lc['skipped']} skipped")
    if result["not_proven_on_this_leg"]:
        lines.append("- Out-of-scope leg items (NOT PROVEN on this image):")
        for item in result["not_proven_on_this_leg"]:
            lines.append(f"  - `{item['id']}`: {item['detail'] or 'skipped'}")
    if result["problems"]:
        lines.append("")
        lines.append("### Problems")
        for problem in result["problems"][:60]:
            lines.append(f"- {problem}")
        if len(result["problems"]) > 60:
            lines.append(f"- ... ({len(result['problems']) - 60} more)")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strict JUnit XML must-pass judge for Windows qualification.")
    ap.add_argument("xml", nargs="+", help="One or more pytest --junitxml files")
    ap.add_argument("--suite", choices=sorted(SUITES), help="Named must-pass suite")
    ap.add_argument("--id", dest="ids", action="append", default=[],
                    help="Explicit must-pass classname::name (repeatable; combined with --suite if both given)")
    ap.add_argument("--require-files", type=int, default=1,
                    help="Minimum number of distinct JUnit XML files required (e.g. 2 for a two-leg union)")
    ap.add_argument("--json-out", default="", help="Write structured JSON verdict to this path")
    ap.add_argument("--title", default="", help="Heading for stdout / GITHUB_STEP_SUMMARY")
    ap.add_argument("--no-step-summary", action="store_true", help="Do not append to GITHUB_STEP_SUMMARY")
    args = ap.parse_args(argv)

    must_pass: list[str] = []
    tracked: list[str] = []
    if args.suite:
        must_pass.extend(SUITES[args.suite])
        tracked.extend(SUITE_TRACKED_NOT_PROVEN.get(args.suite, ()))
    if args.ids:
        must_pass.extend(args.ids)
    if not must_pass:
        ap.error("provide --suite and/or at least one --id")

    result = judge_junit(args.xml, must_pass, tracked_not_proven=tracked, require_files=args.require_files)
    if args.suite:
        result["suite"] = args.suite
    if args.json_out:
        out_path = pathlib.Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    title = args.title or (f"JUnit must-pass judge ({args.suite})" if args.suite else "JUnit must-pass judge")
    summary = format_summary(result, title=title)
    if not args.no_step_summary and os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(summary)
    sys.stdout.write(summary)
    return 0 if result["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
