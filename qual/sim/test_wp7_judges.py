#!/usr/bin/env python3
"""Offline simulation tests for WP7 judges and workflow wiring (#4963).

Usage:
    python3 -I -B research/90-windows-peer/qual/sim/test_wp7_judges.py [qual_dir] [product_repo_dir]

Pure Python stdlib only, no network, no subprocesses. Prints OK/BAD per check and exits 1 if any check fails.
Covers:
  A. Strict JUnit must-pass judge (qual/junit_judge.py): true PASS (70 native IDs), missing ID, skipped ID, errored ID,
     failed ID, unlisted portable test failure, absent/empty/malformed/non-JUnit/zero-testcase/header-error XML,
     duplicate ID in one XML, single-leg tracked NOT PROVEN on windows-2025 (wp6-mutate-2025) and windows-2022
     (wp6-mutate-2022), two-leg union outcome matrix and --require-files 2 file-integrity rules (wp6-mutate-full),
     CLI exit codes, and AST parity of every listed test function against impl/ouroboros/tests/*.py when present.
  B. Suite B setup, reach, and Windows hosting API judges (qual/hostqual.py): true PASS (applied and nothing_to_do
     with actions=[]), profile id string validation on setup_request.interfaces, single-claim 409 setup_running
     retry handoff, elevation blocked -> NOT PROVEN, scripted fallback -> b0 NOT-PROVEN (never PASS), and bad
     banner/fingerprint/user/LOCALAPPDATA/shim/FAKE_HOST_CLI -> FAIL.
  C. Suite B scenario pure judges and verdict/exit_code (qual/hostqual.py): true PASS plus synthetic negative records
     for judge_cli, judge_intro, judge_isolation, judge_drop, judge_squat, judge_second_account, judge_impostor,
     judge_moved, judge_host_flight, judge_forward_refusal, judge_shell_refused, judge_panic_hold, judge_host_revoke,
     judge_opener_stops, judge_guest_restart, and verdict/exit_code.
  D. Workflow wiring invariants (qual/windows-peer-qual.yml): Suite A unchanged, Suite B jobs + native/WP6 pytest jobs
     present (including wp6-hosting-mutate-2022 <= 60 min on windows-2022 and wp6-hosting-union with needs + if: always()),
     every new job <= 120 minutes, required environment variables and judge steps wired.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
import pathlib
import re
import sys
import tempfile
import xml.sax.saxutils as saxutils
from contextlib import redirect_stdout

HERE = pathlib.Path(__file__).resolve().parent
QUAL = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent
DEFAULT_REPO = HERE.parents[3] / "impl" / "ouroboros"
REPO = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else DEFAULT_REPO

if str(QUAL) not in sys.path:
    sys.path.insert(0, str(QUAL))

import coordinator as C  # noqa: E402
import hostqual as H  # noqa: E402
import junit_judge as J  # noqa: E402

results: list[bool] = []


def check(name: str, ok: bool, detail: object = "") -> None:
    results.append(bool(ok))
    text = str(detail).replace("\n", " ")[:360]
    print(f"{'OK ' if ok else 'BAD'} {name}" + (f": {text}" if text else ""), flush=True)


# -- Helpers for synthetic JUnit XML ---------------------------------------------------------------------------------
def write_junit(path: pathlib.Path, cases: list[tuple[str, str, str]]) -> pathlib.Path:
    """Write a JUnit XML file from ``[(classname::name, outcome, message), ...]``."""
    lines = ['<?xml version="1.0" encoding="utf-8"?>', '<testsuites><testsuite name="pytest">']
    for test_id, outcome, msg in cases:
        cls, name = test_id.split("::", 1)
        cls_attr = saxutils.quoteattr(cls)
        name_attr = saxutils.quoteattr(name)
        msg_attr = saxutils.quoteattr(msg or outcome)
        if outcome == "passed":
            lines.append(f"  <testcase classname={cls_attr} name={name_attr} time=\"0.010\" />")
        elif outcome == "skipped":
            lines.append(f"  <testcase classname={cls_attr} name={name_attr} time=\"0.001\">"
                         f"<skipped type=\"pytest.skip\" message={msg_attr}>{saxutils.escape(msg)}</skipped></testcase>")
        elif outcome == "failed":
            lines.append(f"  <testcase classname={cls_attr} name={name_attr} time=\"0.020\">"
                         f"<failure message={msg_attr}>{saxutils.escape(msg)}</failure></testcase>")
        elif outcome == "errored":
            lines.append(f"  <testcase classname={cls_attr} name={name_attr} time=\"0.020\">"
                         f"<error message={msg_attr}>{saxutils.escape(msg)}</error></testcase>")
        else:
            raise ValueError(outcome)
    lines.append("</testsuite></testsuites>")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def part_a_junit(tmp: pathlib.Path) -> None:
    native_ids = list(J.SUITES["native"])
    extra_posix_skip = ("tests.test_peer_tls_door::test_a_boot_without_v3_starts_no_tls_door_and_mints_no_identity",
                        "skipped", "POSIX Unix-domain letters door only")
    extra_portable_pass = ("tests.test_peer_tls::test_no_identity_exists_before_one_is_needed", "passed", "")

    # A1: True PASS (all must-pass IDs pass; unlisted POSIX skip allowed; CLI main returns 0 and writes JSON)
    good_xml = write_junit(tmp / "good-native.xml",
                           [(tid, "passed", "") for tid in native_ids] + [extra_posix_skip, extra_portable_pass])
    res = J.judge_junit([good_xml], native_ids)
    json_out = tmp / "verdict-a1.json"
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = J.main(["--suite", "native", "--no-step-summary", "--json-out", str(json_out), str(good_xml)])
    saved = json.loads(json_out.read_text(encoding="utf-8"))
    check("A1 JUnit true PASS (all 70 native IDs passed + unlisted POSIX skip)",
          res["verdict"] == "PASS" and res["problems"] == [] and rc == 0 and saved["verdict"] == "PASS"
          and res["must_pass_passed"] == len(native_ids),
          {"required": res["must_pass_required"], "counts": res["counts"]})

    # A2: Missing must-pass ID -> FAIL (exit 1)
    victim = native_ids[14]
    missing_xml = write_junit(tmp / "missing.xml",
                              [(tid, "passed", "") for tid in native_ids if tid != victim])
    res_miss = J.judge_junit([missing_xml], native_ids)
    with redirect_stdout(io.StringIO()):
        rc_miss = J.main(["--suite", "native", "--no-step-summary", str(missing_xml)])
    check("A2 JUnit missing must-pass ID -> FAIL (exit 1)",
          res_miss["verdict"] == "FAIL" and rc_miss == 1 and res_miss["missing"] == [victim]
          and any("must-pass test missing" in p and victim in p for p in res_miss["problems"]),
          res_miss["problems"])

    # A3: Skipped must-pass ID -> FAIL (exit 1)
    skip_victim = "tests.test_peer_win_opener_tls::test_live_two_windows_installations_link_over_sshd_and_letters_cross_both_ways"
    skipped_xml = write_junit(tmp / "skipped.xml",
                              [(tid, "skipped" if tid == skip_victim else "passed", "no sshd alias")
                               for tid in native_ids])
    res_skip = J.judge_junit([skipped_xml], native_ids)
    with redirect_stdout(io.StringIO()):
        rc_skip = J.main(["--suite", "native", "--no-step-summary", str(skipped_xml)])
    check("A3 JUnit skipped must-pass ID -> FAIL (exit 1)",
          res_skip["verdict"] == "FAIL" and rc_skip == 1
          and [e["id"] for e in res_skip["skipped_must_pass"]] == [skip_victim]
          and any("must-pass test skipped" in p and skip_victim in p for p in res_skip["problems"]),
          res_skip["problems"])

    # A4: Errored must-pass ID -> FAIL (exit 1)
    err_victim = native_ids[0]
    err_xml = write_junit(tmp / "errored.xml",
                          [(tid, "errored" if tid == err_victim else "passed", "fixture crash")
                           for tid in native_ids])
    res_err = J.judge_junit([err_xml], native_ids)
    with redirect_stdout(io.StringIO()):
        rc_err = J.main(["--suite", "native", "--no-step-summary", str(err_xml)])
    check("A4 JUnit errored must-pass ID -> FAIL (exit 1)",
          res_err["verdict"] == "FAIL" and rc_err == 1
          and [e["id"] for e in res_err["errored_must_pass"]] == [err_victim],
          res_err["problems"])

    # A5: Failed must-pass ID -> FAIL (exit 1)
    fail_victim = native_ids[-1]
    fail_xml = write_junit(tmp / "failed.xml",
                           [(tid, "failed" if tid == fail_victim else "passed", "AssertionError")
                            for tid in native_ids])
    res_fail = J.judge_junit([fail_xml], native_ids)
    check("A5 JUnit failed must-pass ID -> FAIL",
          res_fail["verdict"] == "FAIL" and [e["id"] for e in res_fail["failed_must_pass"]] == [fail_victim],
          res_fail["problems"])

    # A6: Unlisted portable test failed while all must-pass IDs passed -> FAIL
    unlisted_fail = ("tests.test_win_hosting_api::test_routes_mounted_and_indexed_on_every_platform",
                     "failed", "status 500")
    unlisted_xml = write_junit(tmp / "unlisted-fail.xml",
                               [(tid, "passed", "") for tid in native_ids] + [unlisted_fail])
    res_unlisted = J.judge_junit([unlisted_xml], native_ids)
    check("A6 JUnit unlisted portable test failure -> FAIL",
          res_unlisted["verdict"] == "FAIL"
          and [e["id"] for e in res_unlisted["unexpected_failures"]] == [unlisted_fail[0]],
          res_unlisted["problems"])

    # A7: Absent, empty, malformed, wrong-root, and zero-testcase JUnit files -> all FAIL
    absent = tmp / "does-not-exist.xml"
    empty = tmp / "empty.xml"
    empty.write_text("   \n", encoding="utf-8")
    malformed = tmp / "malformed.xml"
    malformed.write_text("<testsuite><testcase classname='a' name='b'>", encoding="utf-8")
    wrong_root = tmp / "wrong-root.xml"
    wrong_root.write_text("<html><body>not junit</body></html>", encoding="utf-8")
    zero_cases = tmp / "zero-cases.xml"
    zero_cases.write_text('<testsuites><testsuite name="pytest" tests="0"/></testsuites>', encoding="utf-8")

    bad_files_ok = True
    bad_details = {}
    for label, fpath in (("absent", absent), ("empty", empty), ("malformed", malformed),
                         ("wrong_root", wrong_root), ("zero_cases", zero_cases)):
        r = J.judge_junit([fpath], [native_ids[0]])
        with redirect_stdout(io.StringIO()):
            code = J.main(["--id", native_ids[0], "--no-step-summary", str(fpath)])
        ok = r["verdict"] == "FAIL" and code == 1 and bool(r["problems"])
        bad_files_ok = bad_files_ok and ok
        bad_details[label] = r["problems"]
    check("A7 JUnit absent/empty/malformed/wrong-root/zero-testcase files -> all FAIL (exit 1)",
          bad_files_ok, bad_details)

    # A8: Duplicate test ID within a single XML file -> FAIL
    dup_xml = write_junit(tmp / "dup.xml", [(native_ids[0], "passed", ""), (native_ids[0], "passed", "")])
    res_dup = J.judge_junit([dup_xml], [native_ids[0]])
    check("A8 JUnit duplicate testcase ID inside one XML -> FAIL",
          res_dup["verdict"] == "FAIL" and any("duplicate testcase id" in p for p in res_dup["problems"]),
          res_dup["problems"])

    # A9: WP6 single-leg NOT-PROVEN tracking on windows-2025 (wp6-mutate-2025) and windows-2022 (wp6-mutate-2022)
    wp6_2025_ids = list(J.SUITES["wp6-mutate-2025"])
    wp6_2022_ids = list(J.SUITES["wp6-mutate-2022"])
    wp6_full_ids = list(J.SUITES["wp6-mutate-full"])
    own_install_id = J.WP6_OWN_INSTALL_IDS[0]
    std_user_id = J.WP6_585_GROUP_IDS[0]
    portable_wp6_id = "tests.test_win_hosting_readiness::test_a_server_ouroboros_installed_stays_its_own_after_undo"

    leg_2025 = write_junit(tmp / "wp6-2025.xml",
                           [(tid, "passed", "") for tid in wp6_2025_ids]
                           + [(own_install_id, "skipped", "Ouroboros adopted this server"),
                              (portable_wp6_id, "passed", "")])
    with redirect_stdout(io.StringIO()):
        rc_2025 = J.main(["--suite", "wp6-mutate-2025", "--no-step-summary", str(leg_2025)])
    res_2025 = J.judge_junit([leg_2025], wp6_2025_ids, tracked_not_proven=[own_install_id])
    leg_2025_uncollected = write_junit(tmp / "wp6-2025-uncollected.xml",
                                       [(tid, "passed", "") for tid in wp6_2025_ids])
    res_2025_missing_tracked = J.judge_junit([leg_2025_uncollected], wp6_2025_ids, tracked_not_proven=[own_install_id])

    leg_2022 = write_junit(tmp / "wp6-2022.xml",
                           [(tid, "passed", "") for tid in wp6_2022_ids]
                           + [(std_user_id, "skipped", "no 585 group restriction"),
                              (portable_wp6_id, "passed", "")])
    with redirect_stdout(io.StringIO()):
        rc_2022 = J.main(["--suite", "wp6-mutate-2022", "--no-step-summary", str(leg_2022)])
    res_2022 = J.judge_junit([leg_2022], wp6_2022_ids, tracked_not_proven=[std_user_id])
    leg_2022_own_skipped = write_junit(tmp / "wp6-2022-own-skipped.xml",
                                       [(tid, "skipped" if tid == own_install_id else "passed", "server preinstalled")
                                        for tid in wp6_2022_ids]
                                       + [(std_user_id, "skipped", "no 585")])
    with redirect_stdout(io.StringIO()):
        rc_2022_own_skipped = J.main(["--suite", "wp6-mutate-2022", "--no-step-summary", str(leg_2022_own_skipped)])
    leg_2022_uncollected = write_junit(tmp / "wp6-2022-uncollected.xml",
                                       [(tid, "passed", "") for tid in wp6_2022_ids])
    res_2022_missing_tracked = J.judge_junit([leg_2022_uncollected], wp6_2022_ids, tracked_not_proven=[std_user_id])

    check("A9 WP6 single-leg judges (wp6-mutate-2025 & wp6-mutate-2022) and tracked NOT-PROVEN rules",
          rc_2025 == 0 and res_2025["verdict"] == "PASS"
          and [r["id"] for r in res_2025["not_proven_on_this_leg"]] == [own_install_id]
          and res_2025_missing_tracked["verdict"] == "FAIL"
          and rc_2022 == 0 and res_2022["verdict"] == "PASS"
          and [r["id"] for r in res_2022["not_proven_on_this_leg"]] == [std_user_id]
          and rc_2022_own_skipped == 1
          and res_2022_missing_tracked["verdict"] == "FAIL",
          {"2025": res_2025["verdict"], "2022": res_2022["verdict"], "2022_own_skipped_rc": rc_2022_own_skipped})

    # A10: AST cross-check of every listed must-pass function against impl/ouroboros/tests/*.py
    tests_dir = REPO / "tests"
    if tests_dir.is_dir():
        fn_cache: dict[str, set[str]] = {}
        missing_in_repo: list[str] = []
        all_configured = sorted({tid for ids in J.SUITES.values() for tid in ids}
                                | {tid for ids in J.SUITE_TRACKED_NOT_PROVEN.values() for tid in ids})
        for tid in all_configured:
            mod, raw_name = tid.split("::", 1)
            fn_name = raw_name.split("[", 1)[0]
            rel = pathlib.Path(*mod.split(".")).with_suffix(".py")
            fpath = REPO / rel
            if mod not in fn_cache:
                if not fpath.is_file():
                    fn_cache[mod] = set()
                else:
                    tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=str(fpath))
                    fn_cache[mod] = {node.name for node in ast.walk(tree)
                                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
            if fn_name not in fn_cache[mod]:
                missing_in_repo.append(tid)
        check("A10 Every configured must-pass test function exists in impl/ouroboros/tests",
              missing_in_repo == [],
              {"checked_ids": len(all_configured), "missing": missing_in_repo})
    else:
        check("A10 Product checkout absent: suite lists still non-empty and duplicate-free",
              all(len(ids) == len(set(ids)) > 0 for ids in J.SUITES.values()),
              {k: len(v) for k, v in J.SUITES.items()})

    # A11: WP6 multi-leg union rules (--suite wp6-mutate-full --require-files 2):
    #   - passes if every must-pass ID passed on >=1 leg and failed/errored on none (skipped or missing on 1 leg ok);
    #   - fails if any must-pass ID is skipped/missing on BOTH legs ((skip,skip), (miss,miss), (skip,miss), (miss,skip));
    #   - fails if any failure or error occurs anywhere (must-pass or unlisted portable test, on either leg).
    union_json = tmp / "union-verdict.json"
    with redirect_stdout(io.StringIO()):
        rc_union_ok = J.main(["--suite", "wp6-mutate-full", "--require-files", "2", "--no-step-summary",
                              "--json-out", str(union_json), str(leg_2025), str(leg_2022)])
    saved_union = json.loads(union_json.read_text(encoding="utf-8"))

    # Passed on one leg, missing on the other valid leg -> PASS
    leg_2022_omit_std = write_junit(tmp / "wp6-2022-omit-std.xml",
                                    [(tid, "passed", "") for tid in wp6_2022_ids])
    res_pass_and_missing = J.judge_junit([leg_2025, leg_2022_omit_std], wp6_full_ids, require_files=2)

    # Skipped or missing on BOTH legs -> FAIL
    res_skip_both = J.judge_junit([leg_2025, leg_2022_own_skipped], wp6_full_ids, require_files=2)
    leg_2025_omit_own = write_junit(tmp / "wp6-2025-omit-own.xml",
                                    [(tid, "passed", "") for tid in wp6_2025_ids])
    leg_2022_omit_own = write_junit(tmp / "wp6-2022-omit-own.xml",
                                    [(tid, "passed", "") for tid in wp6_full_ids if tid != own_install_id])
    res_miss_both = J.judge_junit([leg_2025_omit_own, leg_2022_omit_own], wp6_full_ids, require_files=2)
    res_skip_miss = J.judge_junit([leg_2025, leg_2022_omit_own], wp6_full_ids, require_files=2)
    res_miss_skip = J.judge_junit([leg_2025_omit_own, leg_2022_own_skipped], wp6_full_ids, require_files=2)

    # Must-pass passed on leg 1 but failed or errored on leg 2 (and vice versa) -> FAIL
    shared_victim = J.WP6_MUTATE_COMMON_IDS[0]
    leg_2022_fail_one = write_junit(tmp / "wp6-2022-fail-one.xml",
                                    [(tid, "failed" if tid == shared_victim else "passed", "boom")
                                     for tid in wp6_2022_ids])
    leg_2022_err_one = write_junit(tmp / "wp6-2022-err-one.xml",
                                   [(tid, "errored" if tid == shared_victim else "passed", "setup error")
                                    for tid in wp6_2022_ids])
    res_pass_fail = J.judge_junit([leg_2025, leg_2022_fail_one], wp6_full_ids, require_files=2)
    res_fail_pass = J.judge_junit([leg_2022_fail_one, leg_2025], wp6_full_ids, require_files=2)
    res_pass_err = J.judge_junit([leg_2025, leg_2022_err_one], wp6_full_ids, require_files=2)
    res_err_pass = J.judge_junit([leg_2022_err_one, leg_2025], wp6_full_ids, require_files=2)

    # Unlisted portable test passed on leg 1, failed or errored on leg 2 -> FAIL
    leg_2022_unlisted_fail = write_junit(tmp / "wp6-2022-unlisted-fail.xml",
                                         [(tid, "passed", "") for tid in wp6_2022_ids]
                                         + [(portable_wp6_id, "failed", "portable regression")])
    leg_2022_unlisted_err = write_junit(tmp / "wp6-2022-unlisted-err.xml",
                                        [(tid, "passed", "") for tid in wp6_2022_ids]
                                        + [(portable_wp6_id, "errored", "portable fixture crash")])
    res_unlisted_fail_union = J.judge_junit([leg_2025, leg_2022_unlisted_fail], wp6_full_ids, require_files=2)
    res_unlisted_err_union = J.judge_junit([leg_2025, leg_2022_unlisted_err], wp6_full_ids, require_files=2)

    check("A11 WP6 two-leg union outcome matrix (pass-on-one, skip/miss-on-both, fail/error-anywhere)",
          rc_union_ok == 0 and saved_union["verdict"] == "PASS" and len(saved_union["per_file"]) == 2
          and res_pass_and_missing["verdict"] == "PASS"
          and res_skip_both["verdict"] == "FAIL" and [e["id"] for e in res_skip_both["skipped_must_pass"]] == [own_install_id]
          and res_miss_both["verdict"] == "FAIL" and res_miss_both["missing"] == [own_install_id]
          and res_skip_miss["verdict"] == "FAIL"
          and res_miss_skip["verdict"] == "FAIL"
          and res_pass_fail["verdict"] == "FAIL" and res_fail_pass["verdict"] == "FAIL"
          and res_pass_err["verdict"] == "FAIL" and res_err_pass["verdict"] == "FAIL"
          and res_unlisted_fail_union["verdict"] == "FAIL"
          and res_unlisted_err_union["verdict"] == "FAIL",
          {"union_ok": saved_union["verdict"], "skip_both": res_skip_both["problems"],
           "skip_miss": res_skip_miss["problems"], "unlisted_fail": res_unlisted_fail_union["problems"]})

    # A12: Union file-integrity & --require-files 2 rules (absent/malformed/duplicate/single-leg never pass even if leg 1 has all 24)
    leg_all_24 = write_junit(tmp / "wp6-all-24.xml", [(tid, "passed", "") for tid in wp6_full_ids])
    suite_err_header = tmp / "suite-header-error.xml"
    suite_err_header.write_text(
        '<?xml version="1.0" encoding="utf-8"?>'
        f'<testsuites><testsuite name="pytest" errors="1" failures="0">'
        f'<testcase classname="tests.test_win_hosting_keys" name="test_ps_key_id_agrees_with_the_python_parser"/>'
        f'</testsuite></testsuites>',
        encoding="utf-8",
    )
    with redirect_stdout(io.StringIO()):
        rc_single_for_two = J.main(["--suite", "wp6-mutate-full", "--require-files", "2", "--no-step-summary",
                                    str(leg_all_24)])
        rc_dup_path = J.main(["--suite", "wp6-mutate-full", "--require-files", "2", "--no-step-summary",
                              str(leg_all_24), str(leg_all_24)])
    union_bad_files_ok = (rc_single_for_two == 1 and rc_dup_path == 1)
    union_bad_details: dict[str, object] = {"single_rc": rc_single_for_two, "dup_rc": rc_dup_path}
    for label, bad_leg in (("absent", absent), ("empty", empty), ("malformed", malformed),
                           ("wrong_root", wrong_root), ("zero_cases", zero_cases),
                           ("suite_header_err", suite_err_header)):
        r_ab = J.judge_junit([leg_all_24, bad_leg], wp6_full_ids, require_files=2)
        r_ba = J.judge_junit([bad_leg, leg_all_24], wp6_full_ids, require_files=2)
        with redirect_stdout(io.StringIO()):
            rc_ab = J.main(["--suite", "wp6-mutate-full", "--require-files", "2", "--no-step-summary",
                            str(leg_all_24), str(bad_leg)])
        ok = r_ab["verdict"] == "FAIL" and r_ba["verdict"] == "FAIL" and rc_ab == 1
        union_bad_files_ok = union_bad_files_ok and ok
        union_bad_details[label] = r_ab["problems"]
    check("A12 WP6 union rejects 1-file/duplicate-file and absent/empty/malformed/header-error leg even when other leg passed all 24",
          union_bad_files_ok, union_bad_details)


# -- Helpers for Suite B synthetic records --------------------------------------------------------------------------
RUN_A = "a" * 32
RUN_B = "b" * 32
CERT_WIN = "c" * 64
CERT_LIN = "d" * 64
CERT_IMP = "e" * 64
LINK_ID = "0123456789abcdeffedcba9876543210"
LINK16 = LINK_ID[:16]


def good_card(session: str = "0000000000a1", since: str = "2026-12-09T12:00:00Z") -> dict:
    return {"state": "up", "reason": "", "subreason": "return_check_verified",
            "remote_code_check": "confirmed", "last_check": "", "session": session, "since": since}


def good_result_facts(marker: str = "WORK-RESULT", run: str = RUN_A) -> dict:
    text = f"{marker}\nSynthetic text."
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "via": "inline",
        "artifact_sha_ok": "None",
        "expected_chars": len(text),
        "expected_sha256": sha,
        "full_chars": str(len(text)),
        "full_sha256": sha,
        "run": run,
        "result_run": run,
        "payload_run": run,
    }


def good_exchange(tag: str, floor: float) -> dict:
    legs: dict = {"tag": tag, "started_at": floor + 1.0, "budget_s": 960.0}
    for idx, direction in enumerate(("W2L", "L2W")):
        txt = C.exchange_text(f"{tag}-{direction}")
        sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        run_id = f"{idx + 1:032x}"
        legs[direction] = {
            "status": "completed",
            "sender_final": f"{tag}-{direction}-FINAL: {tag}-{direction}-RESULT ok",
            "via": "inline",
            "expected_chars": len(txt),
            "expected_sha256": sha,
            "full_chars": str(len(txt)),
            "full_sha256": sha,
            "run": run_id,
            "result_run": run_id,
            "payload_run": run_id,
            "sent_at": floor + 1.5,
            "reply_at": floor + 6.0,
        }
    return legs


def good_reach() -> dict:
    fp = "SHA256:00lGyKOqwgve88gJDAvoyWMEL/J/JvcBziWvCnhilAs"
    return {
        "host_key": {"line": "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAI test", "fingerprint": fp},
        "first_connect": {"user": "runneradmin", "fingerprints": [fp]},
        "banner": {"banner": "SSH-2.0-OpenSSH_for_Windows_9.5p2"},
        "ssh_run": {"rc": 0, "stdout": r"QUALREACH runneradmin C:\Users\runneradmin\AppData\Local"},
        "expect": {"user": "runneradmin", "localappdata": r"C:\Users\runneradmin\AppData\Local"},
    }


def good_shim(data_dir: str = r"C:\Users\runneradmin\AppData\Local\Temp\wroot\data") -> dict:
    text = H.shim_text(r"D:\a\ouroboros\ouroboros", data_dir, r"D:\a\qual-out\cli-calls.log")
    return {"path": r"C:\Users\runneradmin\AppData\Local\Ouroboros\bin\ouroboros.cmd",
            "text": text, "data_dir": data_dir, "host_data_dir": data_dir, "fake_host_cli_env": None}


def good_setup() -> dict:
    return {
        "setup_request": {"interfaces": []},
        "network_offer_ids": ["{11111111-2222-3333-4444-555555555555}"],
        "setup_post": {"status": 202, "body": {"operation_id": "op-1"}},
        "setup_op": {"final": {"id": "op-1", "state": "done", "outcome": "applied", "actions": [{"name": "service"}]}},
        "authorize_post": {"status": 202, "body": {"operation_id": "op-2"}},
        "authorize_op": {"final": {"id": "op-2", "state": "done", "outcome": "applied",
                                   "actions": [{"name": "admin_key"}]}},
        "status_after": {"status": 200, "body": {"items": [{"id": name, "state": "ready"} for name in H.SETUP_ITEMS]}},
        "reach": good_reach(),
        "shim": good_shim(),
    }


def part_b_setup_and_api(tmp: pathlib.Path) -> None:
    # B1: True PASS for judge_reach + judge_setup (both 202 admin key and 200 standard-account key)
    base = good_setup()
    std = copy.deepcopy(base)
    std["authorize_post"] = {"status": 200, "body": {"written": True}}
    std.pop("authorize_op", None)
    check("B1 judge_setup & judge_reach true PASS (admin 202 and standard-user 200)",
          H.judge_setup(base) == [] and H.judge_setup(std) == [],
          {"admin": H.judge_setup(base), "std": H.judge_setup(std)})

    # B2: Product API contracts: Setup nothing_to_do + actions==[] PASS; non-empty actions or integer interfaces FAIL
    noop = copy.deepcopy(base)
    noop["setup_op"] = {"final": {"id": "op-1", "state": "done", "outcome": "nothing_to_do", "actions": []}}
    bad_noop_actions = copy.deepcopy(base)
    bad_noop_actions["setup_op"] = {"final": {"id": "op-1", "state": "done", "outcome": "nothing_to_do",
                                              "actions": [{"name": "service"}]}}
    bad_auth_noop = copy.deepcopy(base)
    bad_auth_noop["authorize_op"] = {"final": {"id": "op-2", "state": "done", "outcome": "nothing_to_do", "actions": []}}
    bad_int_ifaces = copy.deepcopy(base)
    bad_int_ifaces["setup_request"] = {"interfaces": [7]}  # old integer InterfaceIndex shape must fail
    good_str_ifaces = copy.deepcopy(base)
    good_str_ifaces["setup_request"] = {"interfaces": ["{11111111-2222-3333-4444-555555555555}"]}
    check("B2 Setup nothing_to_do/actions=[] & interfaces: List[str] rules",
          H.judge_setup(noop) == []
          and H.judge_setup(good_str_ifaces) == []
          and bool(H.judge_setup(bad_noop_actions))
          and bool(H.judge_setup(bad_auth_noop))
          and any("interfaces" in p for p in H.judge_setup(bad_int_ifaces)),
          {"noop": H.judge_setup(noop), "bad_noop": H.judge_setup(bad_noop_actions),
           "bad_auth": H.judge_setup(bad_auth_noop), "bad_ifaces": H.judge_setup(bad_int_ifaces)})

    # B3: Single-claim 409 setup_running handoff in post_hosting_op
    class FakeWinCtl:
        def __init__(self, answers: list[dict]) -> None:
            self.answers = list(answers)
            self.calls = 0

        def api_status(self, method: str, path: str, body: dict | None = None) -> dict:
            self.calls += 1
            return self.answers.pop(0)

    ctl_retry = FakeWinCtl([
        {"status": 409, "body": {"code": "setup_running", "refusal_code": "setup_running"}},
        {"status": 409, "body": {"code": "setup_running"}},
        {"status": 202, "body": {"operation_id": "op-9"}},
    ])
    ans_ok, retries_ok = H.post_hosting_op(ctl_retry, "/api/windows-hosting/authorize-key", {"key": "ssh-ed25519 A"},
                                           settle_sec=5.0)
    ctl_other_409 = FakeWinCtl([
        {"status": 409, "body": {"code": "receipt_invalid"}},
        {"status": 202, "body": {"operation_id": "never-reached"}},
    ])
    ans_other, retries_other = H.post_hosting_op(ctl_other_409, "/api/windows-hosting/undo", {}, settle_sec=5.0)
    check("B3 post_hosting_op retries transient 409 setup_running only",
          ans_ok["status"] == 202 and retries_ok == 2 and ctl_retry.calls == 3
          and ans_other["status"] == 409 and retries_other == 0 and ctl_other_409.calls == 1,
          {"retries_ok": retries_ok, "other_calls": ctl_other_409.calls})

    # B4: Elevation blocked -> NOT PROVEN; fallback file present -> b0_hosting_setup is NOT-PROVEN (never PASS)
    blocked = copy.deepcopy(base)
    blocked["setup_op"] = {"final": {"id": "op-1", "state": "failed", "outcome": "policy_blocked",
                                     "error": "ShellExecuteEx denied"}}
    probs_blocked = H.judge_setup(blocked, reach=lambda _r: [])
    only_blocked = all(p.startswith(C.NOT_PROVEN) for p in probs_blocked) and bool(probs_blocked)

    class DummySide:
        def __init__(self, name: str) -> None:
            self.name = name

        def info(self) -> dict:
            return {"calls": 0, "phase": "running", "server_pid": 100, "data_dir": r"C:\wroot\data"}

        def calls_since(self, _n: int) -> dict:
            return {"count": 0, "tools": [], "texts": [], "recent": []}

        def api(self, *_a: object, **_k: object) -> dict:
            return {"tasks": [], "places": []}

    fb_dir = tmp / "b0-fallback"
    fb_dir.mkdir()
    (fb_dir / "reach-after-fallback.json").write_text(json.dumps({"fallback": True, "reach": good_reach(),
                                                                  "problems": []}), encoding="utf-8")
    host_run = H.HostRun(DummySide("windows"), DummySide("linux"), fb_dir, copy.deepcopy(base), "a", r"D:\repo")
    host_run.channel_up = lambda: True
    host_run.scenario("b0_hosting_setup", host_run.b0_hosting_setup, needs_link=False)
    b0_status = host_run.report["scenarios"]["b0_hosting_setup"]["status"]
    check("B4 Elevation blocked -> NOT PROVEN, and fallback forces b0_hosting_setup -> NOT-PROVEN",
          only_blocked and b0_status == "NOT-PROVEN",
          {"blocked": probs_blocked, "b0_with_fallback": b0_status})

    # B5: Bad reach / setup facts -> FAIL
    bad_cases: dict[str, list[str]] = {}
    for label, mutate in (
        ("wrong_fingerprint", lambda r: r["reach"]["host_key"].update(fingerprint="SHA256:wrong")),
        ("posix_banner", lambda r: r["reach"]["banner"].update(banner="SSH-2.0-OpenSSH_9.6p1 Ubuntu")),
        ("wrong_user", lambda r: r["reach"].update(ssh_run={"rc": 0, "stdout": r"QUALREACH other C:\Users\runneradmin\AppData\Local"})),
        ("wrong_appdata", lambda r: r["reach"].update(ssh_run={"rc": 0, "stdout": r"QUALREACH runneradmin C:\Other"})),
        ("missing_item", lambda r: r["status_after"]["body"].update(items=[{"id": "hosting_on", "state": "missing"}])),
        ("fake_cli_env", lambda r: r["shim"].update(fake_host_cli_env="1")),
    ):
        cand = copy.deepcopy(base)
        mutate(cand)
        probs = H.judge_setup(cand)
        bad_cases[label] = probs
    check("B5 judge_setup rejects wrong fingerprint, POSIX banner, wrong user/LOCALAPPDATA, missing item, FAKE_HOST_CLI",
          all(bool(probs) and not all(p.startswith(C.NOT_PROVEN) for p in probs) for probs in bad_cases.values()),
          {k: v[0] for k, v in bad_cases.items() if v})


def part_c_scenario_judges() -> None:
    # C1: judge_intro & judge_cli
    intro = {
        "link_id": LINK_ID,
        "codes": {"linux": "482910", "windows_read_over_ssh": "482910", "windows_place": "482910"},
        "confirm": {"code_check": "confirmed", "state": "active"},
        "windows_confirmed": True,
        "return_path": good_card("0000000000a1"),
        "door": {"status": 200, "body": {"transport": "win_tls", "door_port": 51234, "door_cert_sha256": CERT_WIN}},
        "windows_identity": {"cert_sha256": CERT_WIN},
        "linux_identity": {"cert_sha256": CERT_LIN},
        "linux_row": {"row": {"invite_version": 3, "channel_role": "opener", "remote_shell": "cmd",
                              "peer_door_cert_sha256": CERT_WIN, "remote_door_port": 51234,
                              "channel_session": "0000000000a1"}},
        "windows_row": {"row": {"channel_return_port": 52345, "channel_return_verified_at": "2026-12-09T12:00:00Z",
                                "channel_session": "0000000000a1", "peer_door_cert_sha256": CERT_LIN}},
        "masters": [{"pid": 4100, "created": "12345"}],
        "shim": good_shim(),
        "cli": {"from": 0, "to": 300, "lines": [
            "QUAL-CLI link invite --remote --may-start --json",
            f"QUAL-CLI link show {LINK_ID} --json",
            f"QUAL-CLI link confirm {LINK_ID} --json",
        ]},
    }
    bad_code = copy.deepcopy(intro)
    bad_code["codes"]["windows_place"] = "999999"
    bad_cli = copy.deepcopy(intro)
    bad_cli["cli"]["lines"] = [f"QUAL-CLI link show {LINK_ID} --json"]
    bad_ret = copy.deepcopy(intro)
    bad_ret["windows_row"]["row"]["channel_return_verified_at"] = ""
    bad_masters = copy.deepcopy(intro)
    bad_masters["masters"] = []
    check("C1 judge_intro & judge_cli PASS and reject mismatched codes, missing CLI call, unverified return, 0 masters",
          H.judge_intro(intro, "cmd") == []
          and bool(H.judge_intro(bad_code, "cmd"))
          and bool(H.judge_intro(bad_cli, "cmd"))
          and bool(H.judge_intro(bad_ret, "cmd"))
          and bool(H.judge_intro(bad_masters, "cmd")),
          {"bad_cli": H.judge_intro(bad_cli, "cmd")})

    # C2: judge_isolation
    probes = {
        "linux->windows /api/state": {"connected": True, "handshake": True, "pin_ok": True, "sent": True,
                                      "status_line": "HTTP/1.1 403 Forbidden"},
        "windows->linux /ws": {"connected": True, "handshake": True, "pin_ok": True, "sent": True,
                               "status_line": "HTTP/1.1 403 Forbidden"},
    }
    bad_200 = copy.deepcopy(probes)
    bad_200["linux->windows /api/state"]["status_line"] = "HTTP/1.1 200 OK"
    bad_unpinned = copy.deepcopy(probes)
    bad_unpinned["windows->linux /ws"]["pin_ok"] = False
    check("C2 judge_isolation PASS on pinned 4xx and FAIL on 200/unpinned/empty",
          H.judge_isolation(probes) == []
          and bool(H.judge_isolation(bad_200))
          and bool(H.judge_isolation(bad_unpinned))
          and bool(H.judge_isolation({})),
          {"bad_200": H.judge_isolation(bad_200)})

    # C3: judge_drop
    t0 = 1000.0
    drop = {
        "killed_side": "opener",
        "killed": [{"pid": 4100, "created": "100", "kill_rc": 0}],
        "killed_at": t0,
        "killed_gone_at": t0 + 1.0,
        "card_before_drop": good_card("0000000000a1"),
        "new_session": good_card("0000000000a2"),
        "new_session_at": t0 + 5.0,
        "masters_after": [{"pid": 4200, "created": "200"}],
        "sender_status": "completed",
        "sender_final": "B6-FINAL: B6-RESULT done",
        **good_result_facts("B6-RESULT", RUN_A),
        "receiver_tasks": [{"id": "t-1"}],
        "accepted": {"task_rows": [{"task_id": "t-1", "letter_id": RUN_A}],
                     "letter_rows": [{"task_id": "t-1", "letter_id": RUN_A}]},
        "exchange": good_exchange("B6X", t0 + 5.0),
    }
    drop_same_sess = copy.deepcopy(drop)
    drop_same_sess["new_session"] = good_card("0000000000a1")
    drop_unconfirmed = copy.deepcopy(drop)
    drop_unconfirmed["killed_gone_at"] = None
    drop_dup_accept = copy.deepcopy(drop)
    drop_dup_accept["accepted"]["letter_rows"].append({"task_id": "t-1", "letter_id": RUN_A})
    check("C3 judge_drop PASS and FAIL on unchanged session, unconfirmed process exit, duplicate acceptance",
          H.judge_drop(drop, "b6", "B6") == []
          and bool(H.judge_drop(drop_same_sess, "b6", "B6"))
          and bool(H.judge_drop(drop_unconfirmed, "b6", "B6"))
          and bool(H.judge_drop(drop_dup_accept, "b6", "B6")),
          {"dup": H.judge_drop(drop_dup_accept, "b6", "B6")})

    # C4: judge_second_account & judge_squat
    sec = {
        "door_port": 51234,
        "read": {"user": "oq1", "mode": "read",
                 r"C:\data\state\peer_links.json": {"ok": False, "winerror": 5},
                 r"C:\data\state\peer_tls\door.pem": {"ok": False, "winerror": 5}},
        "bind_door": {"binds": {"plain": "refused 10048", "reuse": "refused 10013",
                                "wild": "BOUND", "wild_reuse": "BOUND"}},
        "door_requests": {"requests": {"host_ip": "connect refused 10061"}},
        "return_requests": {"requests": {"host_ip": "closed"}},
        "door_tls": {"status": {"/api/state": "HTTP/1.1 403 Forbidden"}},
        "return_tls": {"status": {"/api/state": "HTTP/1.1 403 Forbidden"}},
        "door_wildcard_bindable": True,
        "door_wildcard": {"sends": ["B8D-0: msg-1"], "squatter": {"bound": "0.0.0.0", "connections": 0, "bytes": 0}},
        "return_squat": {"sends": ["B8R-0: msg-2"],
                         "squatter": {"bound": "127.0.0.1 reuse=True", "connections": 1, "app_bytes": 0, "non_tls": 0}},
    }
    sec_leaked = copy.deepcopy(sec)
    sec_leaked["read"][r"C:\data\state\peer_tls\door.pem"] = {"ok": True, "bytes": 400}
    sec_app_bytes = copy.deepcopy(sec)
    sec_app_bytes["return_squat"]["squatter"]["app_bytes"] = 42
    squat_np = H.judge_squat("return port", {"sends": ["refused"], "squatter": {
        "bound": "127.0.0.1", "connections": 0, "app_bytes": 0, "non_tls": 0}}, tls=True)
    check("C4 judge_second_account & judge_squat PASS, FAIL on secret read/app bytes, NOT PROVEN when nothing crossed",
          H.judge_second_account(sec) == []
          and bool(H.judge_second_account(sec_leaked))
          and bool(H.judge_second_account(sec_app_bytes))
          and len(squat_np) == 1 and squat_np[0].startswith(C.NOT_PROVEN),
          {"squat_np": squat_np})

    # C5: judge_impostor
    imp = {
        "door_port": 51234,
        "pin": CERT_WIN,
        "impostor": {"bound": True, "cert_sha256": CERT_IMP, "connections": 2, "non_tls_connections": 0,
                     "app_bytes": 0},
        "mismatch_named": True,
        "stop": {"stopped": True, "leftovers": []},
        "door_port_after": 51999,
        "cert_after": CERT_WIN,
        "returned_by_itself": True,
        "owner_actions": [],
        "cli_after": {"lines": ["QUAL-CLI link door --json"]},
        "linux_row_after": {"row": {"remote_door_port": 51999}},
        "follow": {"moves": [{"port": 51999, "line": f"peer-ssh {LINK16}: the host's letters door moved to port 51999"}]},
        "card_after": good_card("0000000000a3"),
        "up_at": t0 + 20.0,
        "exchange": good_exchange("B9X", t0 + 20.0),
    }
    imp_app = copy.deepcopy(imp)
    imp_app["impostor"]["app_bytes"] = 12
    imp_same_port = copy.deepcopy(imp)
    imp_same_port["door_port_after"] = 51234
    imp_same_port["linux_row_after"]["row"]["remote_door_port"] = 51234
    imp_same_port["follow"]["moves"] = [{"port": 51234, "line": "..."}]
    imp_needed_owner = copy.deepcopy(imp)
    imp_needed_owner["returned_by_itself"] = False
    check("C5 judge_impostor PASS, FAIL on app_bytes/owner Reconnect, NOT PROVEN on same door port",
          H.judge_impostor(imp) == []
          and bool(H.judge_impostor(imp_app))
          and all(p.startswith(C.NOT_PROVEN) for p in H.judge_impostor(imp_same_port))
          and bool(H.judge_impostor(imp_needed_owner)),
          {"same_port": H.judge_impostor(imp_same_port)})

    # C6: judge_moved & judge_host_flight
    bound = 195.0
    restart_rec = {
        "label": "R1",
        "kind": "server",
        "stop": {"stopped": True, "leftovers": []},
        "start_async": {"started": True},
        "t_stop": t0,
        "door_listen_at": t0 + 4.0,
        "door_seen_at": t0 + 6.0,
        "linux_up_at": t0 + 12.0,
        "owner_actions": [],
        "channel_back": {"at": t0 + 14.0, "source": "card_renewed"},
        "exchange": good_exchange("MOVEX", t0 + 6.0),
        "card_after": good_card("0000000000a4"),
        "door_port_before": 51234,
        "door_port_after": 52111,
        "cert_before": CERT_WIN,
        "cert_after": CERT_WIN,
        "cli_after": {"lines": ["QUAL-CLI link door --json"]},
        "linux_row_after": {"row": {"remote_door_port": 52111}},
        "follow": {"moves": [{"port": 52111, "line": "moved"}]},
    }
    moved = {
        "work": {
            "sender_status": "completed",
            "final_tag": "B20-FINAL",
            "marker": "B20-RESULT",
            "sender_final": "B20-FINAL: B20-RESULT ok",
            **good_result_facts("B20-RESULT", RUN_A),
            "receiver_tasks": [{"id": "t-b20"}],
            "accepted": {"task_rows": [{"task_id": "t-b20", "letter_id": RUN_A}],
                         "letter_rows": [{"task_id": "t-b20", "letter_id": RUN_A}]},
        },
        "quit": {"graceful": True},
        "restart": restart_rec,
        "after": {"task_rows": 1, "letter_rows": 1, "delivered": 1},
    }
    moved_redelivered = copy.deepcopy(moved)
    moved_redelivered["after"]["delivered"] = 2

    def flight_item(label: str, direction: str, run_id: str) -> dict:
        tag = f"B19{label}"
        r = copy.deepcopy(restart_rec)
        r["label"] = label
        r["exchange"] = good_exchange(f"{tag}X", t0 + 6.0)
        return {
            "label": label,
            "direction": direction,
            "restarts": [r],
            "work": {
                "letter_tag": f"[{tag}-LETTER]",
                "final_tag": f"{tag}-FINAL",
                "marker": f"{tag}-RESULT",
                "gate_at_stop": {"hold": {"arrived": True, "released": False, "tag": f"[{tag}-LETTER]"}},
                "sender_status_at_stop": "running",
                "gate_after": {"hold": {"timed_out": False}},
                "receiver_tasks_before": [{"id": f"task-{label}"}],
                "receiver_tasks_after": [{"id": f"task-{label}"}],
                "sender_status": "completed",
                "sender_final": f"{tag}-FINAL: {tag}-RESULT ok",
                **good_result_facts(f"{tag}-RESULT", run_id),
                "accepted": {"task_rows": [{"task_id": f"task-{label}", "letter_id": run_id}],
                             "letter_rows": [{"task_id": f"task-{label}", "letter_id": run_id}]},
                "delivered": 1,
                "delivery_ids": [f"call-{label}"],
                "runs": [run_id],
                "saved": {"foreign_holds": []},
                "resumed": [{"task_id": f"task-{label}", "hold_reason": "saved_work_hold", "status": 200,
                             "body": {"ok": True},
                             "released": [{"task_id": f"task-{label}", "hold_reason": "saved_work_hold"}]}],
            },
        }

    perm_side = {"place_state": "active", "peer": {"mine": True, "may_start": True},
                 "remote_may_start": True, "code_check": "confirmed", "revoked_at": "", "remote_unknown_at": ""}
    perm_val = {"windows": copy.deepcopy(perm_side), "linux": copy.deepcopy(perm_side)}
    flight = {
        "side_names": ["windows", "linux"],
        "items": [flight_item("R1", "linux_to_windows", RUN_A), flight_item("R2", "windows_to_linux", RUN_B)],
        "permissions": [{"when": "before", "value": copy.deepcopy(perm_val)},
                        {"when": "after R2", "value": copy.deepcopy(perm_val)}],
    }
    flight_one_dir = copy.deepcopy(flight)
    flight_one_dir["items"] = [flight["items"][0]]
    check("C6 judge_moved & judge_host_flight PASS and reject duplicate delivery / missing direction",
          H.judge_moved(moved, bound) == []
          and bool(H.judge_moved(moved_redelivered, bound))
          and H.judge_host_flight(flight, bound) == []
          and bool(H.judge_host_flight(flight_one_dir, bound)),
          {"moved": H.judge_moved(moved, bound), "flight": H.judge_host_flight(flight, bound)})

    # C7: Forward refusal, shell refusal, panic hold, host revoke, opener stops, guest restart
    fwd = {
        "setting_in_force": True,
        "killed": [{"pid": 4100, "kill_rc": 0}],
        "named_at": t0 + 10.0,
        "named_on": ["host"],
        "renewed_under_setting": None,
        "host_row_before": {"channel_session": "s1", "channel_return_port": 50000, "channel_return_verified_at": "t1"},
        "host_row_after": {"channel_session": "s1", "channel_return_port": 50000, "channel_return_verified_at": "t1"},
        "restored": True,
    }
    fwd_promoted = copy.deepcopy(fwd)
    fwd_promoted["host_row_after"]["channel_return_port"] = 50001

    shell_ev = {
        "connect": {"status": 422, "body": {"refusal_code": H.SHELL_UNSUPPORTED}},
        "default_shell_set": True,
        "places_before": {"windows": [LINK_ID], "linux": [LINK_ID]},
        "places_after": {"windows": [LINK_ID], "linux": [LINK_ID]},
    }
    shell_200 = copy.deepcopy(shell_ev)
    shell_200["connect"] = {"status": 200, "body": {}}

    rev_ev = {
        "revoke": {"status": 200},
        "windows_row": {"row": {"revoked_at": "2026-12-09T12:30:00Z"}},
        "note": "B17-NOTE: refused link_unknown",
        "host_tasks_before": [],
        "host_tasks_after": [],
        "masters_after": [],
    }
    rev_master_left = copy.deepcopy(rev_ev)
    rev_master_left["masters_after"] = [{"pid": 4100}]

    panic_ev = {
        "card_before": good_card("0000000000a1"),
        "panic_exit": {"exited": True, "rc": 99},
        "refusal": "B16-REFUSED: panic_hold",
        "host_tasks_before": [],
        "host_tasks_after": [],
        "revoke_ev": copy.deepcopy(rev_ev),
    }

    obs = {"view_a": good_card("0000000000a1"), "view_b": good_card("0000000000a1"),
           "owned": [{"pid": 4100, "created": "100"}], "read_at": t0}
    ended = {"read_at": t0 + 2.0, "owned_left": [], "observed_left": []}
    opener_stops = {
        "before_quit": obs,
        "quit": {"graceful": True},
        "after_quit": ended,
        "up_after_quit": good_card("0000000000a2"),
        "before_panic": {"view_a": good_card("0000000000a2"), "view_b": good_card("0000000000a2"),
                         "owned": [{"pid": 4200, "created": "200"}], "read_at": t0 + 10.0},
        "panic_exit": {"exited": True, "rc": 99},
        "after_panic": ended,
        "after_panic_restart": ended,
        "revoke": {"status": 200},
        "linux_row": {"row": {"revoked_at": "2026-12-09T12:40:00Z"}},
        "after_revoke": ended,
    }
    opener_incomplete = {"before_quit": obs, "quit": {"graceful": True}, "after_quit": ended,
                         "up_after_quit": good_card("0000000000a2")}

    guest_ev = {
        "unit": {"rc": 0, "stdout": "QUAL-B12-UNIT-RC=0\n"},
        "side_pid_before": 900,
        "side_pid_after": 950,
        "owner_actions": [],
        "card_before": good_card("0000000000a1"),
        "card_after": good_card("0000000000a2"),
        "up_at": t0 + 10.0,
        "exchange": good_exchange("B12X", t0 + 10.0),
    }
    guest_same_pid = copy.deepcopy(guest_ev)
    guest_same_pid["side_pid_after"] = 900

    check("C7 Remaining Suite B scenario judges PASS on clean records and FAIL on negative mutations",
          H.judge_forward_refusal(fwd, H.GATEWAY_EXPOSED) == []
          and bool(H.judge_forward_refusal(fwd_promoted, H.GATEWAY_EXPOSED))
          and H.judge_shell_refused(shell_ev) == []
          and bool(H.judge_shell_refused(shell_200))
          and H.judge_host_revoke(rev_ev) == []
          and bool(H.judge_host_revoke(rev_master_left))
          and H.judge_panic_hold(panic_ev) == []
          and H.judge_opener_stops(opener_stops) == []
          and bool(H.judge_opener_stops(opener_incomplete))
          and H.judge_guest_restart(guest_ev, 960.0) == []
          and bool(H.judge_guest_restart(guest_same_pid, 960.0)),
          "all 6 remaining pure judges verified")

    # C8: verdict and exit_code fail-closed semantics
    req = ["b0_hosting_setup", "b1_intro", "b2_work_both_ways"]
    v_pass = H.verdict({k: "PASS" for k in req}, req, req, [])
    v_np = H.verdict({"b0_hosting_setup": "NOT-PROVEN", "b1_intro": "PASS", "b2_work_both_ways": "PASS"}, req, req, [])
    v_partial = H.verdict({"b0_hosting_setup": "PASS", "b1_intro": "PASS"}, req[:2], req, [])
    v_not_run = H.verdict({}, [], req, [])
    v_unknown = H.verdict({k: "PASS" for k in req}, req, req, ["bogus_scenario"])
    v_missing = H.verdict({"b0_hosting_setup": "PASS"}, req, req, [])
    check("C8 verdict() and exit_code() fail closed on NOT-PROVEN, PARTIAL-PASS, NOT-RUN, unknown, and missing",
          (v_pass, H.exit_code(v_pass)) == ("PASS", 0)
          and (v_np, H.exit_code(v_np)) == ("NOT-PROVEN", 1)
          and (v_partial, H.exit_code(v_partial)) == ("PARTIAL-PASS", 2)
          and (v_not_run, H.exit_code(v_not_run)) == ("NOT-RUN", 2)
          and (v_unknown, H.exit_code(v_unknown)) == ("FAIL", 1)
          and (v_missing, H.exit_code(v_missing)) == ("FAIL", 1),
          {"pass": v_pass, "np": v_np, "partial": v_partial, "not_run": v_not_run,
           "unknown": v_unknown, "missing": v_missing})


def part_d_workflow() -> None:
    wf_path = QUAL / "windows-peer-qual.yml"
    text = wf_path.read_text(encoding="utf-8")

    # Parse top-level jobs, their key headers, and raw block text without requiring external PyYAML (uses yaml too if installed).
    job_timeouts: dict[str, int] = {}
    job_runs_on: dict[str, str] = {}
    job_if: dict[str, str] = {}
    job_needs: dict[str, list[str]] = {}
    job_blocks: dict[str, list[str]] = {}
    current_job: str | None = None
    in_jobs = False
    for line in text.splitlines():
        if line.startswith("jobs:"):
            in_jobs = True
            continue
        if in_jobs and re.match(r"^[A-Za-z0-9_-]+:", line):
            in_jobs = False
            current_job = None
        if not in_jobs:
            continue
        m_job = re.match(r"^  ([a-z0-9_-]+):\s*$", line)
        if m_job:
            current_job = m_job.group(1)
            job_blocks[current_job] = []
            continue
        if not current_job:
            continue
        job_blocks[current_job].append(line)
        m_to = re.match(r"^    timeout-minutes:\s*(\d+)\s*$", line)
        if m_to and current_job not in job_timeouts:
            job_timeouts[current_job] = int(m_to.group(1))
        m_ro = re.match(r"^    runs-on:\s*([^\s#]+)\s*$", line)
        if m_ro and current_job not in job_runs_on:
            job_runs_on[current_job] = m_ro.group(1).strip("'\"")
        m_if = re.match(r"^    if:\s*(.+?)\s*$", line)
        if m_if and current_job not in job_if:
            job_if[current_job] = m_if.group(1)
        m_needs = re.match(r"^    needs:\s*(.+?)\s*$", line)
        if m_needs and current_job not in job_needs:
            raw_needs = m_needs.group(1).strip()
            if raw_needs.startswith("[") and raw_needs.endswith("]"):
                job_needs[current_job] = [x.strip().strip("'\"") for x in raw_needs[1:-1].split(",") if x.strip()]
            else:
                job_needs[current_job] = [raw_needs.strip("'\"")]

    yaml_ok = True
    parsed_jobs: dict = {}
    try:
        import yaml  # type: ignore[import-not-found]
    except ImportError:
        pass
    else:
        parsed = yaml.safe_load(text)
        parsed_jobs = (parsed.get("jobs") or {}) if isinstance(parsed, dict) else {}
        yaml_ok = isinstance(parsed, dict) and set(parsed_jobs) == set(job_timeouts)

    expected_new = (
        "qual-host-a",
        "qual-host-b",
        "native-windows-pytest",
        "wp6-hosting-mutate-2025",
        "wp6-hosting-mutate-2022",
        "wp6-hosting-union",
    )
    new_under_120 = all(job in job_timeouts and 0 < job_timeouts[job] <= 120 for job in expected_new)
    suite_a_intact = (
        job_timeouts.get("guest-image") == 75
        and job_timeouts.get("qual") == 360
        and "harness\\qual\\coordinator.py" in text
        and "name: windows-peer-qual\n" in text
    )
    wiring_tokens = (
        "hostqual.py setup",
        "hostqual.py reach",
        "hostqual.py scenarios --part a",
        "hostqual.py scenarios --part b",
        "junit_judge.py --suite native",
        "junit_judge.py --suite wp6-mutate-2025",
        "junit_judge.py --suite wp6-mutate-2022",
        "junit_judge.py --suite wp6-mutate-full --require-files 2",
        "OUROBOROS_REQUIRE_REAL_SSHD: '1'",
        "OUROBOROS_WINDOWS_SSH_ALIAS: 'qualself'",
        "OURO_WIN_HOSTING_MUTATE: '1'",
        "name: windows-peer-qual-host-a",
        "name: windows-peer-qual-host-b",
        "name: windows-peer-qual-native",
        "name: windows-peer-qual-wp6-2025",
        "name: windows-peer-qual-wp6-2022",
        "name: windows-peer-qual-wp6-union",
    )
    missing_tokens = [tok for tok in wiring_tokens if tok not in text]
    check("D1 Workflow YAML valid, Suite A unchanged, all 6 new WP7 jobs <= 120 min and strictly judged",
          yaml_ok and suite_a_intact and new_under_120 and not missing_tokens,
          {"timeouts": job_timeouts, "missing_tokens": missing_tokens})

    # D2: Specific invariants for wp6-hosting-mutate-2022 and wp6-hosting-union
    block_2025 = "\n".join(job_blocks.get("wp6-hosting-mutate-2025", []))
    block_2022 = "\n".join(job_blocks.get("wp6-hosting-mutate-2022", []))
    block_union = "\n".join(job_blocks.get("wp6-hosting-union", []))
    wp6_test_files = (
        r"tests\test_win_hosting_readiness.py",
        r"tests\test_win_hosting_keys.py",
        r"tests\test_win_hosting_script.py",
        r"tests\test_win_hosting_api.py",
        r"tests\test_win_hosting_windows.py",
    )
    leg_2022_ok = (
        job_runs_on.get("wp6-hosting-mutate-2022") == "windows-2022"
        and 0 < job_timeouts.get("wp6-hosting-mutate-2022", 999) <= 60
        and job_needs.get("wp6-hosting-mutate-2022") == ["guest-image"]
        and "OURO_WIN_HOSTING_MUTATE: '1'" in block_2022
        and "*S-1-5-32-545:(OI)(CI)RX" in block_2022
        and " -n " not in block_2022
        and all(tf in block_2025 and tf in block_2022 for tf in wp6_test_files)
        and "--junitxml=..\\qual-out-wp6-2022\\wp6-mutate-2022.xml" in block_2022
        and "name: windows-peer-qual-wp6-2022" in block_2022
    )
    union_ok = (
        set(job_needs.get("wp6-hosting-union", [])) == {"wp6-hosting-mutate-2025", "wp6-hosting-mutate-2022"}
        and job_if.get("wp6-hosting-union") == "always()"
        and 0 < job_timeouts.get("wp6-hosting-union", 999) <= 60
        and "name: windows-peer-qual-wp6-2025" in block_union
        and "name: windows-peer-qual-wp6-2022" in block_union
        and "junit_judge.py --suite wp6-mutate-full --require-files 2" in block_union
        and "wp6-legs/2025/wp6-mutate-2025.xml" in block_union
        and "wp6-legs/2022/wp6-mutate-2022.xml" in block_union
        and "name: windows-peer-qual-wp6-union" in block_union
    )
    if parsed_jobs:
        j22 = parsed_jobs.get("wp6-hosting-mutate-2022") or {}
        ju = parsed_jobs.get("wp6-hosting-union") or {}
        leg_2022_ok = leg_2022_ok and j22.get("runs-on") == "windows-2022" and int(j22.get("timeout-minutes", 999)) <= 60
        ju_needs = ju.get("needs") or []
        if isinstance(ju_needs, str):
            ju_needs = [ju_needs]
        union_ok = union_ok and set(ju_needs) == {"wp6-hosting-mutate-2025", "wp6-hosting-mutate-2022"} and ju.get("if") == "always()"
    check("D2 wp6-hosting-mutate-2022 (windows-2022, <=60m, serial, same 5 files) & wp6-hosting-union (needs both, if: always(), union judge)",
          leg_2022_ok and union_ok,
          {"2022_runs_on": job_runs_on.get("wp6-hosting-mutate-2022"),
           "2022_timeout": job_timeouts.get("wp6-hosting-mutate-2022"),
           "union_needs": job_needs.get("wp6-hosting-union"),
           "union_if": job_if.get("wp6-hosting-union")})


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="wp7-sim-") as tmp_str:
        tmp = pathlib.Path(tmp_str)
        part_a_junit(tmp)
        part_b_setup_and_api(tmp)
        part_c_scenario_judges()
        part_d_workflow()
    passed = sum(1 for r in results if r)
    total = len(results)
    print(f"\nSummary: {passed}/{total} checks passed.", flush=True)
    return 0 if passed == total and total > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
