"""Read the candidate run and its negative control for #4923 part B (scripts/run_tests.py --evidence-dir results).

    python qual_read_runs.py <folder holding candidate/focused/results.json and prior-run/focused/results.json>

Candidate: exactly CANDIDATE_TESTS tests collected and selected, each with a passed call and no other phase failed;
a skip is no qualification. Negative control: the same tree with its four repair files at the first part-B
candidate's blobs (our change before its review and correction; neither the contributor's PR #4923 nor the base).
Each new test reaches its call and fails there on an AssertionError, never on an import, a name, a signature or an
OS error, which is also what shows the control ran those files; the junction test the first candidate already
passed passes again. Prints one JSON summary; exits 1 on any deviation, which is a finding to read, not a reason to
rerun.
"""
import json
import pathlib
import sys

CANDIDATE_TESTS = 49  # the 22 targets of the workflow's candidate step
NEW = [
    "tests/test_delegated_verification_scratch.py::test_a_reparse_point_naming_nothing_else_is_the_file_it_is[0]",
    "tests/test_delegated_verification_scratch.py::test_a_reparse_point_naming_nothing_else_is_the_file_it_is[2147483667]",
    "tests/test_delegated_verification_scratch.py::test_a_summary_retained_while_a_junction_was_walked_never_stands_for_its_gap[root]",
    "tests/test_delegated_verification_scratch.py::test_a_summary_retained_while_a_junction_was_walked_never_stands_for_its_gap[entry]",
    "tests/test_delegate_capture_generations.py::test_a_receipt_retained_while_a_junction_was_walked_is_not_the_receipt_of_its_gap",
    "tests/test_headless_workspace_patch.py::test_a_direct_folders_evidence_junction_is_named_and_never_listed[root]",
    "tests/test_headless_workspace_patch.py::test_a_direct_folders_evidence_junction_is_named_and_never_listed[entry]",
    "tests/test_review_checking.py::test_a_junction_a_reviewer_made_is_a_link_whose_target_is_never_read[entry]",
    "tests/test_review_checking.py::test_a_junction_a_reviewer_made_is_a_link_whose_target_is_never_read[area]",
    "tests/test_cost_meter.py::test_a_stand_keeps_its_junction_a_junction_whose_target_no_copy_enters",
    "tests/test_review_checking_raw_capture.py::test_a_junction_in_place_of_a_tracked_folder_is_a_named_gap_whose_target_is_never_read[folder]",
    "tests/test_review_checking_raw_capture.py::test_a_junction_in_place_of_a_tracked_folder_is_a_named_gap_whose_target_is_never_read[gitlink]",
]
FIRST_B = [  # the first part-B candidate already passed these
    "tests/test_delegated_verification_scratch.py::test_a_junction_is_a_recorded_link_never_walked_copied_or_witnessed_through[root]",
    "tests/test_delegated_verification_scratch.py::test_a_junction_is_a_recorded_link_never_walked_copied_or_witnessed_through[entry]",
]


def load(folder, expected, who, deviations):
    """The run's facts and each test's phases, {nodeid: {phase: [outcome, error_type]}}; its session checked."""
    path = folder / "focused" / "results.json"
    if not path.is_file():
        deviations.append(f"{who}: no {path.name}, so the run never finished")
        return {}, {}
    data = json.loads(path.read_text(encoding="utf-8"))
    selected = data.get("selected_nodeids")
    if data.get("tests_collected") != expected or selected is None or len(selected) != expected:
        deviations.append(f"{who}: {data.get('tests_collected')} collected and "
                          f"{'none' if selected is None else len(selected)} selected, not {expected}")
    if data.get("collection_failures"):
        deviations.append(f"{who}: collection failures {data['collection_failures']}")
    phases = {}
    for report in data.get("reports", []):
        if not report.get("is_subtest"):
            phases.setdefault(report["nodeid"], {})[report["phase"]] = [report["outcome"], report.get("error_type", "")]
    return data, phases


def passed(phases):
    """A call that passed, and no phase that did not."""
    return phases.get("call", [""])[0] == "passed" and all(row[0] == "passed" for row in phases.values())


def main():
    qual, deviations = pathlib.Path(sys.argv[1]), []
    data, candidate = load(qual / "candidate", CANDIDATE_TESTS, "candidate", deviations)
    if data and data.get("session_exit_code") != 0:
        deviations.append(f"candidate: pytest exit {data.get('session_exit_code')}")
    for node in sorted(set(data.get("selected_nodeids") or []) | set(NEW + FIRST_B)):
        if not passed(candidate.get(node, {})):
            deviations.append(f"candidate {node}: {candidate.get(node) or 'never ran'}")
    summary = {"candidate": {"exit": data.get("session_exit_code"), "collected": data.get("tests_collected"),
                             "passed": sum(passed(row) for row in candidate.values())}}

    data, prior = load(qual / "prior-run", len(NEW + FIRST_B), "prior", deviations)
    if data and data.get("session_exit_code") != 1:
        deviations.append(f"prior: pytest exit {data.get('session_exit_code')}, not 1 (tests failed)")
    for node in NEW:
        for phase in ("setup", "teardown"):
            if prior.get(node, {}).get(phase, [""])[0] != "passed":
                deviations.append(f"prior {node}: {phase} {prior.get(node, {}).get(phase) or 'never ran'}")
        call = prior.get(node, {}).get("call")
        if call != ["failed", "AssertionError"]:
            deviations.append(f"prior {node}: call {call or 'never reached'}, not an AssertionError, so it does not "
                              "tell the correction apart here (or the control ran the candidate's files)")
    for node in FIRST_B:
        if not passed(prior.get(node, {})):
            deviations.append(f"prior {node}: {prior.get(node) or 'never ran'} (the first candidate's junction test)")
    summary["prior"] = {"exit": data.get("session_exit_code"), "collected": data.get("tests_collected"),
                        "calls": {node: prior.get(node, {}).get("call") for node in NEW + FIRST_B}}
    summary["deviations"] = deviations
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 1 if deviations else 0


if __name__ == "__main__":
    sys.exit(main())
