"""Inert recorded answers shared by the SWE-bench Pro tests."""

from devtools.benchmarks.swe_bench_pro import run_records as records


def record_capture(folder, iid, patch):
    folder.begin(iid, "synthetic-base")
    dest = records.task_folder(folder.path, iid)
    (dest / "patch.diff").write_bytes(patch.encode())
    records.write_json(dest / records.CAPTURE,
                       {"attempt_id": records.attempt_id(dest), **records.patch_digest(patch)})
    return dest


def record_answer(folder, iid, patch, *, provider_failure="", api_errors=0):
    record_capture(folder, iid, patch)
    folder.finish(iid, {"n_events": 2, "api_errors": api_errors, "task": {"provider_failure": provider_failure}})
