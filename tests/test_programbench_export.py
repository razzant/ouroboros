"""An exported tree contains only the selected answers that exist in its source now."""

import json
import shutil
import sys

import pytest

from devtools.benchmarks.programbench import export_programbench_submissions as exporter


def test_overwrite_never_moves_a_nested_solve_before_its_first_ledger_row(tmp_path):
    source, dest = tmp_path / "source", tmp_path / "dest"
    (source / "a").mkdir(parents=True)
    (source / "a/submission.tar.gz").write_bytes(b"answer")
    checkpoint = dest / "group/subgroup/b/ouroboros_task_checkpoint.json"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b'{"task_id":"prior"}')

    with pytest.raises(ValueError, match="solve run"):
        exporter.export_submissions(source_run=source, dest_run=dest, instance_ids=["a"], overwrite=True)
    assert checkpoint.read_bytes() == b'{"task_id":"prior"}'
    assert set(tmp_path.iterdir()) == {source, dest}


def test_cli_overwrite_keeps_the_old_tree_outside_the_new_evaluation(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_BENCH_RUNS_ROOT", str(tmp_path))
    base = tmp_path / "programbench"
    source, dest = base / "source", base / "target"
    for name in "abc":
        (source / name).mkdir(parents=True)
        (source / name / "submission.tar.gz").write_bytes(name.encode())

    def launch(ids, *flags):
        monkeypatch.setattr(sys, "argv", ["export", "--source-run-id", "source", "--dest-run-id", "target",
                                         "--instance-ids", ids, *flags])
        return exporter.main()

    assert launch("a,b,c") == 0
    (dest / "a/score.json").write_text('{"score":1}')
    (dest / "overview.json").write_text("{}")
    before = {p.relative_to(dest): p.read_bytes() for p in dest.rglob("*") if p.is_file()}
    (source / "a/submission.tar.gz").write_bytes(b"new")
    (source / "b/submission.tar.gz").unlink()
    assert launch("a,b", "--overwrite") == 0
    assert {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()} == {
        "a/submission.tar.gz", "instance_order.json", "export_manifest.json"}
    assert (dest / "a/submission.tar.gz").read_bytes() == b"new"
    report = json.loads((dest / "export_manifest.json").read_text())
    assert report["missing_ids"] == ["b"] and report["copied_ids"] == ["a"] and report["skipped_existing"] == 0
    assert json.loads((dest / "instance_order.json").read_text())["instance_ids"] == ["a", "b"]
    [archive] = [p for p in base.iterdir() if p not in (source, dest)]
    assert all((archive / rel).read_bytes() == content for rel, content in before.items())


def test_export_refuses_existing_results_and_preserves_them_if_copy_fails(tmp_path, monkeypatch):
    source, dest = tmp_path / "source", tmp_path / "dest"
    for folder in (source, dest):
        (folder / "a").mkdir(parents=True)
        (folder / "a/submission.tar.gz").write_bytes(folder.name.encode())
    with pytest.raises(ValueError, match="overwrite"):
        exporter.export_submissions(source_run=source, dest_run=dest, instance_ids=["a"], overwrite=False)

    def interrupted(*_args, **_kwargs):
        raise OSError("copy interrupted")

    monkeypatch.setattr(shutil, "copyfile", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        exporter.export_submissions(source_run=source, dest_run=dest, instance_ids=["a"], overwrite=True)
    assert (dest / "a/submission.tar.gz").read_bytes() == b"dest"


@pytest.mark.parametrize("target", ["run", "run/inside", ".", "alias"])
def test_export_never_moves_or_writes_inside_its_source(tmp_path, target):
    source, dest = tmp_path / "run", tmp_path / target
    (source / "a").mkdir(parents=True)
    submission = source / "a/submission.tar.gz"
    submission.write_bytes(b"answer")
    if target == "alias":
        try:
            dest.symlink_to(source, target_is_directory=True)
        except OSError:
            pytest.skip("directory symlinks not available")
    with pytest.raises(ValueError):
        exporter.export_submissions(source_run=source, dest_run=dest, instance_ids=["a"], overwrite=True)
    assert submission.read_bytes() == b"answer" and not (source / "inside").exists()
