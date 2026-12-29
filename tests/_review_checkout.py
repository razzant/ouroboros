"""A frozen folder and the edits and named evidence a reviewer leaves in its private copy."""
from __future__ import annotations

from pathlib import Path

from ouroboros import review_checking as rc

TASK = "task-lifecycle"
EDIT = b"# reviewer reproduction\n"
LOG = b"pytest output\n"
LATER = 400 * 86400  # past any retention period


def _work(area: Path) -> None:
    (area / "check.py").write_bytes(EDIT)
    (area / rc.EVIDENCE_DIRNAME).mkdir(exist_ok=True)
    (area / rc.EVIDENCE_DIRNAME / "out.log").write_bytes(LOG)


def directory_source(folder: Path, data_root: Path) -> dict:
    """A retained folder view: what a writable skill seat copies (an ordinary folder is read in place)."""
    return {"kind": "directory", "root": str(folder), "view": str(rc._retained_view(folder, data_root))}


def _frozen(tmp_path: Path):
    root, subject = tmp_path / "data", tmp_path / "subject"
    subject.mkdir()
    (subject / "check.py").write_bytes(b"# candidate\n")
    return root, directory_source(subject, root)


def _seat(root: Path, source, operation: str, task: str = TASK) -> Path:
    area = Path(rc.prepare_seat_area(root, task, operation, source))
    _work(area)
    return area


def _boom(*_args, **_kwargs):
    raise OSError(5, "Input/output error")
