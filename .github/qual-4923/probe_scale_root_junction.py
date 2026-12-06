"""Windows only. tests/_scale_root.py ``checkout`` where os.symlink is refused with WinError 1314 (no symlink
privilege): it makes a real junction to a non-empty folder outside the copy, and retention records that junction as
a gap and copies nothing it shows. Prints one JSON summary; exits 1 on any deviation.

    python probe_scale_root_junction.py <repository checkout> <scratch folder that does not exist yet>
"""
import json
import os
import pathlib
import sys

if os.name != "nt":
    print(json.dumps({"observed": False, "reason": "not Windows"}))
    sys.exit(0)
repo, scratch = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(sys.argv[2]).resolve()
root = scratch / "root"
root.mkdir(parents=True)
os.environ["OUROBOROS_DATA_DIR"] = str(root)  # the copy's records stay in this scratch root
sys.path.insert(0, str(repo))

from ouroboros import delegate_named_evidence as named  # noqa: E402
from tests import _scale_root as scale  # noqa: E402

os.environ["OUROBOROS_SUBAGENT_WORKTREE_ROOT"] = str(scale.worktree_root(root))  # as tests/_scale_root.py's build
real_symlink, refused = os.symlink, []


def without_privilege(src, dst, *args, **kwargs):
    """os.symlink as a runner without the privilege answers, for the checkout's one symlink only."""
    if pathlib.Path(dst).name != "linked-readme":
        return real_symlink(src, dst, *args, **kwargs)
    refused.append(os.fspath(dst))
    raise OSError(0, "A required privilege is not held by the client", None, 1314)


os.symlink = without_privilege
area = pathlib.Path(scale.checkout(scale.execution_root(root), "probe")[0])
evidence, target = area / ".review-evidence", scratch / "sources" / "probe-target"
link = evidence / "linked-dir"
info = os.lstat(link)
gaps = []
kept = named.retain_named_evidence(area, scratch / "kept", gaps)
facts = {
    "python": sys.version,
    "symlink_refused": refused,
    "linked_readme": os.path.lexists(evidence / "linked-readme"),
    "reparse_tag": hex(getattr(info, "st_reparse_tag", 0)),
    "linked_stat": named._linked_stat(info),
    "is_symlink": link.is_symlink(),
    "readlink": os.readlink(link),
    "target_entries": sorted(os.listdir(target)),
    "gaps": gaps,
    "retained": sorted(row["path"] for row in kept),
    "marker_copies": sorted(str(path) for path in (scratch / "kept").rglob("*")
                            if path.is_file() and b"never evidence" in path.read_bytes()),
}
expected = {
    "symlink_refused": [str(evidence / "linked-readme")],
    "linked_readme": False,
    "reparse_tag": hex(0xA0000003),  # IO_REPARSE_TAG_MOUNT_POINT: a junction
    "linked_stat": True,
    "target_entries": ["outside-marker"],
    "gaps": [{"path": ".review-evidence/linked-dir", "reason": "evidence_symlink"}],
    "marker_copies": [],
}
deviations = [f"{key}: {facts[key]!r}, expected {value!r}" for key, value in expected.items() if facts[key] != value]
if not os.path.samefile(facts["readlink"], target):
    deviations.append(f"readlink: {facts['readlink']!r} is not {target}")
if ".review-evidence/check.log" not in facts["retained"]:
    deviations.append(f"retained: {facts['retained']!r} lacks .review-evidence/check.log")
facts["deviations"] = deviations
print(json.dumps(facts, indent=2, sort_keys=True))
sys.exit(1 if deviations else 0)
