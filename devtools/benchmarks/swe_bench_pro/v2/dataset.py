"""The SWE-bench Pro V2 release a run may use, and which of its tasks the run is asked to solve.

``v2/SHA256SUMS`` of the release names every other file under ``v2/``: the instructions, the
verifiers, and the official agents that replay patches and run the Codex arm. Its own digest is
pinned here, so one comparison fixes all of them. Task images are named by tag, which a registry can
move; ``image_digests`` records what each tag stood for when the run began.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import http.client
import json
import pathlib
import urllib.request
from typing import Any, Iterable

REPOSITORY = "https://github.com/scaleapi/SWE-bench_Pro-os"
RELEASE = "v2.0.0"
COMMIT = "66f92766bba642462d4bbe5479e83f91f9211862"
SUMS_SHA256 = "9d84f8507c89241d42d8b3ef911600a1ec75dbbb32687ce9b45b93318502c0bd"
IMAGES = "scaleapi/swe-bench_pro-v2"
# The Codex agent's offline fallback, which upstream's tooling/bin/README.md has the operator build.
_CODEX_TARBALL = ("tooling/bin/codex-slim-0.155.1.tar.gz",
                  "ec82d845f8f6ee267b4e4cda75e4580d765305305ce93802b68286be4708e5ad")
_MANIFEST_TYPES = ("application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, "
                   "application/vnd.docker.distribution.manifest.list.v2+json, "
                   "application/vnd.docker.distribution.manifest.v2+json")


class RunRefused(ValueError):
    """This command may not start. ``reason`` is the refusal's name in the run manifest."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def _shown(names: Iterable[str]) -> str:
    names = sorted(names)
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


def verify_release(root: pathlib.Path) -> dict[str, Any]:
    """Refuse any folder but the pinned release: another version, an edited file, or an added one.

    An added file counts too: one more file in a task's ``tests/`` or in ``tooling/`` can change what
    is graded, or what an agent imports, while every listed digest still matches."""
    sums = root / "SHA256SUMS"
    if not sums.is_file():
        raise RunRefused("release_missing", f"no SHA256SUMS in {root}. Get the pinned release:\n"
                             f"  git clone {REPOSITORY} && git -C SWE-bench_Pro-os checkout {COMMIT}\n"
                             "and pass its v2/ folder as --v2-root")
    if _sha256(sums) != SUMS_SHA256:
        raise RunRefused("another_release", f"{sums} is not the one of {RELEASE} ({COMMIT[:12]})")
    listed = {name: digest for digest, name in (line.split("  ", 1) for line in sums.read_text("utf-8").splitlines())}
    if changed := [name for name, digest in listed.items() if _sha256(root / name) != digest]:
        raise RunRefused("release_changed", f"{len(changed)} file(s) differ from the release: {_shown(changed)}")
    present = {name.as_posix() for path in root.rglob("*")
               if path.is_file() and "__pycache__" not in (name := path.relative_to(root)).parts}
    added = present - listed.keys() - {"SHA256SUMS"}
    if _CODEX_TARBALL[0] in added and _sha256(root / _CODEX_TARBALL[0]) == _CODEX_TARBALL[1]:
        added.remove(_CODEX_TARBALL[0])
    if added:
        raise RunRefused("release_changed", f"{len(added)} file(s) are not part of the release: {_shown(added)}")
    return {"repository": REPOSITORY, "release": RELEASE, "commit": COMMIT, "sums_sha256": SUMS_SHA256,
            "files": len(listed), "root": str(root)}


def select_tasks(root: pathlib.Path, *, subset: str = "", ids: Iterable[str] = ()) -> list[str]:
    """The instance ids of one run, sorted: ``full``, ``hard51``, or exactly the ``ids`` that were named."""
    known = {path.parent.name for path in (root / "tasks").glob("*/task.toml") if path.is_file()}
    if subset:
        named = known if subset == "full" else set((root / "hard51_ids.txt").read_text("utf-8").split())
        return sorted(named)
    named = [str(iid).strip() for iid in ids if str(iid).strip()]
    if not named:
        raise RunRefused("empty_selection", "no task was selected")
    if len(set(named)) != len(named):
        raise RunRefused("duplicate_tasks", "the selection names a task twice")
    if unknown := set(named) - known:
        raise RunRefused("unknown_tasks", f"not tasks of {RELEASE}: {_shown(unknown)}")
    return sorted(named)


def image_digests(ids: Iterable[str], *, workers: int = 8) -> dict[str, str]:
    """``{instance_id: digest}`` from the public registry; ``unknown`` where it did not answer."""
    def token() -> str:
        with urllib.request.urlopen(f"https://ghcr.io/token?scope=repository:{IMAGES}:pull", timeout=30) as reply:
            return json.load(reply)["token"]

    def digest(iid: str) -> str:
        request = urllib.request.Request(f"https://ghcr.io/v2/{IMAGES}/manifests/{iid}", method="HEAD",
                                         headers={"Authorization": f"Bearer {bearer}", "Accept": _MANIFEST_TYPES})
        try:
            with urllib.request.urlopen(request, timeout=30) as reply:
                return reply.headers.get("docker-content-digest") or "unknown"
        except (OSError, http.client.HTTPException):
            return "unknown"

    ids = list(ids)
    try:
        bearer = token()
    except (OSError, http.client.HTTPException, ValueError, KeyError):
        return dict.fromkeys(ids, "unknown")
    with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        return dict(zip(ids, pool.map(digest, ids)))


__all__ = ["COMMIT", "RELEASE", "REPOSITORY", "RunRefused", "SUMS_SHA256", "image_digests", "select_tasks", "verify_release"]
