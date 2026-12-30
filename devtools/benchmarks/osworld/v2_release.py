"""The one OSWorld-V2 release this adapter runs, and the check that every part of a run comes from it.

The contract is "Runner Expectations" in the official ``benchmark_releases/README.md``: fail fast unless code, tasks,
assets, website and VM image are the release's own. Nothing here needs the network."""

from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
from typing import Any, Callable, Mapping

RELEASE = "osworld-v2.1"
REPOSITORY = "https://github.com/xlang-ai/OSWorld-V2"
CODE_COMMIT = "3d778a3c9a34a079316f70df023b166700445792"  # what the tag names; the release manifest pins the tag only
ASSET_FILES = 1084  # "All 1084 files byte-verified": the release manifest's ``verification.assets``
HOSTED_SITE = "site.hku.icu"  # serves release 2026.08.08, never this one
REGION, SCREEN = "us-east-1", "1920x1080"  # the only AWS image the release names


def load_release(osworld_root: pathlib.Path) -> dict[str, Any]:
    return json.loads((osworld_root / "benchmark_releases" / f"{RELEASE}.json").read_text(encoding="utf-8"))


def base_ami(release: Mapping[str, Any]) -> str:
    return release["provider_images"]["aws"]["ubuntu"][REGION][SCREEN]["ami_id"]


def _checkout(path: pathlib.Path, commit: str, *, submodules: bool) -> str:
    """Empty when ``path`` is ``commit`` with no changed tracked file (and every submodule at its recorded commit)."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(path), *args], capture_output=True, text=True, check=True, timeout=120).stdout

    head = git("rev-parse", "HEAD").strip()
    if head != commit:
        return f"{path} is at {head}, not {commit}"
    if changed := git("status", "--porcelain", "--untracked-files=no").strip():
        return f"{path} has changed files: {changed.splitlines()[0]}"
    if submodules and (moved := [line for line in git("submodule", "status").splitlines() if not line.startswith(" ")]):
        return f"{path} has a submodule that is absent or moved: {moved[0].strip()}"
    return ""


def _tasks(root: pathlib.Path, release: Mapping[str, Any]) -> str:
    listed = root / release["task_hash_manifest"]["path"]
    if f"sha256:{hashlib.sha256(listed.read_bytes()).hexdigest()}" != release["task_hash_manifest"]["sha256"]:
        return f"{listed.name} is not the release's own hash list"
    folder, expected = root / "evaluation_examples" / "task_class", json.loads(listed.read_text(encoding="utf-8"))["files"]
    # What counts is the file the official loader takes: the first of these (``task_loader.find_task_class_path``).
    loaded = {name: next((path for path in (folder / "tasks" / name, folder / "tasks" / name.removeprefix("task_"), folder / name)
                          if path.exists()), None) for name in sorted(expected)}
    if missing := [name for name, path in loaded.items() if path is None]:
        return f"{len(missing)} of {len(expected)} gated task files are missing; run scripts/tools/download_osworld_v2_tasks.py"
    changed = [path.relative_to(folder).as_posix() for name, path in loaded.items()
               if hashlib.sha256(path.read_bytes()).hexdigest() != expected[name]["sha256"]]
    return f"{len(changed)} task files differ from the release, the first is {changed[0]}" if changed else ""


def _hub_digest(path: pathlib.Path, etag: str) -> str:
    """The digest Hugging Face names a file by: sha256 for large files, the Git blob id for the rest."""
    digest = hashlib.sha256() if len(etag) == 64 else hashlib.sha1(b"blob %d\0" % path.stat().st_size)
    with path.open("rb") as stream:
        while block := stream.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _assets(folder: str, release: Mapping[str, Any]) -> str:
    """The mirror must be the release's complete snapshot, byte for byte as Hugging Face served it.

    ``snapshot_download`` leaves ``<file>.metadata`` beside the mirror: the commit, then the file's digest."""
    root = pathlib.Path(folder)
    if not folder or not root.is_dir():
        return "OSWORLD_FILE_BASE_URL must name the local folder of scripts/tools/download_osworld_v2_assets.py"
    notes = root / ".cache" / "huggingface" / "download"
    seen = set()
    for note in sorted(notes.rglob("*.metadata")):
        name = note.relative_to(notes).as_posix().removesuffix(".metadata")
        commit, etag = note.read_text(encoding="utf-8").split()[:2]
        if commit != release["assets"]["commit"]:
            return f"{name} comes from commit {commit}, not {release['assets']['commit']}"
        if not (root / name).is_file() or _hub_digest(root / name, etag) != etag:
            return f"{name} is missing or was changed after the download"
        seen.add(name)
    if len(seen) != ASSET_FILES:
        return f"{len(seen)} of {ASSET_FILES} asset files are present"
    # resolve_local_source tries a literal path before URL-decoding it. A stale copy can shadow a verified file.
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if relative.parts[0] != ".cache" and path.is_file() and relative.as_posix() not in seen:
            return f"{relative} is outside the release inventory"
    return ""


def _website(suffix: str, checkout: str, release: Mapping[str, Any]) -> str:
    if not suffix.strip() or HOSTED_SITE in suffix.lower():
        return f"WEBSITE_HOST_SUFFIX must name your own deployment of {RELEASE}; {HOSTED_SITE} serves another release"
    if not checkout:
        return "--website-checkout must name the OSWorld-web checkout the deployment was built from"
    return _checkout(pathlib.Path(checkout), release["website_code"]["commit"], submodules=True)


def verify_release(osworld_root: pathlib.Path, release: Mapping[str, Any], *, environment: Mapping[str, str],
                   website_checkout: str, region: str) -> dict[str, Any]:
    """One record per part; a run is comparable only when every ``problem`` is empty.

    Two facts are stated rather than proved: which source the website deployment really serves, and the image's base,
    which only the VM itself can show (``v2_official/ouroboros_agent.py`` reads it there before each task)."""
    def part(expected: str, check: Callable[[], str]) -> dict[str, str]:
        try:
            return {"expected": expected, "problem": check()}
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            return {"expected": expected, "problem": f"not verifiable: {type(exc).__name__}: {str(exc)[:200]}"}

    suffix = environment.get("WEBSITE_HOST_SUFFIX", "")
    parts = {
        # The code's one submodule is the source of the control server already inside the VM image: normally absent.
        "code": part(CODE_COMMIT, lambda: _checkout(osworld_root, CODE_COMMIT, submodules=False)),
        "tasks": part(release["tasks"]["commit"], lambda: _tasks(osworld_root, release)),
        "assets": part(release["assets"]["commit"], lambda: _assets(environment.get("OSWORLD_FILE_BASE_URL", ""), release)),
        "website": part(release["website_code"]["commit"], lambda: _website(suffix, website_checkout, release)),
        "image": part(base_ami(release), lambda: "" if region == REGION else f"the release has an AWS image only in {REGION}"),
    }
    return {"release": RELEASE, "repository": REPOSITORY, "tag": release["osworld_code"]["tag"], "website_host_suffix": suffix,
            "parts": parts, "complete": not any(row["problem"] for row in parts.values())}
