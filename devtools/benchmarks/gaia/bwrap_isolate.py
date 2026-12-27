"""Filesystem isolation for GAIA solver subprocesses (bubblewrap answer-cache mask).

GAIA validation answers ship in the host HuggingFace/inspect cache (metadata.parquet
carries the `Final answer` column; per-task .jsonld files sit beside it). Every solver
runs its agent CLI (`codex exec`, `claude -p`, `hermes chat`) or `ouroboros run` as a
HOST subprocess with shell access, so the agent can read that answer key straight off
disk — a filesystem sibling of the web-lookup cheat the leakage audit already covers
(observed 2026-07-04: codex ran `find … gaia_dataset … jq <sample>.jsonld`).

This wraps the solver command in `bwrap` with the answer-cache directories, a later download included,
the attachment source and prior launches masked by empty tmpfs mounts, while leaving the rest of the
filesystem, the network (web search), and the CLI's own config/binaries intact. The inspect SCORER runs in the main process
OUTSIDE this wrapper and reads the dataset normally, so scoring is unaffected.

Mask-only (not a whitelist): `--dev-bind / /` passes the real FS through, then a
`--tmpfs` overlay hides each answer-cache path. Robust (does not break the CLIs) and
minimal. Disable with GAIA_BWRAP_ISOLATE=0.
"""
from __future__ import annotations

import contextlib
import os
import pathlib
import shutil
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.gaia.score_gaia import LAUNCHES, LOG_FOLDER

LAUNCH_ROOT = "GAIA_LAUNCH_ROOT"  # the launch's own folder, <run>/launches/<launch>, as its launcher tells the solvers


def _named(*variables: str) -> list[pathlib.Path]:
    return [pathlib.Path(value) for value in map(os.environ.get, variables) if value]


def answer_cache_dirs() -> list[pathlib.Path]:
    """The folders that hold (or will hold) the GAIA answer key: the usual ones and those the environment names.

    Extend if a new answer-bearing cache path appears. Never name ``inspect_evals/gaia_dataset/GAIA`` itself:
    these folders are created, and an inspect_evals release may take that one for a finished download."""
    caches = [pathlib.Path("~/.cache"), *_named("XDG_CACHE_HOME")]
    homes = [*(cache / "huggingface" for cache in caches), *_named("HF_HOME")]
    data = [pathlib.Path("~/.local/share"), *_named("XDG_DATA_HOME")]
    hubs = [*(home / "hub" for home in homes), *_named("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")]
    return [
        *(cache / "inspect_evals" for cache in caches),             # gaia_dataset/**/*.jsonld + metadata*.parquet
        *(cache / "inspect_ai" / "hf_datasets" for cache in caches),  # Inspect's own copy of a dataset it loaded
        *(place / "inspect_ai" / "samplebuffer" for place in data),   # its live record of each running sample, target included
        *(home / "datasets" for home in homes),                     # arrow-backed gaia splits
        *(home / "xet" for home in homes),                          # chunks of the same downloads
        *(hub / "datasets--gaia-benchmark--GAIA" for hub in hubs),  # raw parquet blobs
        *_named("INSPECT_EVALS_CACHE_DIR", "HF_DATASETS_CACHE", "HF_XET_CACHE"),
    ]


def run_log_dirs(launch: pathlib.Path, user_files: pathlib.Path | None = None) -> list[pathlib.Path]:
    """Cover old answers too, including the earlier flat layout and runs beside this one."""
    launch = launch.resolve()
    run = launch.parents[1]
    own = {launch, run, user_files.resolve() if user_files else None}

    def neighbours(parent: pathlib.Path, pattern: str = "*", *, runs: bool = False):
        # A shared parent can contain private directories and aliases of this very launch.
        # Keep probing the other neighbours when one of them cannot be traversed.
        with contextlib.suppress(PermissionError):
            for entry in parent.glob(pattern):
                with contextlib.suppress(PermissionError):
                    if not entry.is_dir() or (folder := entry.resolve()) in own:
                        continue
                    if not runs or (folder / LOG_FOLDER).is_dir() or (folder / LAUNCHES).is_dir():
                        yield folder

    folders = [launch / LOG_FOLDER, *neighbours(launch.parent)]
    folders.extend(run / name for name in (LOG_FOLDER, "samples", "run_root", "user_files", "ouroboros_data")
                   if (run / name).is_dir())
    folders.extend(neighbours(run.parent, runs=True))
    if user_files and user_files.name == launch.name:  # --user-files-root/<launch>
        folders.extend(neighbours(user_files.parent, "launch_*"))
    return folders


def isolation_enabled() -> bool:
    return os.environ.get("GAIA_BWRAP_ISOLATE", "1") != "0"


def _mask_dirs() -> list[str]:
    return _made(answer_cache_dirs())


def _made(folders: list[pathlib.Path]) -> list[str]:
    """Every one of these folders at its real place, created where it is missing: a mount needs its folder, and
    Inspect downloads the dataset after the server has started. One that cannot be created will not appear."""
    out: list[str] = []
    for d in folders:
        with contextlib.suppress(OSError):
            d = d.expanduser()
            d.mkdir(parents=True, exist_ok=True)
            out.append(str(d.resolve()))
    return list(dict.fromkeys(out))


def masked_dirs(command: list[str]) -> list[str]:
    """The folders ``command`` itself covers; none when it does not run behind the mask."""
    prefix = command[:command.index("--")] if "--" in command else []
    return [folder for flag, folder in zip(prefix, prefix[1:]) if flag == "--tmpfs"]


def bwrap_prefix(launch: pathlib.Path | None = None, *, shared_files: pathlib.Path | None = None,
                 user_files: pathlib.Path | None = None) -> list[str]:
    """Return the ``bwrap … --`` argv prefix to prepend to a solver command, or [] when
    isolation is disabled. Fails LOUDLY (SystemExit) if isolation is requested but bwrap
    is unavailable — silently running unprotected would defeat the integrity control.
    ``launch``: whose run's logs to cover, by default the one the environment names."""
    if not isolation_enabled():
        return []
    bwrap = shutil.which("bwrap")
    if not bwrap:
        raise SystemExit(
            "GAIA_BWRAP_ISOLATE=1 but `bwrap` is not on PATH. Install bubblewrap or set "
            "GAIA_BWRAP_ISOLATE=0 to run without filesystem answer-cache isolation "
            "(the run would then rely on the post-hoc leakage audit alone)."
        )
    prefix = [bwrap, "--dev-bind", "/", "/", "--proc", "/proc"]
    launch = launch or next(iter(_named(LAUNCH_ROOT)), None)
    shared_files = shared_files or next(iter(_named("GAIA_SHARED_FILES_ROOT")), None)
    user_files = user_files or next(iter(_named("OUROBOROS_USER_FILES_ROOT")), None)
    masks = set(map(pathlib.Path, _mask_dirs()))
    if shared_files:
        # Inspect copies inputs into each attempt before the solver starts. The original
        # directory can also contain the answer key and must stay outside the mask's view.
        shared = shared_files.expanduser().resolve()
        if not shared.is_dir():
            raise SystemExit(f"GAIA shared files folder is missing: {shared}")
        masks.add(shared)
    if launch:
        (launch / LOG_FOLDER).mkdir(parents=True, exist_ok=True)
        masks.update(folder.resolve() for folder in run_log_dirs(launch, user_files))
    for folder in sorted(masks):
        if any(root and root.resolve().is_relative_to(folder) for root in (launch, user_files)):
            raise SystemExit(f"GAIA work folder would be hidden by the answer-cache mask: {folder}")
        if masks.isdisjoint(folder.parents):  # a parent overlay already hides this mount point
            prefix += ["--tmpfs", str(folder)]
    prefix.append("--")
    return prefix


def wrap(cmd: list[str], launch: pathlib.Path | None = None, **folders) -> list[str]:
    """Prepend the bwrap answer-cache mask to a solver command (no-op when disabled)."""
    return bwrap_prefix(launch, **folders) + list(cmd)


if __name__ == "__main__":  # self-test: prove the answer cache is invisible inside the wrap
    import subprocess
    probe = "; ".join(f"echo {d}: $(ls {d} 2>/dev/null | wc -l)" for d in _mask_dirs())
    print("enabled:", isolation_enabled(), "| mask dirs:", _mask_dirs())
    subprocess.run(wrap(["bash", "-lc", probe]), check=False)
