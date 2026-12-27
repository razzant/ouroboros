"""One launch, one folder: the rule for launchers that read results back from the folder they were given."""

from __future__ import annotations

import pathlib

from devtools.benchmarks.common.run_roots import timestamp_run_id


def claim_launch_folder(requested: pathlib.Path, *, exact: bool = False) -> pathlib.Path:
    """Claim ``requested`` or a fresh subfolder if taken. With ``exact``, refuse a collision instead.

    Called before the first record is written, so even a launch refused at once overwrites nothing, and no
    earlier answer, ledger or summary can be read as this one's. The ``mkdir`` itself decides: of two
    launches started together only one creates the folder. Nothing inside an existing one is read."""
    try:
        requested.mkdir(parents=True)
        return requested
    except FileExistsError:
        if exact:  # the scorer discovers only direct children of a launches directory
            raise
        own = requested / timestamp_run_id("attempt")
        own.mkdir()
        return own
