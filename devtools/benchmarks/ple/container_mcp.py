"""Serve the pinned kit tools over stdio, sharing a file-mutation lock within one PLE trial."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    import fcntl  # the entry runs in Linux; importing the module elsewhere needs no POSIX APIs

    sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))  # python -I omits the script directory
    import task_mcp

    lock_path = Path(sys.argv[1])  # supplied by the adapter under the private trial root

    def serialized(handler):
        def call(**arguments):
            # Each stdio call can start a new process. Hold the same lock from before the first relay read
            # until after the write's reply; closing the descriptor releases it, including on exceptions.
            with lock_path.open("ab") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                return handler(**arguments)
        return call

    for name in ("write_file", "edit_file"):
        task_mcp.HANDLERS[name] = serialized(task_mcp.HANDLERS[name])
    task_mcp.main()


if __name__ == "__main__":
    main()
