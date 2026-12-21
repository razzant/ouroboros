"""Serve the pinned kit tools over stdio; the trial's relay owns each complete file mutation."""

from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))  # python -I omits the script directory
    import task_mcp

    def edit_file(path: str, old_text: str, new_text: str, replace_all: bool = False) -> list[dict]:
        """One relay request, so the read, the replacement and every part of the write stay in the relay's hands
        even if this process goes away while the write is still being acknowledged."""
        path = task_mcp.resolve(path)
        reply = task_mcp.relay(
            "edit_file", path=path, old_text=old_text, new_text=new_text, replace_all=bool(replace_all),
        )
        if not reply.get("ok"):
            raise ValueError(reply.get("error"))
        return task_mcp.text(f"replaced {reply['replaced']} occurrence(s) in {path}")

    task_mcp.HANDLERS["edit_file"] = edit_file  # write_file already goes as one request, which the relay locks
    task_mcp.main()


if __name__ == "__main__":
    main()
