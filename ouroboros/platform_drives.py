"""Windows drive letters shared by folder browsing and mirror retirement."""
from __future__ import annotations

import os


def windows_drive_roots() -> list[str]:
    """Drive letters assigned by Windows, without probing media or network mounts."""
    if hasattr(os, "listdrives"):
        return os.listdrives()
    import ctypes

    mask = int(ctypes.windll.kernel32.GetLogicalDrives())  # type: ignore[attr-defined]
    return [f"{chr(ord('A') + bit)}:\\" for bit in range(26) if mask >> bit & 1]
