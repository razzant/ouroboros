"""Which Ouroboros started a piece of remote work: this installation's own identity (``install_identity``).

A computer's engine may one day serve more than one Ouroboros (the Multibrain plans). Nothing is built for that here,
but every remote record already says whose it is: a session's permission record and its card ("Started by"), the
host folder of its staged copy (``<remote_root>/<installation_id>/<invocation>``) and its task group are derived from
this id, and stops and clean-up touch only this installation's own work.
"""

from __future__ import annotations

import hashlib


def installation_id() -> str:
    """This installation's minted id (``state/install.json``); a short stable digest of the data root before one
    exists, so a path or a group is never built from nothing."""
    from ouroboros import config
    from ouroboros.install_identity import recorded_id

    minted = recorded_id(config.DATA_DIR)
    if minted:
        return "".join(ch for ch in minted if ch.isalnum() or ch in "-_")[:64] or minted[:64]
    return "root-" + hashlib.sha256(str(config.DATA_DIR).encode("utf-8")).hexdigest()[:16]


_NAME: list = []


def this_computer_name() -> str:
    """This computer's own name as its owner set it (macOS: the Sharing name, ``scutil --get ComputerName``), else its
    host name without a ``.local`` suffix; read once per process. Shown only to the owner, here and in cards."""
    if _NAME:
        return _NAME[0]
    import platform
    import socket
    import subprocess

    name = ""
    if platform.system() == "Darwin":
        try:
            answer = subprocess.run(["/usr/sbin/scutil", "--get", "ComputerName"], capture_output=True, text=True,
                                    timeout=2)
            name = answer.stdout.strip() if answer.returncode == 0 else ""
        except (OSError, subprocess.SubprocessError):
            name = ""
    if not name:
        name = socket.gethostname().split(".")[0].strip()
    _NAME.append(name[:80] or "this computer")
    return _NAME[0]


__all__ = ["installation_id", "this_computer_name"]
