"""Wait ownership and stdin transport for local and mapped work-domain commands.

The caller may own the waits of nested commands as well as its direct reads.
The binding follows only this call stack, never a background retirer or a new
thread. Path classification, translation and command semantics stay with work_domain.
"""
import subprocess
import tempfile
from contextlib import contextmanager, nullcontext, suppress
from contextvars import ContextVar
from typing import Any, BinaryIO, Callable, NamedTuple


class CommandOwner(NamedTuple):
    checkpoint: Callable[[], None]
    stopped: Callable[[], bool]
    run_local: Callable
    run_work: Callable
    watch_local: Callable = nullcontext  # specialized local runner still reports to its operation owner


_owner: ContextVar[CommandOwner | None] = ContextVar("work_domain_command_owner", default=None)
command_owner = _owner.get


@contextmanager
def own_commands(owner: CommandOwner):
    token = _owner.set(owner)
    try:
        yield
    finally:
        _owner.reset(token)


def local_runner(default):
    owner = command_owner()
    return owner.run_local if owner is not None else default


def work_runner(default):
    owner = command_owner()
    return owner.run_work if owner is not None else default


def checkpoint():
    if (owner := command_owner()) is not None:
        owner.checkpoint()


def stdin_source(stdin: Any) -> tuple[Any, BinaryIO | None]:
    """``(Popen stdin, file this call owns)``: bytes ride an unlinked temporary file, never a pipe the wait writes
    into: once macOS's system-wide pipe memory (16 MB) is spent it calls a small pipe writable while a write into it
    blocks, so a command answering each line it reads (``git hash-object --stdin-paths``, ``check-ignore --stdin``)
    waits on its unread answers while the wait waits on its input, past any timeout. A readable file goes as it is,
    nothing is an empty stream."""
    if stdin is None or stdin is subprocess.DEVNULL:
        return subprocess.DEVNULL, None
    if isinstance(stdin, (bytes, bytearray, str)):
        owned = tempfile.TemporaryFile()
        try:
            owned.write(stdin.encode("utf-8") if isinstance(stdin, str) else bytes(stdin))
            owned.seek(0)
        except BaseException:
            with suppress(OSError):
                owned.close()
            raise
        return owned, owned
    return stdin, None
