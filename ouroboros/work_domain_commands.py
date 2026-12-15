"""Command ownership during a synchronous work-domain operation.

The caller may own the waits of nested commands as well as its direct reads.
The binding follows only this call stack, never a background retirer or a new
thread. Path classification, translation and command semantics stay with work_domain.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from typing import Callable, NamedTuple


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
