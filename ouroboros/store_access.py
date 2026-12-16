"""Context-local acquisition policy shared by the current store and its callers."""
from __future__ import annotations

import contextlib
import contextvars

_WAIT_BUDGET = contextvars.ContextVar("current_store_wait_budget", default=None)
_ADMISSION_NO_WAIT = contextvars.ContextVar("current_store_admission_no_wait", default=False)
_PUBLISHED_ONLY = contextvars.ContextVar("current_store_published_only", default=False)
_PUBLISHED_USAGE_ONLY = contextvars.ContextVar("published_usage_only", default=False)


@contextlib.contextmanager
def acquisition_budget(seconds: float):
    """Narrow nested store acquisitions; zero makes an interlocked probe nonblocking."""
    prior = _WAIT_BUDGET.get()
    token = _WAIT_BUDGET.set(min(prior, seconds) if prior is not None else seconds)
    try:
        yield
    finally:
        _WAIT_BUDGET.reset(token)


def bounded_wait(wait_sec: float) -> float:
    """The wait one acquisition may spend: none during admission, else narrowed by its budget."""
    if _ADMISSION_NO_WAIT.get():
        return 0.0
    budget = _WAIT_BUDGET.get()
    return wait_sec if budget is None else min(wait_sec, budget)


@contextlib.contextmanager
def admission_acquisition():
    """Probe/claim without waiting; this temporary guard is not the body's IO policy."""
    token = _ADMISSION_NO_WAIT.set(True)
    try:
        yield
    finally:
        _ADMISSION_NO_WAIT.reset(token)


@contextlib.contextmanager
def physical_acquisition():
    """At accepted handoff, copy only the caller's physical budget into its body.

    Other ContextVars and explicit acquisition_budget scopes remain unchanged;
    a nested physical start must acquire its own fresh admission guard."""
    token = _ADMISSION_NO_WAIT.set(False)
    try:
        yield
    finally:
        _ADMISSION_NO_WAIT.reset(token)


@contextlib.contextmanager
def published_transactions():
    """Keep this observer's current-store transactions out of import/export, including nested readers."""
    token = _PUBLISHED_ONLY.set(True)
    try:
        yield
    finally:
        _PUBLISHED_ONLY.reset(token)


def published_usage_reads():
    return _PUBLISHED_USAGE_ONLY.get()


@contextlib.contextmanager
def inspect_published_usage():
    """A caller admitting an effect must read already published money, including nested binding reads."""
    token = _PUBLISHED_USAGE_ONLY.set(True)
    try:
        yield
    finally:
        _PUBLISHED_USAGE_ONLY.reset(token)
