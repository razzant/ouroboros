"""What a release and a creation of a temporary engine registration share: one lock per engine route, and the mark of a
folder whose release is unanswered.

ARCHITECTURE §10 invariant 18: a release archives only the runs registered under X, so only these hold X on this side
(``delegate_registration_policy.registration_use``). Another project's work in the same folder never needs X: its record,
files and Continue stand under its own project, and a start needs only that the folder exists. The engine decides that
other half itself, in the transaction that archives: it refuses while accepted work or a reserved message of anyone names
the folder, or a folder it cannot tell apart (``project_has_active_run``); nothing was released then, and a later pass
asks again.
"""
from __future__ import annotations

import contextlib

FOLDER = "workspace:"  # a removal mark keyed by a registration's exact recorded root while its release is unanswered


def start_workspace(body, execution_root="", thread_folder="") -> str:
    """The one fact of the folder a start's work runs in, as its claim records it (``registration_workspace``): the
    body's ``execution.workspaceRoot``, else the recorded execution root (a private copy, a direct or in-place folder),
    else the folder of the thread it is bound to (the plan thread's copy, or the engine's ``thread.repoRoot``), which a
    thread turn's body never carries. The body is never changed. Nothing here decides by it: the releases of an earlier
    body do, after a rollback."""
    execution = body.get("execution") if isinstance(body, dict) else None
    named = execution.get("workspaceRoot") if isinstance(execution, dict) else None
    return (named if isinstance(named, str) else "") or str(execution_root or "") or str(thread_folder or "")


def workspace_lock(drive, engine, *, timeout_sec=None):
    """The engine route's one lock over the creation and the release of temporary registrations. Every hold is short
    and local: nothing under it asks the engine or waits for another lock, except the request that may create a
    registration and the duty it records (``creation_fence``). Its file names the function holding it."""
    from ouroboros.delegate_custody_usage import project_retirement_lock

    options = {} if timeout_sec is None else {"timeout_sec": timeout_sec}
    return project_retirement_lock(drive, FOLDER, engine=engine, **options)


def acquired(stack, lock, why):
    """Enter ``lock`` on ``stack`` before anything is sent: a busy acquisition refuses typed (a first start
    definitely never ran); a lock the system refuses does too, never as busy; a timeout of what runs under it later
    is that operation's own outcome."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        return stack.enter_context(lock)
    except TimeoutError as exc:
        refusal = ClaudexorUnavailable("registration_busy", f"{why}: {exc}. Nothing was sent.")
        refusal.registration_claim_refused = True
        raise refusal from exc
    except OSError as exc:
        refusal = ClaudexorUnavailable("registration_unconfirmed", f"{why}: {exc}. Nothing was sent.")
        refusal.registration_claim_refused = True
        raise refusal from exc


def folder_release(drive, registration_root, engine) -> str:
    """The registration whose bound release of this exact recorded root is unanswered on this engine ("": none)."""
    from ouroboros.delegate_custody_current import removal_status

    return removal_status(drive, FOLDER + registration_root, engine)[0] if registration_root else ""


@contextlib.contextmanager
def creation_fence(drive, engine):
    """Enter immediately before a possibly creating POST, after any legacy root lock and lookup; hold the route lock
    through the POST, the creation duty and the start's own preparation, so that no release reads the one without the
    other. Busy is typed and sends no POST, without losing a known adoption."""
    from ouroboros.delegate_custody_current import defer_outbox

    with defer_outbox(), contextlib.ExitStack() as fence:
        acquired(fence, workspace_lock(drive, engine), "Could not take the lock for registering this folder")
        yield
