"""The server's own work projection of controlled census rows.

Tests that answer ``/api/state`` themselves (browser transports, the web fixture) send the
``works``/``rooms`` fields ``gateway/work_projection.works_snapshot`` builds from the same
census rows, so the page never reads a shape the server does not send. The projection's
stored reads (task results, owner fences, retained delegated runs, answer upkeep) are
answered from the given maps instead of a data directory. What the projection still reads from its
private data root (a paused tree's model recipients) is the real read, and its store handles go back
before that root does.
"""
from __future__ import annotations

import contextlib
import json
import pathlib
import tempfile
from types import SimpleNamespace
from unittest import mock

from ouroboros import store
from ouroboros.gateway import work_projection as wp

# Names the private data roots ``work_fields`` owns, so a guard can tell the handles left under them from any other's.
ROOT_PREFIX = "work-fields-"


def _custody(root_id, run):
    """One open custody row as ``_open_runs`` yields it: a bare run id is an ordinary run of the root itself."""
    run = {"run_id": run} if isinstance(run, str) else dict(run)
    return SimpleNamespace(run_id=run["run_id"], task_id=run.get("task_id", root_id), root_task_id=root_id,
                           invocation_id=run.get("invocation_id", ""),
                           source=run.get("source", "delegated_subagent"), terminal_state=run.get("terminal_state", ""))


def work_fields(owners, raw=None, *, results=None, fences=None, held=None, stops=None, models=None, attempts=None,
                activities=None, usage=None, complete=True):
    """``works``, ``rooms``, ``work_summary``, ``works_complete`` and ``works_gaps`` for these rows, as JSON.

    ``held`` maps a tree root to its open runs: run ids, or ``{run_id, task_id, invocation_id, source}`` rows; ``stops`` maps a
    task to the runs whose stop its live Pause could not confirm; ``attempts`` maps a task to the latest Resume
    attempt its stored record keeps (``work_stop.ATTEMPT_KEY``); ``usage`` a helper to what it spent
    (``member_usage``), said of no other. Optional ``activities`` answers the passive
    observer's (task, run, invocation) lookup."""
    results, fences, stops, attempts = dict(results or {}), dict(fences or {}), dict(stops or {}), dict(attempts or {})
    held = {root: [_custody(root, run) for run in runs] for root, runs in dict(held or {}).items()}
    with tempfile.TemporaryDirectory(prefix=ROOT_PREFIX) as root, contextlib.ExitStack() as release, \
            mock.patch.object(wp._Observations, "result", lambda self, task_id: results.get(task_id)), \
            mock.patch.object(wp._Observations, "fence", lambda self, root_id, drive_root=None: fences.get(root_id, {})), \
            mock.patch.object(wp._Observations, "model_handoffs",
                              lambda self, root_id, drive_root=None: (models or {}).get(root_id, [])), \
            mock.patch.object(wp._Observations, "stop_unknown",
                              lambda self, task_id, drive_root=None, owner=None: frozenset(stops.get(task_id, ()))), \
            mock.patch.object(wp, "_open_runs", lambda drive_root, state=None: held), \
            mock.patch.object(wp._Observations, "resume_attempt",
                              lambda self, task_id, drive_root=None: attempts.get(task_id, {})), \
            mock.patch.object(wp, "member_usage", lambda drive_root, helpers, obs: dict(usage or {})), \
            mock.patch.object(wp, "_inflight_upkeep", lambda drive_root, known: []):
        if activities is not None:
            release.enter_context(mock.patch("ouroboros.delegate_feed.current_activities",
                                             lambda root, keys: {key: activities.get(key) for key in keys}))
        # The projection's real reads cache this root's stores per thread; Windows removes no open file, so hand
        # them back before the root goes (this root's only: never another root's, never the installation's).
        release.callback(store.close_connections_under, pathlib.Path(root))
        snapshot = wp.works_snapshot(root, [dict(row) for row in owners], dict(raw or {}), complete=complete)
    return json.loads(json.dumps(snapshot))


def with_work_fields(body, raw=None, **reads):
    """A ``/api/state`` body a test answers, with the work fields the server sends for the census rows it carries.

    The page reads ``works``/``rooms``, never the census rows themselves, so a body that states census rows also
    states their projection; ``raw`` and ``reads`` are the projection's stored reads (see ``work_fields``). A body
    without its census (an unavailable census) is returned as it is.
    """
    if not isinstance(body, dict) or not isinstance(body.get("active_chat_activities"), list):
        return body
    complete = body.get("active_chat_activities_complete", True) is not False
    return {**body, **work_fields(body["active_chat_activities"], raw, complete=complete, **reads)}


def state_fields(drive_root, task_bindings=None, **census):
    """The census rows and the server's own work projection of them for a real data root, as ``gateway/state.py``
    builds both for ``/api/state`` (``active_chat_activities`` and the work fields)."""
    from ouroboros.gateway import state as gateway_state

    availability = census.pop("availability", None) or {"complete": True}
    owners, facts = [], {}
    rows = gateway_state._chat_activities_snapshot_safe(drive_root, task_bindings, availability=availability,
                                                        decision_owners=owners, work_facts=facts, **census)
    projection = wp.works_snapshot(drive_root, owners, facts, complete=availability["complete"], bindings=task_bindings)
    return json.loads(json.dumps({"active_chat_activities": rows, **projection}))
