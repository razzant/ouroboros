"""What each unfinished helper has spent itself, for its own card in ``/api/state`` (``WorkMemberUsage``).

One read of a tree's delegated sessions and one of each paying ledger, however many helpers. A session of an outside
agent books its money and tokens only once it has ended, so while one is open, or its bill is missing, the carrier
leaves the amount a tracked part and no token count is given. A ledger that cannot be read gives no ``usage`` at all."""
from __future__ import annotations

import logging
import pathlib
from contextlib import nullcontext
from typing import Any, Dict, Iterable, Mapping, Tuple

log = logging.getLogger(__name__)


def member_usage(drive_root: Any, helpers: Iterable[Tuple[str, str, Any]], obs: Any) -> Dict[str, Dict[str, Any]]:
    """``usage`` by task id for ``(task id, tree root id, paying data root or None)``, over the projection's
    observations ``obs``: each other store read joins its ``dependency_roots``, and a failed read its ``read_failed``."""
    from ouroboros.install_identity import StoreForeign, check_store_root
    from ouroboros.store_access import published_transactions
    from ouroboros.usage_store import published_display_reads

    payers: Dict[str, Tuple[Any, Dict[str, str]]] = {}
    for task_id, tree, payer in helpers:
        key = obs.drive_key(payer)
        payers.setdefault(key, (drive_root if key == obs.primary_key else payer, {}))[1][task_id] = tree
    usage: Dict[str, Dict[str, Any]] = {}
    with published_display_reads():
        for key, (source, trees) in payers.items():
            other = key != obs.primary_key
            try:
                if other:
                    check_store_root(source, write=False)
                    obs.dependency_roots[str(source)] = None
                with published_transactions() if other else nullcontext():
                    usage.update(_ledger_usage(drive_root, source, trees, obs))
            except StoreForeign:
                continue  # another install's ledger is not read
            except Exception:
                log.debug("Helpers' usage unavailable at %s", source, exc_info=True)
                obs.read_failed = True
    return usage


def _ledger_usage(drive_root: Any, source: Any, trees: Mapping[str, str], obs: Any) -> Dict[str, Dict[str, Any]]:
    from ouroboros import usage_store
    from ouroboros._usage_rows import _with_integrity
    from ouroboros.cost_projection import COST_SCOPE_OWN, build_cost_presentation
    from ouroboros.delegate_custody_usage import cost_coverage, cost_snapshot, with_cost_coverage
    from ouroboros.store import file_identity

    root = pathlib.Path(source)
    if file_identity(root / usage_store.STORE_REL) is None:
        return {}  # no ledger yet; its appearance moves the state's revision
    failures: list = []  # sessions before money: a bill that lands between the two reads is then never missed
    sessions = {tree: cost_snapshot(root, root_task_id=tree, custody_root=drive_root, allow_stale=True,
                                    store_failures=failures) for tree in dict.fromkeys(trees.values())}
    obs.read_failed |= bool(failures)
    with usage_store.read(root, allow_stale=True) as txn:
        captured = txn.summary_rows([("task", task_id, "key") for task_id in trees])
        joined = {tree: _by_task(cost_coverage(snapshot, txn, root)) for tree, snapshot in sessions.items()}
    rows, degraded = usage_store.SummaryRows(captured), usage_store.integrity_degraded(root)
    usage = {}
    for task_id, tree in trees.items():
        bucket = rows.bucket("task", task_id)
        spent = with_cost_coverage(_with_integrity(bucket.render_breakdown(), degraded), joined[tree](task_id), task_id=task_id)
        tokens = _whole_tokens(bucket, spent)
        usage[task_id] = {**({"total_tokens": tokens} if tokens is not None else {}),
                          "cost_presentation": build_cost_presentation(spent, scope=COST_SCOPE_OWN)}
    return usage


def _by_task(joined: Mapping[str, Any]) -> Any:
    """A tree's sessions asked by task, grouped in one walk: a long tree keeps every session it ever had."""
    own: Dict[str, Dict[str, Any]] = {}
    for run_id, entry in joined["runs"].items():
        own.setdefault(entry.task_id, {})[run_id] = entry
    return lambda task_id: {**joined, "runs": own.get(task_id, {})}


def _whole_tokens(bucket: Any, spent: Mapping[str, Any]) -> Any:
    """The tokens of its settled calls, or None unless every one of them reported both counts and no session's are
    still to come: a smaller number would read as the whole."""
    from ouroboros.delegate_custody_usage import cost_coverage_open

    settled = bucket.counts.get("settled", 0)
    reported = min((bucket.tokens.get(name) or (0, 0))[1] for name in ("prompt_tokens", "completion_tokens"))
    return spent["total_tokens"] if reported >= settled and not cost_coverage_open(spent) else None
