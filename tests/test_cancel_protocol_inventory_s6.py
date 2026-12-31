"""S6 C7-C10 — structural inventories of the cancellation protocol's owners.

Four properties the protocol relies on that no test asserted structurally, so a
relocation could grow or move one of them silently:

- C7 the set of call sites that write a TERMINAL task status;
- C8 the set of ``settle_intent`` call sites, and the single one allowed to
  settle a cascade scope;
- C9 owed-before-settle as the TWO contracts actually implemented, plus the
  enumerated lanes that deliberately owe nothing;
- C10 the split-drive root: every cancel ingress writes its intent to the root
  the watchdog reads.

The enumeration walks ``ouroboros/`` and ``supervisor/`` by SYMBOL, never by a
hard-coded module list, so a module split moves rows around inside the manifests
below instead of hiding a call site from them. The manifests are data at the top
of the module: an extraction updates the path in a row, and a NEW writer has to
add a row, which is the point.

F2.2 re-keying (owner decisions 2026-08-31): the rows are keyed to the upstream
custody decomposition — the settle-owner cluster lives in task_lifecycle.py
(Q-a=A, no cancel_custody.py), the publication/miss lane in
cancel_publication.py, admission in task_admission.py — plus the F2.2 leaves
(events_task_done, queue_snapshot, worker_assignment, worker_health) and the
upstream retry/depth terminal lanes that did not exist at the reference cut.
"""

from __future__ import annotations

import ast
import pathlib

import pytest
from tests._source_scan import parse


REPO = pathlib.Path(__file__).resolve().parents[1]

# Statuses that are NOT terminal: the reducer ranks them below the sticky set,
# so a writer that only ever passes one of these cannot end a task.
_NON_TERMINAL_STATUS_EXPRESSIONS = frozenset({
    "STATUS_RUNNING", "STATUS_SCHEDULED", "STATUS_REQUESTED", "STATUS_INTERRUPTED",
    "STATUS_CANCEL_REQUESTED",
})
_TERMINAL_TOKENS = (
    "STATUS_CANCELLED", "STATUS_FAILED", "STATUS_COMPLETED",
    "STATUS_REJECTED_DUPLICATE", '"failed"', '"cancelled"', '"completed"',
)

# C7 — every call site that can write a terminal status, keyed by
# (path::qualname, the status EXPRESSION as written). "terminal" names a
# constant from the sticky set; "dynamic" is a variable or expression that can
# carry one, which counts because the reducer, not the caller, decides.
TERMINAL_WRITERS = {
    # Selects an already retained actor account; its locked projector preserves
    # CURRENT lifecycle, including terminal state, and compares the prior pointer.
    ('ouroboros/review_history_view.py::publish_review_history_view', '"running"'): 'dynamic',
    # Writes the admission title with the status it just read; write_task_result
    # refuses a status regression (_is_status_regression), so a stale read
    # cannot reopen a finished wake.
    ('supervisor/worker_chat_lane.py::name_wake_on_admission', 'current.get("status") or STATUS_RUNNING'): 'dynamic',
    # Names the mind's surviving notes after an applied fold; its locked projector
    # preserves CURRENT lifecycle, including terminal state, and writes only the pointer.
    ('ouroboros/main_context_authority.py::publish_working_notes', '"running"'): 'dynamic',
    # Create-only pooled control admission seeds running/scheduled authority;
    # an existing row is returned unchanged, including any terminal status.
    ('supervisor/queue.py::ensure_control_task_result', 'status'): 'dynamic',
    # Continue replay restores the exact stored status, or seeds scheduled;
    # its recovered admission cannot originate a new terminal transition.
    ('supervisor/continuation_admission.py::_replay', 'stored.get("status") or "scheduled"'): 'dynamic',
    ('ouroboros/agent.py::_task_exception_terminal', 'STATUS_FAILED'): 'terminal',
    # A conversation turn's before-start Stop (cancelled) or exhausted budget (failed) is the
    # turn's own typed terminal, recorded in its carrier before the exception unwinds; its
    # projector never replaces a row that is already truly terminal.
    ('supervisor/worker_chat_lane.py::conversation_exception_terminal', 'STATUS_CANCELLED if stopped else STATUS_FAILED'): 'terminal',
    # A deployment's hold that met a task inside its carrier (handle_task's before-start check raised: the pool
    # worker's exception boundary and the conversation lane's) is that task's typed failed terminal, nothing spent;
    # its projector never replaces a row that is already truly terminal.
    ('ouroboros/deployment_extensions.py::record_held_task', 'STATUS_FAILED'): 'terminal',
    # A call that failed before its voice started keeps that one attempt's typed failed
    # terminal, written under the same intent -> result order as Stop: a Stop that won
    # stays cancelled, and a row already truly terminal is never replaced.
    ('ouroboros/presence_recovery.py::record_call_start_failure', 'STATUS_FAILED'): 'terminal',
    ('ouroboros/agent_task_pipeline.py::_store_task_result', 'status'): 'dynamic',
    ('ouroboros/delegate_terminal.py::record_terminal_reconciliation', 'str(existing.get("status") or STATUS_RUNNING)'): 'dynamic',
    # Foreign-root disclosure preserves CURRENT status and pointers under the
    # projector, then rests the local duty; it never terminalizes a task.
    ('ouroboros/install_identity.py::rest_foreign_member', 'stored["status"]'): 'dynamic',
    # A refused foreign-root launch names its reason on this install's own row;
    # the projector keeps CURRENT status and writes nothing once it is named.
    ('ouroboros/install_identity.py::disclose_foreign_task', '""'): 'dynamic',
    # Preparation markers land only on a row still in the named non-terminal
    # status (requested by default); the projector refuses any other row.
    ('supervisor/workspace_preparation.py::_transition', 'status'): 'dynamic',
    # F6 upstream sync: the cursor/backfill refresh rewrites a stale stored
    # disclosure without changing the task's terminal status (same preserved
    # read as its record_terminal_reconciliation sibling).
    ('ouroboros/delegate_terminal.py::_rewrite_execution_evidence', 'str(existing.get("status") or STATUS_RUNNING)'): 'dynamic',
    # A booked session's cost is restated in a settled result; the projector keeps the CURRENT status.
    ('ouroboros/session_cost_correction.py::restate_stored_session_costs', 'current["status"]'): 'dynamic',
    # Disposition removes only this run's resolved debt. The locked projector
    # preserves the current lifecycle; "running" is the writer's placeholder.
    ('ouroboros/delegate_terminal.py::refresh_disposed_reconciliation', '"running"'): 'dynamic',
    ('ouroboros/gateway/tasks.py::_admission_rejection_response', 'STATUS_FAILED'): 'terminal',
    # The API admission receipt lands after the snapshot barrier, outside the first queue-lock section: it keeps
    # the status the window left (a launch's running, a Stop's terminal) and adds only its token and admission facts.
    ('ouroboros/gateway/tasks.py::_enqueue_api_task_durably', 'str(current.get("status") or STATUS_SCHEDULED)'): 'dynamic',
    # #2753 native capture facts (a capture gap, received files, a capture effect) are written with the stored
    # row's own status; their field projectors add only the capture facts and never end a task.
    ('ouroboros/headless.py::_native_capture_gap', 'row["status"]'): 'dynamic',
    ('ouroboros/headless.py::record_native_capture_effect', 'owner["status"]'): 'dynamic',
    ('ouroboros/headless.py::record_native_received_files', 'owner["status"]'): 'dynamic',
    # API refusal now belongs to _admission_rejection_response and its receipt writer.
    # Runtime707: CURRENT-ref retry publication moved out of observability's
    # locked sweep; terminal file-failure publication moved off event drain.
    # Both retain CURRENT lifecycle status rather than authoring completion.
    ('ouroboros/headless.py::_retry_child_task_refs_locked', 'source["status"]'): 'dynamic',
    ('ouroboros/headless.py::prepare_terminal_task_files', 'existing["status"]'): 'dynamic',
    # Existing task custody/projection enrichment only: its locked field
    # projector preserves CURRENT lifecycle status rather than ending a task.
    ('ouroboros/history_retention.py::call_inventory_custodied', 'current["status"]'): 'dynamic',
    # Settlement's raw-QA carry arms only missing-evidence facts on the same
    # attempt; its locked projector returns the row's own status unchanged.
    ('ouroboros/history_retention.py::raw_evidence_custodied', 'current["status"]'): 'dynamic',
    # Custody retries the failed memory export only. The locked projector
    # requires the same CURRENT row and updates artifacts, not lifecycle.
    ('ouroboros/history_retention.py::retry_recovery_memory_export', 'current["status"]'): 'dynamic',
    # #3048: a late PASS of an author's pending finish rewrites only the ended task's review and objective axes;
    # its locked projector returns the CURRENT truly terminal status unchanged and writes nothing on any other row.
    ('ouroboros/late_review_marks.py::resolve_pending_result_review', 'str(row["status"])'): 'dynamic',
    ('ouroboros/headless.py::_finalize_task_artifacts_locked', 'status'): 'dynamic',
    ('ouroboros/headless.py::_finalize_task_artifacts_locked', 'str(existing.get("status") or status or "completed")'): 'terminal',
    ('ouroboros/mutation_attribution.py::advance_mutation_baseline', 'status'): 'dynamic',
    ('ouroboros/mutation_attribution.py::capture_mutation_baseline', 'status'): 'dynamic',
    ('ouroboros/mutation_attribution.py::record_terminal_mutation_candidates', 'status'): 'dynamic',
    # A split phase can arrive before its result. It must leave that first parent row running.
    ('ouroboros/post_task_checkpoint.py::set_root_post_task_checkpoint',
     'str(existing.get("status") or ("running" if split else task.get("status") or STATUS_COMPLETED))'): 'terminal',
    # #2566: a moved Presence turn's saved continuation nothing authorized (a crash retry) ends its attempt before
    # the attempt leaves RUNNING and its slot: the orphan reconciler's unknown-outcome presence_attempt_lost failure,
    # and its projector keeps a terminal already there. No answer exists; its task_done follows.
    ('ouroboros/presence_carrier.py::_end_refused_attempt', 'STATUS_FAILED'): 'terminal',
    # Presence recovery records an observation of an existing unresolved turn.
    # Its field projector preserves CURRENT status, even after a late terminal;
    # the receipt cannot terminalize or regenerate the lost attempt.
    ('ouroboros/presence_recovery.py::record_unresolved_turn', 'str(stored["status"])'): 'dynamic',
    # Same terminal status under the locked projector; this records only the
    # deterministic successor link after a positive first-round no-effect proof.
    ('ouroboros/presence_runner.py::_retry_target', 'STATUS_FAILED'): 'terminal',
    # D12 durable new-work intent (start_task): prepare creates the "requested" row
    # before emission; claim moves its locked projector to "admitting" and keeps
    # "requested". Boot reconciliation (prior workers proved gone) settles ONLY a
    # proven-unadmitted intent "failed"/promotion_not_started (explicit retry, nothing
    # restarts); an uncertain one stays "requested" and held.
    ('ouroboros/promotion_intent.py::prepare_promotion_intent', '"requested"'): 'dynamic',
    ('ouroboros/promotion_intent.py::claim_promotion_intent', '"requested"'): 'dynamic',
    ('ouroboros/promotion_intent.py::reconcile_promotion_intents', '"requested"'): 'dynamic',
    # #5691: a re-pick names its own claim in the still-prepared intent before that claim reaches the journal
    # (routing_decision._owe_claim): "requested" stays "requested", only promotion_admission.claim_id changes.
    ('ouroboros/gateway/routing_decision.py::_owe_claim', '"requested"'): 'dynamic',
    # #1154: the compare-and-clear of a settled terminal-projection obligation.
    # It preserves the record's CURRENT status inside the projector and publishes
    # no lifecycle transition of its own; the status argument is only the
    # primitive's required placeholder.
    ('ouroboros/terminal_projection.py::_prepare', 'stored["status"]'): 'dynamic',
    ('ouroboros/terminal_projection.py::_append_project', 'stored["status"]'): 'dynamic',
    # A late ordinary ACK joins the current card's marker (#3418): a CAS rewrite that keeps the stored status.
    ('ouroboros/terminal_projection.py::_confirm_published', 'row["status"]'): 'dynamic',
    # Main publication retention, retry claims and durable-chat acknowledgement
    # update readiness/receipt fields under the result lock. Each projector
    # returns CURRENT status unchanged; none originates a lifecycle transition.
    ('ouroboros/terminal_projection.py::retain_main_delivery', 'stored["status"]'): 'dynamic',
    ('ouroboros/terminal_projection.py::claim_main_delivery', 'stored["status"]'): 'dynamic',
    ('ouroboros/terminal_projection.py::acknowledge_main_delivery', 'stored["status"]'): 'dynamic',
    ('ouroboros/terminal_projection.py::append_terminal_projection', 'status'): 'dynamic',
    ('ouroboros/terminal_projection.py::clear_terminal_projection_obligation', 'str(expected.get("status") or "completed")'): 'terminal',
    ('ouroboros/project_naming.py::spawn_turn_namer._work', 'status'): 'dynamic',
    # Rebinds a proven legacy child start before existing orphan materialization;
    # write_task_result still preserves any terminal status under its locked reducer.
    ('ouroboros/startup_task_files.py::recover_terminal_task_files', '"running"'): 'dynamic',
    ('ouroboros/task_status.py::reconcile_orphaned_running_tasks', 'eff_status'): 'dynamic',
    # TZ-1 A/V10: the one child-drive settlement and mailbox cleanup write custody fields
    # (published artifact rows, unread mail) onto CURRENT with its own status inside the
    # projector; a changed attempt basis aborts, and they never originate a transition.
    ('ouroboros/task_custody.py::_write_custody_fields', 'str(observed.get("status") or "")'): 'dynamic',
    ('ouroboros/tools/control_delegation.py::record_depth_limit_refusal', 'STATUS_FAILED'): 'terminal',
    # Recovery of a dead attempt whose answer the host already holds (owed/delivered/unreadable
    # registry evidence): the attempt is finalized from the outbox's bytes as failed /
    # infra_failed / finalization_incomplete instead of re-running the prompt (both the
    # hard-timeout reaper and dead-worker recovery route through it).
    ('ouroboros/working_checkpoint.py::adopt_registered_answer', 'STATUS_FAILED'): 'terminal',
    ('supervisor/cancel_publication.py::_finalize_cancel_intent_on_miss', 'STATUS_CANCELLED'): 'terminal',
    ('supervisor/events_project_routing.py::_persist_promote_rejection', 'STATUS_FAILED'): 'terminal',
    ('supervisor/events_schedule_task.py::_reject_schedule_task', 'status'): 'dynamic',
    ('supervisor/events_task_done.py::_finish_task_done_dispatch', 'STATUS_FAILED'): 'terminal',
    ('supervisor/events_task_done.py::_resolve_lifecycle_fault', 'STATUS_FAILED'): 'terminal',
    # Monetary refresh projects fields under the result lock and preserves its
    # current terminal status; it cannot publish a lifecycle transition.
    ('supervisor/events_task_done.py::_refresh_terminal_task_cost', 'current["status"]'): 'dynamic',
    ('supervisor/queue_snapshot.py::_restore_retained', 'STATUS_CANCELLED'): 'terminal',
    ('supervisor/queue_snapshot.py::_refuse_restore_invalid_fences', 'STATUS_CANCELLED'): 'terminal',
    # Explicit calendar expiry retains pending custody until the result and delivery are durable.
    ('supervisor/queue_timeouts.py::_settle_pending_deadline', '"failed"'): 'terminal',
    # Positive never-admitted refusal; exact receipt readback precedes resource cleanup.
    ('supervisor/task_admission.py::persist_never_admitted_refusal', 'STATUS_FAILED'): 'terminal',
    # Accepted pending restore refusal; retain custody for retry until its terminal is durable.
    ('supervisor/task_admission.py::restore_invalid_depth_admission', 'STATUS_FAILED'): 'terminal',
    ('supervisor/task_admission.py::terminalize_invalid_depth_restore', 'STATUS_FAILED'): 'terminal',
    ('supervisor/task_lifecycle.py::_finish_captured_pending', 'STATUS_CANCELLED'): 'terminal',
    ('supervisor/task_lifecycle.py::_finish_captured_running', 'STATUS_CANCELLED'): 'terminal',
    ('supervisor/task_reaper.py::reap_timed_out_task', 'STATUS_FAILED'): 'terminal',
    ('supervisor/worker_assignment.py::_cancel_unauthorized_evolution', 'STATUS_CANCELLED'): 'terminal',
    # #6067: the one Stop-aware end of a queued row; its two callers name the status: the money limit's `failed`, and the
    # `cancelled` of an Evolution task the installation or Access refuses, which leaves the queue only once this is saved.
    ('supervisor/worker_assignment.py::_end_unless_stopped', 'status'): 'dynamic',
    # Runtime707: identical terminal writers now run on the existing reaper,
    # after source/CURRENT readiness checks; detection no longer writes results.
    ('supervisor/worker_health.py::_recover_crashed_task_without_terminal', 'STATUS_CANCELLED'): 'terminal',
    ('supervisor/worker_health.py::_recover_crashed_task_without_terminal', 'STATUS_FAILED'): 'terminal',
    # #4975: the crash policy's terminal of an attempt nothing may retry is one shared writer. The reaper above calls it
    # at the death; the archive recovery pass calls it later for the pause such a death left settling, once that working
    # state is proven lost (restart_retention._end_lost_pause, which writes no result of its own). Its ``still`` check
    # runs inside the result transaction, so the later caller yields to a terminal, a Stop, a saved wait or an answer.
    ('supervisor/worker_health.py::crash_terminal', 'STATUS_FAILED'): 'terminal',
    ('supervisor/worker_pool_lifecycle.py::_write_failure_result', 'final_status'): 'dynamic',
    ('supervisor/workers.py::_terminalize_invalid_pending_depth', 'STATUS_FAILED'): 'terminal',
}

# C8 — the settle owners. Exactly one may pass allow_cascade_scope=True: the
# cascade postcondition, which owes the tree's one summary before it settles.
SETTLE_INTENT_CALLERS = {
    'supervisor/task_lifecycle.py::_settle_intent': False,
    'supervisor/task_lifecycle.py::cancel_task_by_id': True,
}

# C9 — lanes that terminalize a task and deliberately register NOTHING as owed,
# each with the reason there is nothing to deliver.
NO_DELIVERABLE_LANES = {
    'supervisor/task_lifecycle.py::_finish_captured_pending':
        'no worker held it: what a parked one had saved rides on its result (prepare_stop), and one that never ran has no answer',
    'supervisor/queue_snapshot.py::_restore_retained':
        'restore-time reconciliation of a task cancelled while the server was down',
    'supervisor/queue_snapshot.py::_refuse_restore_invalid_fences':
        'the invalid-acceptance-fence refusal moved out of restore_pending_from_snapshot (#1196): '
        'ordinary rows keep the pre-existing fail-closed cancel, exact budget pauses are held instead',
    'supervisor/events_task_done.py::_finish_task_done_dispatch':
        'lifecycle fault: the durable row, not a message, is the disclosure',
    'supervisor/events_task_done.py::_resolve_lifecycle_fault':
        'same fault class, resolved into a terminal',
    'supervisor/events_schedule_task.py::_reject_schedule_task':
        'a refused schedule never became a task with an answer',
    'supervisor/events_project_routing.py::_persist_promote_rejection':
        'a refused promotion never became a task with an answer',
    'ouroboros/promotion_intent.py::reconcile_promotion_intents':
        'a new-work intent proven never admitted is settled not_started: no attempt ran, no answer exists',
    # upstream retry/depth lanes (bea08137 class), absent at the reference cut:
    'supervisor/task_admission.py::persist_never_admitted_refusal':
        'positively never admitted: the origin refusal receipt exists, no model answer exists',
    'supervisor/task_admission.py::restore_invalid_depth_admission':
        'restored pending work refused before assignment; terminalization retry retains custody, no answer exists',
    'supervisor/task_admission.py::terminalize_invalid_depth_restore':
        'an invalid-depth restore is refused at admission; no answer exists',
    'supervisor/workers.py::_terminalize_invalid_pending_depth':
        'an invalid-depth pending row is terminalized before it ever ran',
    'ouroboros/tools/control_delegation.py::record_depth_limit_refusal':
        'a depth-refused delegation never became a task with an answer',
}

_OWE_CALLS = ("register_final_answer_owed", "register_pending_delivery",
              "_register_owed_terminal_delivery", "enqueue_terminal_delivery")


# ---------------------------------------------------------------------------
# Enumeration by symbol, never by module list
# ---------------------------------------------------------------------------


def _sources():
    paths = sorted(REPO.glob("*.py"))
    for directory in ("ouroboros", "supervisor"):
        paths.extend(sorted((REPO / directory).rglob("*.py")))
    return paths


def _calls(source: str, target: str):
    """Every call to ``target`` with the enclosing lexical qualname."""
    stack: list[str] = []
    aliases: list[set[str]] = [set()]
    found: list[tuple[str, ast.Call]] = []

    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node):
            stack.append(node.name)
            aliases.append(set())
            self.generic_visit(node)
            aliases.pop()
            stack.pop()

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ClassDef(self, node):
            stack.append(node.name)
            aliases.append(set())
            self.generic_visit(node)
            aliases.pop()
            stack.pop()

        def visit_Assign(self, node):
            def points_to_target(value):
                if isinstance(value, ast.IfExp):
                    return points_to_target(value.body) or points_to_target(value.orelse)
                return isinstance(value, ast.Name) and (value.id == target or value.id in aliases[-1])
            is_alias = points_to_target(node.value)
            for binding in node.targets:
                if isinstance(binding, ast.Name):
                    aliases[-1].discard(binding.id)
                    if is_alias:
                        aliases[-1].add(binding.id)
            self.generic_visit(node)

        def visit_Call(self, node):
            func = node.func
            name = (
                func.id if isinstance(func, ast.Name)
                else func.attr if isinstance(func, ast.Attribute) else ""
            )
            if name == target or name in aliases[-1]:
                found.append((".".join(stack) or "<module>", node))
            self.generic_visit(node)

    Visitor().visit(parse(source))
    return found


def _call_sites(target: str):
    for path in _sources():
        source = path.read_text(encoding="utf-8")
        if target not in source:
            continue
        for qualname, node in _calls(source, target):
            yield path, source, f"{path.relative_to(REPO).as_posix()}::{qualname}", node


def _expression(source: str, node: ast.Call, index: int, keyword: str) -> str:
    if len(node.args) > index:
        return " ".join((ast.get_source_segment(source, node.args[index]) or "").split())
    for kw in node.keywords:
        if kw.arg == keyword:
            return " ".join((ast.get_source_segment(source, kw.value) or "").split())
    # Conditional receipt writers pass status only to the ordinary writer via
    # **(... if never_admitted else {"status": STATUS_FAILED}). Inspect the
    # actual expressions; a wrapper must not disappear from the inventory.
    expanded = []
    for kw in node.keywords:
        if kw.arg is None:
            for mapping in ast.walk(kw.value):
                if isinstance(mapping, ast.Dict):
                    for key, value in zip(mapping.keys, mapping.values):
                        if isinstance(key, ast.Constant) and key.value == keyword:
                            expanded.append(" ".join((ast.get_source_segment(source, value) or "").split()))
    return " | ".join(sorted(set(expanded)))


def _function_source(path: pathlib.Path, qualname: str) -> str:
    """The source of one function, addressed by its lexical qualname."""
    source = path.read_text(encoding="utf-8")
    wanted = qualname.split(".")
    node: ast.AST = ast.parse(source)
    for name in wanted:
        for child in ast.iter_child_nodes(node):
            if isinstance(
                child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef),
            ) and child.name == name:
                node = child
                break
        else:  # pragma: no cover - a missing qualname fails the caller's assert
            return ""
    return ast.get_source_segment(source, node) or ""


# ---------------------------------------------------------------------------
# C7 — terminal-writer inventory
# ---------------------------------------------------------------------------


def test_c7_the_set_of_terminal_status_writers_equals_the_manifest():
    """C7: ~24 writers reach the ONE terminal primitive, and nine of them
    discard its return value, so none of them can know it lost a race. The
    monotonic reducer under the per-file lock is what makes that safe. Nothing
    asserted the writer SET, so an extraction could add writer #37 unnoticed —
    this is that assertion.
    """
    live: dict[tuple[str, str], str] = {}
    for _path, source, identity, node in _call_sites("write_task_result"):
        expression = _expression(source, node, 2, "status")
        if expression in _NON_TERMINAL_STATUS_EXPRESSIONS:
            continue
        live[(identity, expression)] = (
            "terminal" if any(token in expression for token in _TERMINAL_TOKENS)
            else "dynamic"
        )

    added = sorted(set(live) - set(TERMINAL_WRITERS))
    removed = sorted(set(TERMINAL_WRITERS) - set(live))
    assert not added, (
        "a NEW terminal-status writer appeared; add it to TERMINAL_WRITERS with "
        f"its reason, or route it through an existing owner: {added}"
    )
    assert not removed, (
        "a terminal-status writer named in TERMINAL_WRITERS is gone (moved or "
        f"retired) — update the manifest row in the same commit: {removed}"
    )
    assert live == TERMINAL_WRITERS


# ---------------------------------------------------------------------------
# C8 — settle-owner inventory
# ---------------------------------------------------------------------------


def test_c8_settle_intent_has_exactly_the_documented_callers():
    """C8: the intent settle is claimed to have four owners, exactly one of
    which may settle a `scope=cascade` row. Both halves are asserted, because
    a naive relocation that adds a fifth caller — or copies the cascade flag —
    breaks the exclusivity the cascade summary depends on."""
    live: dict[str, bool] = {}
    for _path, source, identity, node in _call_sites("settle_intent"):
        if identity.startswith("ouroboros/cancel_intents.py::"):
            continue  # the definition module: its own name, not a call site
        live[identity] = (
            _expression(source, node, 99, "allow_cascade_scope") == "True"
        )

    assert live == SETTLE_INTENT_CALLERS, live
    assert sum(1 for flag in live.values() if flag) == 1, (
        "exactly one caller may settle a cascade scope: the postcondition"
    )
    assert [identity for identity, flag in live.items() if flag] == [
        "supervisor/task_lifecycle.py::cancel_task_by_id",
    ]


def test_c8_the_cascade_scope_guard_is_enforced_inside_the_locked_mutate():
    """Why the count above is sufficient: the refusal is atomic against the
    CURRENT durable row, so a stale claim snapshot cannot settle a scope that
    was widened mid-flight — the caller list is a guard, not the mechanism."""
    body = _function_source(REPO / "ouroboros" / "cancel_intents.py", "settle_intent")
    mutate = body[body.index("def _mutate("):]
    assert "allow_cascade_scope" in mutate and "SCOPE_CASCADE" in mutate


# ---------------------------------------------------------------------------
# C9 — owed-before-settle, restated as the two contracts implemented
# ---------------------------------------------------------------------------


def test_c9_the_natural_path_owes_before_the_durable_result_write():
    """Contract 1 (already pinned at tests/test_gate_round3_fixes.py:451, kept
    here so the pair reads as one rule): on the ordinary completion path the
    owed row is registered BEFORE the result is persisted, so a crash in the
    window leaves a row the boot replay delivers."""
    body = _function_source(
        REPO / "ouroboros" / "agent_task_pipeline.py", "emit_task_results")
    assert body
    assert body.index("register_final_answer_owed(") < body.index("_store_task_result("), (
        "the owed registration must precede the durable result write"
    )


@pytest.mark.parametrize("module, qualname", [
    ("supervisor/task_lifecycle.py", "_finish_captured_running"),
    ("supervisor/cancel_publication.py", "_finalize_cancel_intent_on_miss"),
    ("supervisor/task_lifecycle.py", "cancel_task_by_id"),
])
def test_c9_every_cancelled_settle_is_preceded_by_an_owed_registration(module, qualname):
    """Contract 2: on the cancel lanes the order is write -> owe -> SETTLE.

    The invariant is owed-before-SETTLE, not owed-before-write, and on these
    lanes it is the stronger one: an owed registration that could not be made
    durable leaves the intent OPEN for the watchdog instead of closing the
    cancellation. Checked per SETTLE CALL, and only for the calls that publish a
    real cancellation: a `not_found` settle (the task never existed) and the
    `already_settled` branches have nothing of their own to deliver — the
    already-settled lanes still deliver first, which the ordering below shows.
    """
    source = (REPO / module).read_text(encoding="utf-8")
    owe_lines: list[int] = []
    for call in _OWE_CALLS + ("_deliver_on_miss", "deliver_cascade_summary"):
        owe_lines.extend(node.lineno for qual, node in _calls(source, call)
                         if qual == qualname or qual.endswith(f".{qualname}"))
    settles = [
        (node.lineno, _expression(source, node, 99, "outcome"))
        for target in ("_settle_intent", "_settle_or_reopen_intent", "settle_intent")
        for qual, node in _calls(source, target)
        if qual == qualname or qual.endswith(f".{qualname}")
    ]
    assert settles, f"{module}::{qualname} settles no intent — retarget this row"
    assert owe_lines, f"{module}::{qualname} registers nothing as owed"
    for lineno, outcome in settles:
        if outcome not in ('"cancelled"', "'cancelled'"):
            continue  # not_found / already_settled: nothing of its own to deliver
        assert any(owe < lineno for owe in owe_lines), (
            f"{module}::{qualname}:{lineno} settles a CANCELLED outcome with no "
            "owed registration before it"
        )


def test_c9_the_registration_failure_rule_is_the_one_shared_helper():
    """The uniform GR4-1 rule behind contract 2: an owed row that could not be
    written releases the claim and leaves the intent OPEN, in ONE helper."""
    body = _function_source(
        REPO / "supervisor" / "cancel_publication.py", "_settle_or_reopen_intent")
    assert body
    assert "_release_intent_claim" in body and "_settle_intent" in body, (
        "the helper owns both outcomes: settle when owed, reopen when not"
    )
    callers = {
        identity for _p, _s, identity, _n in _call_sites("_settle_or_reopen_intent")
        if not identity.startswith("supervisor/cancel_publication.py::_settle_or_reopen")
    }
    assert callers, "the helper is actually used"
    assert callers <= {
        "supervisor/cancel_publication.py::_finalize_cancel_intent_on_miss",
        "supervisor/task_lifecycle.py::cancel_task_custody",
        "supervisor/task_lifecycle.py::_finish_captured_running",
    }, callers


def test_c9_the_lanes_that_owe_nothing_are_an_enumerated_list():
    """C9's third part: "owed before settle" does not mean "every terminal owes
    something". These lanes terminalize a task with nothing to deliver, by
    design — the list is checked in so a lane that STARTS owing something, or a
    new silent lane, shows up as a diff."""
    for identity, reason in NO_DELIVERABLE_LANES.items():
        module, qualname = identity.split("::")
        body = _function_source(REPO / module, qualname)
        assert body, f"{identity} not found — retarget this row"
        assert reason
        present = [call for call in _OWE_CALLS if f"{call}(" in body]
        assert present == [], (
            f"{identity} now registers an owed delivery ({present}); either it "
            "gained a deliverable answer (move it out of this list and pin the "
            "ordering) or the call is misplaced"
        )


# ---------------------------------------------------------------------------
# C10 — split-drive root inventory
# ---------------------------------------------------------------------------


def test_c10_a_child_drive_is_never_set_without_its_budget_drive_root():
    """C10, the invariant the two tests above ride on: every production site
    that points a task's `drive_root` at a child drive sets `budget_drive_root`
    to the canonical root in the same block. A site that set one without the
    other WOULD write intents onto the child drive, where no supervisor reader
    looks."""
    for module in ("ouroboros/gateway/tasks.py", "supervisor/worker_promotion.py"):
        source = (REPO / module).read_text(encoding="utf-8")
        for index, line in enumerate(source.splitlines()):
            if 'task["drive_root"] = str(child_drive' not in line:
                continue
            window = "\n".join(source.splitlines()[index:index + 4])
            assert "budget_drive_root" in window, f"{module}:{index + 1}\n{window}"


def test_terminal_inventory_sees_conditional_writers_without_leaking_aliases():
    source = '''
def refusal():
    writer = receipt_first if never_admitted else write_task_result
    writer(root, tid, **({} if never_admitted else {"status": STATUS_FAILED}))
    def nested(writer):
        writer(root, tid, "not-a-result-writer")
    writer = unrelated
    writer(root, tid, "not-a-result-writer")
def sibling():
    writer(root, tid, "not-a-result-writer")
    write_task_result(root, tid, status=status)
'''
    found = _calls(source, "write_task_result")
    assert [(qualname, _expression(source, node, 2, "status")) for qualname, node in found] == [
        ("refusal", "STATUS_FAILED"), ("sibling", "status"),
    ]
