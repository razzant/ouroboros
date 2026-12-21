"""Focused, keyless Ubuntu evidence; raw test output stays on the runner."""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from urllib.parse import urlsplit


# (safe_test command deadline, per-test deadline), in seconds.
LIMITS = {
    'affected': (2400, 300), 'contracts': (840, 600), 'size': (1560, 900),
    'context': (2100, 300), 'cost': (480, 300), 'cost-live': (1020, 300),
    'node': (240, 300), 'browser': (540, 300),
}
ENGINES = ('chromium', 'webkit')
BROWSER = ('tests/test_delegated_activity_browser.py::'
           'test_delegated_rows_live_reconnect_reload_root_child_source_and_final_gap')
CONTRACTS = tuple(f'tests/test_{name}.py' for name in (
    'contracts', 'gateway_parity', 'card_row_plumbing', 'events_extraction', 'domain_manifest',
    'domain_report', 'architecture_facts', 'docs_sync', 'two_part_brief', 'test_environment',
    'cancel_protocol_inventory_s6', 'executor_inventory', 'packaging_sync', 'host_message_voice',
))
NEIGHBORS = tuple(f'tests/test_{name}.py' for name in (
    'agent_note_routing', 'terminal_host_notice', 'terminal_replay_dispatch', 'server_shutdown',
    'event_delivery_scope', 'task_room_rule', 'delivery_contention', 'delivery_replay_membership',
    'census_card_facts', 'event_bus_drain', 'supervisor_loop_events_batch', 'supervisor_event_consumers',
    'display_projections', 'supervisor_load_row', 'jsonl_rotation_failures', 'message_bus', 'dialogue_store',
    'dialogue_retry', 'direct_chat_turn_owner_control', 'cancel_terminal_delivery', 'stop_completion_wins_delivery',
    'task_event_cursor', 'task_http_custody', 'restart_completion', 'queue_lock_io_inventory',
    'shutdown_signal_1142', 'launcher_bootstrap_custody', 'process_custody_stop', 'delegated_activity_source',
    'delegated_activity_identity', 'idle_observation', 'finalization_timing', 'agent_task_pipeline',
    'task_result_monotonic', 'task_result_schema_quarantine',
))
WHOLE_WITNESSES = ('tests/test_event_priority.py', 'tests/test_task_events_progress_hold.py',
                   'tests/test_task_events_sse.py', 'tests/test_unanswered_owner_mail.py',
                   'tests/test_history_tool_carriers.py', 'tests/test_task_tool_metrics.py',
                   'tests/test_completion_legacy_replay.py')
CLOSURE = 'tests/test_progress_delivery.py::test_taskless_delivery_scope_survives_a_rollback_of_unrelated_progress'
COST_CASE = 'tests/test_cost_contract.py::test_b4_owner_message_on_a_warm_process_is_flat[k30]'
# Only these exact source-backed parameter IDs may leave the runner. In particular,
# never export a suffix from a matching test family or from a reported fixture value.
FIXED_AFFECTED = tuple(f'tests/{name}[{tag}]' for name, tags in (
    ('test_progress_intake.py::test_wrong_acceptance_does_not_enter_mail_and_an_exact_source_still_resolves',
     ('wrong_sender', 'unproved_row')),
    ('test_task_events_progress_hold.py::test_write_opens_and_closes_during_first_frame_without_flipping_chat_order',
     ('GET', 'POST')),
    (CLOSURE.removeprefix('tests/'),
     ('taskless-notice-ordinary-put', 'taskless-notice-replay-put',
      'terminal-lineage-unknown-ordinary-put', 'terminal-lineage-unknown-replay-put')),
    ('test_startup_terminal_files.py::test_periodic_bulk_work_does_not_block_drain_or_duplicate_sweep',
     ('False', 'True')),
    ('test_terminal_host_notice.py::test_open_custody_is_its_own_card_row_live_and_on_history_replay',
     ('with_host_notice', 'custody_only')),
    ('test_prestart_storage_wait.py::test_a_pooled_worker_judges_a_fresh_turn_at_the_spent_budget_before_its_context',
     ('paid_route', 'free_route', 'funded')),
    ('test_progress_writer.py::test_child_ending_follows_its_exact_held_answer',
     ('restart-after-ack-host_notice', 'restart-ack-in-recovery-host_notice')),
    ('test_owner_relay.py::test_an_authored_stop_waits_one_round_for_files_decided_after_it',
     ('stop_drain', 'closing_drain', 'never')),
    ('test_owner_relay.py::test_round_top_mail_holds_a_ready_selection_only_for_context_it_showed',
     ('stop-files', 'stop-note')),
    ('test_direct_chat_turn_owner_control.py::test_room_final_result_reaches_only_its_live_text_turns_once',
     ('duplicate', 'mailbox_refused', 'transport_refused')),
    ('test_store_activation.py::test_restart_census_holds_store_transfer_until_the_supervisor_writer_exits',
     ('switch', 'reset')),
    ('test_progress_shutdown.py::test_stop_after_dequeue_stamp_never_enters_the_final_sender',
     ('restart', 'busy-registry', 'spent-grace', 'panic')),
) for tag in tags)
BROWSER_CASES = tuple(f'{BROWSER}[{engine}]' for engine in ENGINES)
PUBLIC_CASES = frozenset((*FIXED_AFFECTED, *BROWSER_CASES, COST_CASE))
# These named neighboring cases supplement the entire progress, SSE and priority modules.
AFFECTED = tuple(f'tests/{item}' for item in (
    'test_owner_relay.py::test_a_finish_chosen_before_its_files_were_decided_is_held_at_the_next_round_top_once',
    'test_owner_relay.py::test_a_hard_rail_met_at_the_stops_drain_keeps_its_forced_end_over_files_decided_there',
    'test_cancel_terminal_delivery.py::test_unsent_receipts_and_new_stop_episodes_do_not_inherit_delivery',
    'test_event_bus_drain.py::test_a_raise_out_of_the_pass_restores_the_unserved_tail',
    'test_terminal_host_notice.py::test_a_failed_answer_send_stays_owed_and_owes_no_second_row',
    'test_event_priority.py::test_project_closure_without_task_id_waits_only_for_unattributed_progress',
    'test_project_closure.py::test_closing_a_project_makes_its_note_the_rooms_page_and_links_its_own_notice_by_its_delivery',
    'test_agent_note_routing.py::test_main_routing_knows_whether_a_connector_sent_the_words',
    'test_agent_note_routing.py::test_a_project_note_stays_out_of_main_live_and_after_a_reload',
    'test_delivery_contention.py::test_capture_wait_uses_the_slice_and_a_restart_replays_only_its_receipt',
    'test_dialogue_retry.py::test_a_drained_narration_restores_its_card_line_and_a_blocked_head_holds_back_no_card_line',
    'test_store_task_cards.py::test_a_refused_line_stays_owed_newest_only_and_a_pass_writes_it_without_waiting',
    'test_store_task_cards.py::test_a_stale_whole_document_write_never_regresses_a_card_and_an_import_creates_the_row',
    'test_census_card_facts.py::test_unstored_narration_and_missing_task_never_create_display_truth',
    'test_task_event_cursor.py::test_the_cli_follows_cut_passes_and_a_dropped_connection_over_tcp',
    'test_task_event_cursor.py::test_reconnect_gets_fresh_terminal_result_without_replaying_consumed_logs',
    'test_idle_observation.py::test_pending_observation_defers_attention_but_only_folded_progress_resolves',
    'test_idle_observation.py::test_spawned_call_behind_real_manager_backlog_reaches_the_same_idle_owner',
    'test_terminal_replay_dispatch.py::test_blocked_required_history_consumes_no_replay_entry',
    'test_terminal_replay_dispatch.py::test_sent_receipt_repair_at_cap_never_resends_or_spends',
    'test_terminal_replay_dispatch.py::test_stale_replay_cannot_send_or_reopen_retired_debt',
    'test_event_bus_drain.py::test_drain_and_restore_ride_the_real_manager_proxy',
    'test_event_delivery_scope.py::test_busy_progress_keeps_its_sequence_age_and_final_barriers_after_handoff',
    'test_delivery_contention.py::test_required_append_returns_to_control_and_duty_finishes_off_consumer',
    'test_delivery_contention.py::test_required_uncertain_commit_does_not_duplicate_its_durable_row',
    'test_packaged_runtime_and_lifecycle.py::test_supervisor_grace_toast_is_not_the_task_answering_it',
    'test_task_room_rule.py::test_direct_delegated_progress_follows_a_binding_written_after_first_delivery',
    'test_task_room_rule.py::test_a_task_addressed_send_reads_its_room_within_one_slice_and_names_contention_typed',
    'test_jsonl_rotation_failures.py::test_rotation_oserror_keeps_real_supervisor_dispatching',
    'test_store_activation.py::test_restart_census_holds_store_transfer_until_the_supervisor_writer_exits',
    'test_server_shutdown.py::test_signal_handler_does_not_wait_for_the_running_supervisors_inbox',
    'test_shutdown_signal_1142.py::test_group_sigterm_reaches_terminal_custody_without_a_false_supervisor_alarm',
    'test_launcher_bootstrap_custody.py::test_cold_launcher_panic_stops_real_bootstrap_root_and_child',
    'test_server_control_panic_daemon.py::test_indexed_stop_never_holds_panic_exit',
    'test_exit_does_not_admit.py::test_the_manual_restart_shape_attaches_and_replays_nothing',
    'test_process_custody_stop.py::test_stop_ledgered_process_ends_detached_harness_children',
    'test_finalization_timing.py::test_selected_answer_crosses_pause_and_restart_without_a_replacement_round',
    'test_finalization_timing.py::test_rolled_back_send_keeps_retry_and_timing_failure_cannot_block_receipt',
    'test_finalization_timing.py::test_answer_reaches_the_chat_while_the_store_is_blocked_and_the_card_follows',
    'test_finalization_timing.py::test_final_answer_discloses_own_custody_before_annotation_and_keeps_failed_put_debt',
    'test_agent_task_pipeline.py::test_emit_task_results_queues_restart_after_final_events',
    'test_agent_task_pipeline.py::test_direct_typed_routing_delivers_nonempty_final_and_keeps_receipt_metadata',
    'test_agent_task_pipeline.py::test_task_done_carries_the_custody_debt_list_the_row_holds',
    'test_agent_task_pipeline.py::test_lineage_child_without_delegation_role_cannot_run_global_post_task',
    'test_task_result_monotonic.py::test_terminal_enrichment_cannot_adopt_a_historical_result',
    'test_task_result_monotonic.py::test_legacy_cancel_latch_yields_to_natural_completion',
    'test_task_result_schema_quarantine.py::test_unstamped_history_is_quarantined_not_converted',
    'test_task_result_schema_quarantine.py::test_rollback_a_stamped_row_reads_unchanged_under_an_n_minus_1_reader',
    'test_task_result_authority_fields.py::test_legacy_full_and_combined_source_shapes_are_unchanged',
    'test_terminal_provenance.py::test_terminal_projection_preserves_model_and_legacy_but_receipts_host_salvage',
    'test_terminal_file_boundary.py::test_unknown_legacy_frame_uses_current_durable_result',
    'test_terminal_truth_projection.py::test_open_and_legacy_canonical_results_keep_provisional_child_overlay',
    'test_terminal_truth_projection.py::test_terminal_truth_is_stable_before_and_after_physical_copyback',
    'test_terminal_card_delivery_states.py::test_a_new_owed_primary_is_not_masked_by_an_older_delivered_receipt',
    'test_terminal_card_delivery_states.py::test_an_unreadable_registry_publishes_the_card_instead_of_hiding_it',
    'test_terminal_card_delivery_states.py::test_the_task_done_frame_carries_the_delivery_its_card_records',
    'test_terminal_card_delivery_states.py::test_a_restart_between_the_acknowledgement_and_the_marker_keeps_the_receipt_until_the_card_states_it',
    'test_terminal_projection_archive_bound.py::test_the_delivery_ack_settles_a_card_held_behind_its_answer',
    'test_restart_saved_work.py::test_legacy_return_keeps_nested_progress_before_ancestor_delivery',
    'test_store_switch_notice.py::test_supervisor_wires_switch_notice_after_publication_and_bus_initialization',
    'test_gateway_history.py::test_completion_gist_is_short_on_cards_room_rows_and_live_frames',
))
INHERITED_STOP = tuple(f'tests/{item}' for item in (
    'test_cancel_custody.py::test_project_stop_over_winding_down_result_replays_one_system_receipt',
    'test_cancel_custody.py::test_miss_lane_owes_only_one_receipt_with_the_physical_answer_after_retry',
    'test_presence_owner_stop.py::test_wrap_up_recovery_respects_presence_final_address',
    'test_startup_terminal_files.py::test_wrap_up_boot_waits_for_ordinary_root_copyback_before_owing_final',
))
SIZE = ('tests/test_repo_health_smoke.py::test_checked_in_manifest_generator_check_is_exact',
        'tests/test_smoke.py::test_size_ratchet_manifest_matches_live_tree',
        'tests/test_smoke.py::test_size_ratchet_transition_against_explicit_base',
        *(f'tests/test_reference_book_budgets.py::test_a_change_does_not_grow_{name}'
          for name in ('the_body_map', 'bible_or_the_prompts', 'first_request_low_max', 'first_request_nano')))
COSTS = {'cost': ['tests/test_cost_contract.py'], 'cost-live': ['tests/test_cost_live_set.py']}
CONTRACT_WITNESSES = tuple(f'tests/{name}' for name in (
    'test_contracts.py::test_chat_outbound_declares_progress_meta_keys_used_by_runtime',
    'test_host_message_voice.py::test_every_host_row_type_sits_in_one_closed_class_with_its_counted_sites',
    'test_two_part_brief.py::test_eighty_five_files_cost_the_git_processes_of_two',
    'test_test_environment.py::test_pytest_cache_belongs_to_session_boundary',
    'test_test_environment.py::test_every_pytest_process_takes_a_short_sibling_session_root',
    'test_test_environment.py::test_boundary_is_established_before_runtime_imports_in_nested_collection',
    'test_cancel_protocol_inventory_s6.py::test_c7_the_set_of_terminal_status_writers_equals_the_manifest',
    'test_cancel_protocol_inventory_s6.py::test_c9_the_natural_path_owes_before_the_durable_result_write',
    'test_cancel_protocol_inventory_s6.py::test_c9_every_cancelled_settle_is_preceded_by_an_owed_registration',
    'test_cancel_protocol_inventory_s6.py::test_c9_the_lanes_that_owe_nothing_are_an_enumerated_list',
    'test_executor_inventory.py::test_every_reference_to_a_door_is_named_and_every_row_still_exists',
    'test_executor_inventory.py::test_an_owner_message_starts_no_turn_in_this_process',
))
TEST_MODULE = re.compile(r'tests/(?:[A-Za-z0-9_.-]+/)*test_[A-Za-z0-9_.-]+\.py')
NODE_MODULE = re.compile(r'web/tests/[A-Za-z0-9_.-]+\.test\.js')
STATIC_NODE = re.compile(TEST_MODULE.pattern + r'(?:::[A-Za-z_][A-Za-z0-9_]*)*')
NODE = tuple(f'web/tests/{name}.test.js' for name in (
    'progress_narration_voice', 'host_message_voice', 'chat_card_row_placement', 'chat_reconnect_history',
    # cancel_run and older_ending_live_card watch the stop-authority and live-card
    # ending surfaces this candidate moves in the chat front end.
    'cancel_run', 'older_ending_live_card', 'chat_history_integration', 'chat_activity_block',
))
# The single explicitly accounted changed support under web/tests/: the shared chat DOM
# fixture, whose includeTimelineText painter now mirrors data-* attributes in dataset.
# Admission is by exact path and the exact reviewed blob pair (parent blob -> candidate
# blob); any other bytes at that path, and any other changed support, still refuses. The
# switch names the installDom option that turns the changed path on: whenever the fixture
# changes, every node test module mentioning that option joins the node lane, a changed
# support path that no module switches on refuses, and a non-test helper switching it on
# is an unreviewed path into the fixture.
SUPPORT = {
    'web/tests/chat_dom_fixture.js': {
        'switch': 'timelineText',
        'base_blob': 'aa078cf5375d1ad156d2d7d91f9b0b3d4127fa13',
        'tip_blob': 'e0fc45df23c8f63588a1e7a792d92d22e4b73115',
    },
}
# The one accounted Node skip: the COLD_RECEIPT_PROJECTION opt-in in
# chat_card_row_placement.test.js needs a real endpoint's bounded receipt selection,
# which a keyless runner neither supplies nor fakes. The lane records this single skip
# by its exact source name and refuses every other skip, every todo, every cancellation
# and an empty or all-failing selection instead of passing them silently.
NODE_EXPECTED_SKIP = 'cold bounded receipt history renders canonical truth in a new Chat'
# The 21 checks moved whole from the retired progress_{retry,store} modules into the
# dialogue family; the candidate holds each by its exact source name.
MOVED = (
    *(f'tests/test_dialogue_retry.py::{name}' for name in (
        'test_barrier_and_exact_reader_use_only_their_own_ids_and_store',
        'test_committed_duplicate_bytes_do_not_collapse_two_distinct_offers',
        'test_legacy_progress_has_a_fixed_cut_and_an_exact_physical_claim',
        'test_overflow_keeps_the_physically_writing_debt',
        'test_proven_storage_refusal_keeps_the_head_until_recovery',
        'test_refused_head_yields_until_next_tick_but_explicit_drain_wakes',
        'test_refused_row_cannot_poison_the_next_offer',
        'test_related_legacy_progress_waits_and_remains_idempotent_while_card_uses_slot_receipt',
        'test_unknown_commit_is_not_replayed_after_a_failed_readback',
    )),
    *(f'tests/test_dialogue_store.py::{name}' for name in (
        'test_a_failed_readback_leaves_the_outcome_unknown_and_writes_once',
        'test_a_held_writer_is_proven_acquisition_contention',
        'test_a_lease_refusal_keeps_its_own_reason',
        'test_a_refused_body_is_body_and_not_stored',
        'test_an_error_before_the_write_propagates_unchanged',
        'test_an_unconfirmed_commit_is_read_back_once_at_its_position',
        'test_another_row_at_the_position_is_no_effect',
        'test_commit_refusal_is_retryable_only_for_storage',
        'test_one_attempt_returns_its_receipt_with_no_live_frame_and_no_match',
        'test_only_sqlites_own_lock_refusal_is_proven_contention',
        'test_required_chat_cold_header_refusal_proves_no_effect_before_the_lease',
        'test_required_chat_preserves_the_transactions_rollback_proof',
    )),
)


class PlanError(ValueError):
    def __init__(self, message, missing=()):
        super().__init__(message)
        self.missing = sorted({public_node(t) for t in missing if is_public_label(public_node(t))})


def need(condition, message):
    if not condition:
        raise PlanError(message)


def git(*args):
    return subprocess.check_output(['git', '--no-optional-locks', *args], stderr=subprocess.DEVNULL)


def paths(raw):
    return {os.fsdecode(p) for p in raw.split(b'\0') if p}


def test_path(target):
    return target.split('::', 1)[0]


def plain_node(node):
    return node.split('[', 1)[0]


def public_node(node):
    return node if node in PUBLIC_CASES else plain_node(node)


def is_public_label(node):
    return node in PUBLIC_CASES or STATIC_NODE.fullmatch(node) or NODE_MODULE.fullmatch(node)


def matches(node, target):
    return node == target or target not in PUBLIC_CASES and node.startswith((target + '::', target + '['))


def blob_id(revision, path):
    """Exact blob identity of a support path at a commit, or of the working file."""
    if revision is not None:
        for row in git('ls-tree', revision, '--', path).splitlines():
            fields = row.split(b'\t', 1)
            if (len(fields) == 2 and fields[1] == path.encode()
                    and fields[0].startswith((b'100644 blob ', b'100755 blob '))):
                return fields[0].rsplit(b' ', 1)[1].decode('ascii')
        raise PlanError(f'changed support path is not a plain tracked file: {path}')
    file = Path(path)
    if not file.is_file():
        raise PlanError(f'changed support path is not a readable working file: {path}')
    data = file.read_bytes()
    return hashlib.sha1(f'blob {len(data)}\0'.encode('ascii') + data).hexdigest()


def select(targets):
    targets = set(targets)
    return sorted(t for t in targets if '::' not in t or test_path(t) not in targets)


def literal(path, key):
    for row in ast.parse(Path(path).read_bytes()).body:
        if isinstance(row, ast.Assign) and any(isinstance(t, ast.Name) and t.id == key for t in row.targets):
            return ast.literal_eval(row.value)
    raise PlanError(f'policy constant absent: {path}::{key}')


def static_tests(path, tree):
    """Derive the selected source names from this candidate, not from historical node IDs."""
    found = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name.startswith('Test'):
            found.update(static_tests(f'{path}::{node.name}', node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test_'):
            found.add(f'{path}::{node.name}')
        elif isinstance(node, ast.ImportFrom):
            found.update(f'{path}::{name}' for a in node.names
                         if (name := a.asname or a.name).startswith('test_'))
    return {name for name in found if STATIC_NODE.fullmatch(name)}


def partition(ordinary, witnesses):
    # A file has one ordinary lane, even when a second selection asks for one case in it.
    owner, selections = {}, defaultdict(set)
    targets, required = {k: [] for k in ordinary}, {k: [] for k in ordinary}
    for lane, values in ordinary.items():
        for target in values:
            path = test_path(target)
            owner.setdefault(path, lane)
            selections[path].add(target)
    for path, values in sorted(selections.items()):
        targets[owner[path]].extend(select(values))
    for group in witnesses.values():
        for witness in group:
            required[owner[test_path(witness)]].append(witness)
    return targets, {lane: sorted(set(names)) for lane, names in required.items()}


def inventory(base, tip=None):
    tree = (tip,) if tip else ()
    scope = ('--', 'tests/', 'web/tests/')
    need(not git('diff', '--no-ext-diff', '--no-renames', '-z', '--diff-filter=D', '--name-only', base, *tree, *scope),
         'removed test/support path; inspect the surviving coverage')
    changed = paths(git('diff', '--no-ext-diff', '--no-renames', '-z', '--name-only', base, *tree, *scope))
    if not tip:  # Local inspection also includes not-yet-tracked tests in the integration copy.
        changed |= paths(git('ls-files', '-z', '--others', '--exclude-standard', *scope))
    py = {p for p in changed if TEST_MODULE.fullmatch(p)}
    js = {p for p in changed if NODE_MODULE.fullmatch(p)}
    support = {p for p in changed if p in SUPPORT}
    # The recorded producer clock advanced once in five cases. Bind both exact
    # fixture blobs here and require the full producer replay in the affected lane.
    gallery = 'tests/fixtures/card_gallery.json'
    if gallery in changed:
        need(blob_id(base, gallery) == 'b50678885752620bc6dd66dabd4956dc94e01b41'
             and blob_id(tip, gallery) == 'bf877a690e4e29efedd47924393525eca67c388e',
             'unreviewed card gallery recording')
        support.add(gallery)
    need(py and changed == py | js | support, 'no changed Python tests or changed support requires explicit selection')
    for path in sorted(support - {gallery}):
        need(blob_id(base, path) == SUPPORT[path]['base_blob']
             and blob_id(tip, path) == SUPPORT[path]['tip_blob'],
             'a changed support path differs from its reviewed blob pair')
    need(not py.intersection([test_path(BROWSER), *COSTS['cost'], *COSTS['cost-live']]),
         'a changed opt-in module needs an explicit review of its selection')
    rules = literal('scripts/post_merge_check.py', 'SIZE_DECLARATIONS')
    size = paths(git('grep', '-lz', '-E', *(('--untracked',) if not tip else ()),
                     *(a for rx in rules for a in ('-e', rx)), '--', 'tests/'))
    size = sorted(p for p in size if TEST_MODULE.fullmatch(p))
    context = select(literal('scripts/context_gate.py', 'TESTS'))
    need(all(STATIC_NODE.fullmatch(t) for t in context), 'context scope has a non-static test selector')

    work_names = {}

    def source_names(path):
        f = Path(path)
        if (f.is_absolute() or '..' in f.parts or not f.is_file()
                or any(p.is_symlink() for p in (f, *f.parents))):
            raise PlanError(f'not a regular source path: {path}', [path])
        if f.suffix == '.py' and path not in work_names:
            try:
                work_names[path] = static_tests(path, ast.parse(f.read_bytes(), feature_version=(3, 10)))
            except SyntaxError:
                raise PlanError(f'Python 3.10 test source does not parse: {path}', [path]) from None
        return work_names.get(path, set())

    inherited_stop = {}
    for case in INHERITED_STOP:
        path = test_path(case)
        entry = git('ls-tree', '-z', base, '--', path)
        need(not entry or entry.startswith((b'100644 blob ', b'100755 blob ')), 'non-file node at a stop-custody base path')
        parent_has = bool(entry) and case in static_tests(path, ast.parse(git('show', f'{base}:{path}')))
        tip_has = Path(path).exists() and case in source_names(path)
        if parent_has and not tip_has:
            raise PlanError('candidate lost a stop-custody base witness', [case])
        inherited_stop[case] = {'parent': parent_has, 'candidate': tip_has}

    progress = {p.as_posix() for p in Path('tests').glob('test_progress*.py')}
    need(progress, 'progress test family unavailable')
    whole = sorted(progress | set(WHOLE_WITNESSES) | {'tests/test_card_gallery_fixture.py'})
    all_whole_tests = set()
    for path in whole:
        names = source_names(path)
        if not names:
            raise PlanError('required whole test module has no identifiable tests', [path])
        all_whole_tests.update(names)
    witness = {
        'affected': [*AFFECTED, *FIXED_AFFECTED, CLOSURE, *MOVED, *sorted(all_whole_tests),
                     *(case for case, info in inherited_stop.items() if info['candidate'])],
        'contracts': CONTRACT_WITNESSES, 'context': ['tests/test_generated_inventories.py'],
    }
    ordinary_paths = {'contracts': CONTRACTS, 'affected': py | set(NEIGHBORS) | set(whole)
                      | {plain_node(s) for s in witness['affected']}, 'context': context}
    targets, required = partition(ordinary_paths, witness)
    required.update({'size': list(SIZE), 'cost': [COST_CASE],
                     'cost-live': ['tests/test_cost_live_set.py::test_the_live_set_was_really_there'],
                     'browser': list(BROWSER_CASES)})
    users = set()
    for path, spec in SUPPORT.items():
        if path in support:
            users |= {p.as_posix() for p in Path('web/tests').glob('*.test.js')
                      if spec['switch'].encode() in p.read_bytes()}
            helpers = {p.as_posix() for p in Path('web/tests').glob('*.js')
                       if not p.name.endswith('.test.js') and p.as_posix() != path
                       and spec['switch'].encode() in p.read_bytes()}
            if helpers:
                raise PlanError('a non-test helper switches on a changed support path', sorted(helpers))
    need(not (support - {gallery}) or users, 'a changed support path is switched on by no test module')
    targets.update({'size': size, **COSTS, 'node': sorted(set(NODE) | js | users), 'browser': [BROWSER]})
    owners = defaultdict(list)
    for lane, chosen in targets.items():
        for path in {test_path(t) for t in chosen}:
            owners[path].append(lane)
    if overlap := sorted(path for path, lanes in owners.items() if len(lanes) != 1):
        raise PlanError('a test module belongs to two lanes; recheck the scope before execution', overlap)
    static, missing = {}, set()
    for lane, chosen in targets.items():
        need(chosen, f'empty selection: {lane}')
        selected = set()
        for target in chosen:
            names = source_names(test_path(target))
            selected.update(t for t in names if matches(t, target))
            if '::' in target and plain_node(target) not in names:
                missing.add(target)
        for target in required.get(lane, ()):
            if ('::' in target and plain_node(target) not in selected
                    or not any(matches(target, t) for t in chosen)):
                missing.add(target)
        static[lane] = sorted(selected)
    if missing:
        raise PlanError('static selection unavailable', missing)
    ordinary = literal('ouroboros/preflight_runner.py', 'LANE_EXCLUSION_EXPR')
    need(isinstance(ordinary, str) and set(ordinary.split(' and ')) == {f'not {m}' for m in (
        'integration', 'browser', 'ui_browser', 'ui_browser_docker', 'portable_detail', 'skill_smoke', 'size_ratchet',
    )}, 'default marker exclusions changed')
    return {'inherited_stop': inherited_stop, 'changed_tests': sorted(py | js), 'changed_support': sorted(support),
            'required_whole_files': whole, 'targets': targets, 'required': required, 'static': static,
            'ordinary': ordinary}


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def load(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def commit(revision):
    return git('rev-parse', '--verify', '--end-of-options', revision + '^{commit}').strip().decode('ascii')


def identity():
    need(sys.platform == 'linux' and os.environ.get('GITHUB_ACTIONS') == 'true'
         and os.environ.get('RUNNER_ENVIRONMENT') == 'github-hosted'
         and os.environ.get('GITHUB_RUN_ATTEMPT') == '1'
         and os.environ.get('GITHUB_EVENT_NAME') == 'push'
         and os.environ.get('GITHUB_REPOSITORY') == os.environ['QA_REPOSITORY']
         and os.environ.get('GITHUB_WORKFLOW_SHA') == os.environ['GITHUB_SHA'],
         'requires the admitted GitHub Ubuntu run')
    keys = {'candidate': 'QUAL_CANDIDATE', 'candidate_tree': 'QUAL_TREE', 'parent': 'QUAL_PARENT',
            'landing_5612': 'QUAL_5612', 'carrier_sha': 'GITHUB_SHA'}
    info = {key: os.environ[var] for key, var in keys.items()}
    need(all(re.fullmatch('[0-9a-f]{40}', value) for value in info.values()), 'incomplete Git identity')
    info['verifier_sha256'] = sha(Path(__file__).read_bytes())
    need(info['verifier_sha256'] == os.environ.get('QUAL_TOOL_SHA256'), 'verifier bytes differ')
    info['run_id'], info['run_attempt'] = os.environ['GITHUB_RUN_ID'], os.environ['GITHUB_RUN_ATTEMPT']
    need(re.fullmatch(r'[0-9]+', info['run_id']), 'missing run identity')
    info['ref'] = os.environ['GITHUB_REF']
    need(info['ref'] == 'refs/heads/' + os.environ['QA_BRANCH']
         and re.fullmatch(r'refs/heads/qa/3739-[a-z0-9-]+', info['ref']), 'wrong branch identity')
    return info


def check_checkout(info):
    need(git('rev-list', '--parents', '-n', '1', 'HEAD').strip().decode('ascii') ==
         f"{info['candidate']} {info['parent']}" and
         git('rev-parse', 'HEAD^{tree}').strip().decode('ascii') == info['candidate_tree'] and
         not git('status', '--porcelain', '-z', '--untracked-files=all'), 'candidate identity or clean checkout lost')


def case_facts(folder, lane, targets, witnesses, static, ident):
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.getcwd())
    try:
        from tests.ci_verdicts import final, journal_rows, expected_failures, observed_outcomes, valid
    finally:
        sys.path.pop(0)

    result, error = final(folder)
    try:
        with (folder / 'events.jsonl').open('rb') as stream:
            header = json.loads(stream.readline(128))
    except (OSError, ValueError):
        header = None
    journal_ok = (isinstance(header, dict) and header.get('event') == 'session'
                  and isinstance(header.get('session'), str) and bool(re.fullmatch('[0-9a-f]{32}', header['session'])))
    if not error and journal_ok and (result.get('github') != ident or result.get('session') != header['session']):
        journal_ok = False
    rows = (journal_rows(folder) or []) if journal_ok else []
    bound = not error and journal_ok and result.get('format') == 1
    begins = Counter(row['nodeid'] for row in rows if row.get('event') == 'start')
    ends = Counter(row['nodeid'] for row in rows if row.get('event') == 'finish')
    reports = result['reports'] if bound else [r for r in rows if r.get('event') == 'report' and valid(r)]
    cases = observed_outcomes(reports)
    main = [r for r in reports if not r.get('is_subtest')]
    phase = Counter((r['nodeid'], r['phase']) for r in main)
    xfails = expected_failures(reports)
    xpasses = {r['nodeid'] for r in main if r['phase'] == 'call' and r['outcome'] == 'passed'
               and isinstance(r.get('wasxfail'), str)}
    observed = {n: ('xfailed' if n in xfails else 'xpassed' if n in xpasses and f['outcome'] == 'passed'
                    else f['outcome']) for n, f in cases.items()}
    selected = result.get('selected_nodeids') if bound else None
    selected = selected if isinstance(selected, list) and all(isinstance(n, str) for n in selected) else None
    items = set(selected or ())
    settled = {n for n in observed if begins[n] == ends[n] == 1 and phase[n, 'setup'] == phase[n, 'teardown'] == 1
               and (observed[n] == 'skipped' or phase[n, 'call'] == 1)}
    passed = {n for n in items & settled if observed[n] == 'passed'}
    gaps = []
    if not bound:
        gaps.append('no final pytest export bound to this session and candidate')
    if (not selected or len(selected) != len(items) or len(selected) != result.get('tests_collected')
            or set(begins) != items or set(ends) != items or set(cases) != items
            or any(v != 1 for c in (begins, ends, phase) for v in c.values())
            or any(phase[n, part] != 1 for n in items for part in ('setup', 'teardown'))
            or any(observed.get(n) in {'passed', 'xpassed', 'xfailed'} and phase[n, 'call'] != 1 for n in items)):
        gaps.append('selection, lifecycle and phases do not reconcile')
    missing_targets = [t for t in targets if not any(matches(n, t) for n in items)]
    if missing_targets or any(not any(matches(n, t) for t in targets) for n in items):
        gaps.append('selected nodes differ from scoped targets')
    if bound and result.get('collection_skips'):
        gaps.append('a collector skipped its tests')
    checks, missing = {}, {public_node(t) for t in missing_targets}
    for target in witnesses:
        hits = {n for n in items if matches(n, target)}
        checks[public_node(target)] = bool(hits and hits <= passed and (target != CLOSURE or len(hits) == 4))
        if not hits:
            missing.add(public_node(target))
    if not all(checks.values()) or not passed:
        gaps.append('ordinary complete witness pass missing')
    if lane == 'cost' and any(re.search(r'(?:\[|-)k100(?:-|\])', n) for n in items):
        gaps.append('opt-in k100 unexpectedly selected')
    if lane == 'browser' and items != set(BROWSER_CASES):
        gaps.append('browser selection differs from the two exact engine cases')

    env = result.get('environment') if bound else None
    env = env if isinstance(env, dict) else {}
    machine = env.get('machine') if isinstance(env.get('machine'), dict) else {}
    versions = {'python': env.get('python'), 'pytest': env.get('pytest'), 'sqlite': machine.get('sqlite')}
    public_versions = {k: v for k, v in versions.items() if isinstance(v, str) and re.fullmatch(r'[0-9]+(?:\.[0-9]+){1,3}', v)}
    if env.get('platform') != 'Linux' or len(public_versions) != len(versions):
        gaps.append('actual pytest runtime facts missing or not Ubuntu-compatible')

    static = set(static)
    represented = {plain_node(n) for n in items | set(begins) | set(ends) | set(observed)}
    unmapped = represented - static
    if unmapped:
        gaps.append('selected or observed nodes have no checked static name')
    failures = defaultdict(set)
    failed_nodes = {n for n in observed if observed[n] == 'failed'}
    for n in failed_nodes:
        if plain_node(n) in static:
            failures[public_node(n)].add(cases[n]['phase'])
    collectors = (result.get('collection_failures') or []) if bound else []
    modules = {test_path(t) for t in targets}
    failed_collectors = sorted({path for row in collectors if isinstance(row, dict)
                                and isinstance(path := row.get('nodeid'), str) and path in modules})
    counts = Counter(observed[n] for n in observed if n in settled or observed[n] == 'failed')
    unknown = (items | set(begins) | set(observed)) - settled - failed_nodes
    if unknown:
        counts['unknown'] = len(unknown)
    return {'pytest_exit': result.get('session_exit_code') if bound else None,
            'evidence': 'final' if bound else 'journal_only' if journal_ok else 'absent',
            'selected': len(items) if selected is not None else None,
            'started': len(begins) if journal_ok else None, 'finished': len(ends) if journal_ok else None,
            'test_bodies': sum(p == 'call' for _, p in phase) if bound or journal_ok else None,
            'counts': dict(counts), 'witnesses_passed': checks, 'missing_static': sorted(missing),
            'unfinished_static': sorted({public_node(n) for n in unknown if plain_node(n) in static}),
            'observed_failures': {name: sorted(values) for name, values in sorted(failures.items())},
            'observed_failed_count': len(failed_nodes), 'failed_collectors': failed_collectors,
            'unmapped_static_count': len(unmapped), 'collection_failures': len(collectors) if bound else None,
            'versions': public_versions, 'gaps': gaps}


def safe_facts(folder, rc):
    files = list((folder / 'safe').glob('*/result.json'))
    try:
        row = load(files[0]) if len(files) == 1 else {}
    except (OSError, ValueError):
        row = {}
    finalized = bool(row and 'containment_error' in row and isinstance(row.get('cleanup'), dict))
    return {'state': 'unknown' if not finalized else 'timeout' if row.get('stopped') == 'timeout'
            else 'interrupted' if row.get('stopped') else 'not_started' if row.get('execution') != 'executed'
            else 'exit_observed',
            'qualified': bool(finalized and row.get('execution') == 'executed' and row.get('returncode') == rc
                              and not any(row.get(k) for k in ('stopped', 'containment_error', 'launch_error',
                                                              'evidence_error', 'source_gap')))}


def tap_facts(path):
    names = {'pass', 'fail', 'cancelled', 'skipped', 'todo'}
    counts, directives, duplicated = {}, defaultdict(list), set()
    with path.open('rb') as stream:
        for line in stream:
            match = re.fullmatch(rb'# (tests|pass|fail|cancelled|skipped|todo) ([0-9]+)[ \t]*\r?\n?', line)
            if match:
                name = match[1].decode('ascii')
                if name in counts:
                    duplicated.add(name)
                counts[name] = int(match[2])
                continue
            # Per-test directives carry the skip or todo name; the summary counts alone
            # cannot tell the accounted opt-in skip from anything else.
            test = re.fullmatch(rb'[ \t]*(?:ok|not ok) [0-9]+ - (.+?)[ \t]+# (SKIP|TODO)[^\r\n]*\r?\n?', line)
            if test:
                directives[test[2].decode('ascii')].append(test[1].decode('utf-8', 'replace'))
    valid = (not duplicated and set(counts) == {'tests', *names}
             and counts['tests'] == sum(counts[k] for k in names))
    accepted = directives['SKIP'].count(NODE_EXPECTED_SKIP)
    report = {'counts': counts if valid else {}, 'expected_skip': accepted,
              'unexpected_skips': len(directives['SKIP']) - accepted,
              'todo_tests': len(directives['TODO'])}
    if not valid:
        report['gaps'] = ['complete TAP summary unavailable']
    elif counts['tests'] == 0 or counts['pass'] == 0:
        report['gaps'] = ['the node lane selected no tests or none passed']
    elif counts['cancelled'] or counts['todo'] or directives['TODO']:
        report['gaps'] = ['cancelled or todo node tests are refused']
    elif counts['skipped'] != 1 or accepted != 1 or report['unexpected_skips']:
        report['gaps'] = ['only the accounted COLD_RECEIPT_PROJECTION skip may be skipped']
    else:
        report['gaps'] = []
    return report


FRAMES = {f'{engine}/1350-{stage}.png': size for engine in ENGINES for stage, size in (
    ('reconnected', (1360, 900)), ('reload-desktop', (1360, 900)), ('reload-mobile', (390, 844)),
)}
PNG = b'\x89PNG\r\n\x1a\n'
PNG_END = b'\0\0\0\0IEND\xaeB`\x82'


def browser_pytest(proof, args):
    """Install the local-origin guard on the fixture's page before navigation."""
    import pytest

    class OriginProof:
        def __init__(self):
            self.engines = Counter()
            self.outside = self.extra_context = False

        @pytest.hookimpl(hookwrapper=True)
        def pytest_fixture_setup(self, fixturedef, request):
            outcome = yield
            if fixturedef.argname != 'subscription_ui' or outcome.excinfo:
                return
            ui = outcome.get_result()
            page = ui['page']
            origin = urlsplit(ui['url'])
            context = page.context
            browser = context.browser
            engine = browser.browser_type.name if browser is not None else None
            need(engine in ENGINES and engine == os.environ.get('OUROBOROS_UI_BROWSER_ENGINE')
                 and origin.scheme == 'http' and origin.hostname == '127.0.0.1' and origin.port
                 and origin.username is None and not (origin.path or origin.query or origin.fragment)
                 and page.url == 'about:blank', 'unexpected browser fixture engine or origin')

            def local(url):
                parsed = urlsplit(url)
                return (parsed.scheme in {'http', 'ws'} and parsed.netloc == origin.netloc
                        or url == 'about:blank' or parsed.scheme == 'data'
                        or parsed.scheme == 'blob' and parsed.path.startswith(ui['url'] + '/'))

            def observe(url):
                if not local(url):
                    self.outside = True

            def route_request(route):
                url = route.request.url
                observe(url)
                if local(url):
                    route.fallback()
                else:
                    route.abort()

            def guard_page_route(handler):
                def guarded(route):
                    url = route.request.url
                    observe(url)
                    if local(url):
                        return handler(route)
                    route.abort()
                return guarded

            def guard_page_socket(handler):
                def guarded(socket_route):
                    if local(socket_route.url):
                        return handler(socket_route)
                    block_socket(socket_route)
                return guarded

            def block_socket(socket_route):
                self.outside = True
                socket_route.close()

            def extra(_):
                self.extra_context = True

            # Fixture-owned page routes are synthetic and take precedence. Guard
            # the routes added by the selected test, including download continue_.
            page_route, page_socket = page.route, page.route_web_socket
            page.route = lambda pattern, handler, **kw: page_route(pattern, guard_page_route(handler), **kw)
            page.route_web_socket = lambda pattern, handler: page_socket(pattern, guard_page_socket(handler))
            context.route('**/*', route_request)
            context.route_web_socket(lambda url: not local(url), block_socket)
            context.on('request', lambda request: observe(request.url))
            page.on('websocket', lambda socket: observe(socket.url))
            context.on('page', extra)
            context.on('serviceworker', extra)
            if list(context.pages) != [page] or context.service_workers:
                extra(None)
            self.engines[engine] += 1

    guard = OriginProof()
    rc = int(pytest.main(args, plugins=[guard]))
    write_json(Path(proof), {'engines': dict(guard.engines), 'outside': guard.outside,
                            'extra_context': guard.extra_context})
    return rc


def frame_facts(root):
    frames = {}
    for key in FRAMES:
        file = root / key
        try:
            attrs = file.lstat()
            if (not stat.S_ISREG(attrs.st_mode) or attrs.st_nlink != 1 or not 8 < attrs.st_size <= 8_388_608
                    or root.is_symlink() or file.parent.is_symlink()):
                continue
            data = file.read_bytes()
        except OSError:
            continue
        if len(data) == attrs.st_size and data.startswith(PNG):
            frames[key] = data
    return frames


def png_pixels(image_module, data, size, *, clean=False):
    need(len(data) >= 45 and data.startswith(PNG) and data.endswith(PNG_END)
         and data[12:16] == b'IHDR' and data[24] == 8
         and tuple(int.from_bytes(data[i:i + 4], 'big') for i in (16, 20)) == size,
         'incorrect PNG framing or size')
    with image_module.open(BytesIO(data), formats=['PNG']) as image:
        need(image.format == 'PNG' and image.size == size and image.n_frames == 1, 'unexpected PNG shape')
        image.verify()
    with image_module.open(BytesIO(data), formats=['PNG']) as image:
        image.load()
        if clean:
            need(image.mode == 'RGBA' and not image.info and not image.text, 'metadata in outgoing PNG')
        return image.convert('RGBA').tobytes()


def stage_visual(folder, public, report, case_pass):
    frames = frame_facts(folder / 'frames')
    report['source_frame_sha256'] = {key: sha(data) for key, data in frames.items()}
    try:
        proof = load(folder / 'origin.json')
    except (OSError, ValueError):
        proof = {}
    report['origin_verified'] = (proof == {'engines': dict.fromkeys(ENGINES, 1),
                                          'outside': False, 'extra_context': False})
    report['frame_sha256'] = {}
    if not report['origin_verified']:
        report['gaps'].append('browser origin proof unavailable or incomplete')
    if set(frames) != set(FRAMES):
        report['gaps'].append('one or more required synthetic PNGs missing')
    if not case_pass or report['gaps']:
        return 'withheld: incomplete browser proof'

    try:
        from PIL import Image
    except ImportError:
        report['gaps'].append('locked Pillow decoder unavailable')
        return 'withheld: PNG qualification failed'

    staged, hashes = folder / 'visual', {}
    try:
        for key, data in frames.items():
            size = FRAMES[key]
            pixels = png_pixels(Image, data, size)
            target = staged / key
            target.parent.mkdir(parents=True, exist_ok=True)
            # From pixels alone: no PNG text, EXIF, ICC, ancillary chunks or source trailer are passed to save().
            with Image.frombytes('RGBA', size, pixels) as fresh, target.open('xb') as stream:
                fresh.save(stream, format='PNG')
            outgoing = target.read_bytes()
            need(png_pixels(Image, outgoing, size, clean=True) == pixels, 'PNG resave changed the pixels')
            hashes[key] = sha(outgoing)
        need({key: sha(data) for key, data in frame_facts(staged).items()} == hashes, 'staged PNG digest mismatch')
        staged.rename(public / 'visual')  # expose the allowlist as one directory only after all six agree
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        report['gaps'].append('six PNG resaves with checked pixels, metadata and digests unavailable')
        return 'withheld: PNG qualification failed'
    report['frame_sha256'] = hashes
    return 'six sanitized PNGs staged'


def run(lane, plan, info, private, public):
    check_checkout(info)
    folder = private / lane
    folder.mkdir()
    (folder / 'home').mkdir()
    targets, witnesses = plan['targets'][lane], plan['required'].get(lane, [])
    budget, per_test = LIMITS[lane]
    ident = {'sha': info['candidate'], 'run_id': info['run_id'], 'run_attempt': info['run_attempt']}
    # safe_test owns import and home isolation and process custody. No job token or settings enter the test.
    env = {'PATH': os.environ['PATH'], 'HOME': str(folder / 'home'), 'CI': 'true', 'GITHUB_ACTIONS': 'true'}
    env.update({f'GITHUB_{k.upper()}': v for k, v in ident.items()})
    ordinary = plan['ordinary']
    by_lane = {'size': 'size_ratchet and not serial and not integration',
               'cost': f'scale and {ordinary}', 'cost-live': f'scale and {ordinary}',
               'browser': 'ui_browser and not integration and not ui_browser_docker and not skill_smoke'}
    if lane == 'browser':
        env.update(OUROBOROS_RUN_UI_SMOKE='1', OUROBOROS_EXPECT_BROWSER_ENGINES=','.join(ENGINES),
                   OUROBOROS_UI_EVIDENCE_DIR=str(folder / 'frames'),
                   PLAYWRIGHT_BROWSERS_PATH=os.environ['PLAYWRIGHT_BROWSERS_PATH'],
                   PLAYWRIGHT_NODEJS_PATH=str(Path.cwd() / 'node-standalone/bin/node'))
    prefix = ['/usr/bin/env', f"OURO_SIZE_RATCHET_BASE_REF={info['parent']}",
              'OURO_BOOK_GROWTH_MODE=block'] if lane == 'size' else []
    if lane == 'node':
        command = ['node', '--test', '--test-reporter=tap', '--test-concurrency=1', '--test-timeout=300000']
    else:
        command = [sys.executable, '-m', 'pytest']
        if lane == 'browser':
            bootstrap = ("import runpy, sys; verifier = runpy.run_path(sys.argv[1]); "
                         "raise SystemExit(verifier['browser_pytest'](sys.argv[2], sys.argv[3:]))")
            command = [sys.executable, '-c', bootstrap, str(Path(__file__).resolve()), str(folder / 'origin.json')]
        command += ['-o', 'addopts=', '-q', '--tb=short', '--continue-on-collection-errors',
                    f'--timeout={per_test}', '-m', by_lane.get(lane, ordinary),
                    '--ci-evidence-dir', str(folder / 'pytest')]
    argv = [sys.executable, '-I', '-S', 'scripts/safe_test.py', '--timeout', str(budget),
            '--evidence-dir', str(folder / 'safe'), '--', *prefix, *command, *targets]
    if lane == 'node':
        with (folder / 'out').open('wb') as stdout:
            rc = subprocess.run(argv, env=env, stdout=stdout, stderr=subprocess.DEVNULL).returncode
        report = tap_facts(folder / 'out')
        report['test_files'] = targets
        failed = bool(report['counts'].get('fail') or report['gaps'])
    else:
        rc = subprocess.run(argv, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
        report = case_facts(folder / 'pytest', lane, targets, witnesses, plan['static'][lane], ident)
        failed = bool(report['observed_failed_count'] or report['collection_failures'])
        if report['pytest_exit'] != rc:
            report['gaps'].append('pytest producer exit unavailable or different from wrapper exit')
    boundary = safe_facts(folder, rc)
    if not boundary['qualified']:
        report['gaps'].append('final command/custody proof incomplete')
    try:
        check_checkout(info)
    except (PlanError, OSError, subprocess.SubprocessError):
        report['gaps'].append('could not re-prove the checkout after execution')
    if lane == 'browser':
        report['visual'] = stage_visual(folder, public, report, rc == 0 and not failed)
    status = 'failed' if failed else 'passed' if rc == 0 and not report['gaps'] else 'unknown'
    report.update(subject=info, producer_exit=rc, boundary=boundary, status=status)
    write_json(public / 'receipts' / f'{lane}.json', report)
    print(f'{lane}: {status}; command exit {rc}; gaps {len(report["gaps"])}; observed {report["counts"]}')
    return int(status != 'passed')


def summary(public, info):
    rows = ['## Focused Ubuntu qualification', '',
            f"Candidate `{info['candidate']}`; tree `{info['candidate_tree']}`; parent `{info['parent']}`.",
            f"Carrier `{info['carrier_sha']}`; attempt `{info['run_id']}/{info['run_attempt']}`.", '',
            '| Lane | Qualification | Producer exit | Selected | Finished | Observed counts |',
            '|---|---|---:|---:|---:|---|']

    def receipt(name):
        try:
            value = load(public / 'receipts' / f'{name}.json')
            return value if value.get('subject') == info else {}
        except (OSError, ValueError, AttributeError):
            return {}

    plan = receipt('plan')
    incomplete = plan.get('status') != 'passed'
    frames_ready = False
    details = []
    if incomplete:
        details.append(f'- Selection: {plan.get("status", "missing receipt")}.')
        if plan.get('missing_static'):
            details.append('  Static selection missing or in conflict: ' + labels(plan['missing_static']))
    for lane in LIMITS:
        row = receipt(lane)
        if row.get('status') not in {'passed', 'failed', 'unknown'}:
            row = {'status': 'unknown: missing receipt'}
        if lane == 'browser' and row['status'] == 'passed':
            hashes = {key: sha(data) for key, data in frame_facts(public / 'visual').items()}
            if row.get('origin_verified') is not True or set(hashes) != set(FRAMES) or row.get('frame_sha256') != hashes:
                row.update(status='unknown', visual='outgoing frames or origin receipt failed reconciliation')
            else:
                frames_ready = plan.get('status') == 'passed'
        incomplete |= row['status'] != 'passed'
        counts = ', '.join(f'{n} {v}' for n, v in sorted(row.get('counts', {}).items())) or 'unknown'
        rows.append(f'| {lane} | {row["status"]} | {row.get("producer_exit", "—")} | '
                    f'{row.get("selected", "—")} | {row.get("finished", "—")} | {counts} |')
        absent = plan.get('required', {}).get(lane) or plan.get('targets', {}).get(lane)
        if row['status'] == 'unknown: missing receipt' and absent:
            details.append(f'- **{lane}:** no evidence for ' + labels(absent))
        for key, description in (('missing_static', 'missing'), ('unfinished_static', 'unfinished'),
                                 ('observed_failures', 'failed'), ('failed_collectors', 'collection failed')):
            if row.get(key):
                details.append(f'- **{lane}, {description}:** ' + labels(row[key]))
        unsuccessful = sorted(name for name, good in row.get('witnesses_passed', {}).items() if not good)
        if unsuccessful:
            details.append(f'- **{lane}, required ordinary pass missing:** ' + labels(unsuccessful))
        if lane == 'node' and row['status'] != 'passed' and row.get('gaps'):
            details.append(f'- **node:** ' + '; '.join(row['gaps']) + '.')
        if row.get('visual'):
            details.append(f'- **Browser evidence:** {row["visual"]}.')
    with Path(os.environ['GITHUB_STEP_SUMMARY']).open('a', encoding='utf-8') as stream:
        stream.write('\n'.join([*rows, '', *details]) + '\n')
    if frames_ready:
        with Path(os.environ['GITHUB_OUTPUT']).open('a', encoding='utf-8') as stream:
            stream.write('frame_paths<<QUAL_FRAMES\n')
            stream.writelines(f'{public / "visual" / key}\n' for key in FRAMES)
            stream.write('QUAL_FRAMES\n')
    return int(incomplete)


def labels(values):
    return ', '.join(f'`{name}`' for name in values if is_public_label(name))


def main():
    verb, *args = sys.argv[1:]
    if verb == 'inspect':
        need(len(args) <= 2, 'inspect accepts a base and an optional clean candidate')
        base = commit(args[0] if args else 'HEAD')
        tip = commit(args[1]) if len(args) == 2 else None
        if tip:
            tree = git('rev-parse', tip + '^{tree}').strip().decode('ascii')
            check_checkout({'candidate': tip, 'parent': base, 'candidate_tree': tree})
        print(json.dumps(inventory(base, tip), indent=2, sort_keys=True))
        return 0
    need(not args, 'unexpected arguments')
    info = identity()
    public, private = Path(os.environ['QUAL_PUBLIC']), Path(os.environ['QUAL_PRIVATE'])
    if verb == 'plan':
        check_checkout(info)
        write_json(public / 'subject.json', {'subject': info})
        try:
            plan = inventory(info['parent'], info['candidate'])
        except PlanError as error:
            write_json(public / 'receipts/plan.json', {'subject': info, 'status': 'failed',
                                                      'missing_static': error.missing})
            print('Static selection refused; inspect the plan receipt.', file=sys.stderr)
            return 2
        write_json(private / 'plan.json', {'subject': info, **plan})
        write_json(public / 'receipts/plan.json', {
            'subject': info, 'status': 'passed', 'changed_tests': plan['changed_tests'],
            'changed_support': plan['changed_support'], 'inherited_stop': plan['inherited_stop'],
            'required_whole_files': plan['required_whole_files'], 'targets': plan['targets'], 'required': plan['required'],
        })
        return 0
    if verb == 'summary':
        return summary(public, info)
    plan = load(private / 'plan.json')
    need(verb in LIMITS and plan['subject'] == info, 'wrong qualification plan')
    return run(verb, plan, info, private, public)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SyntaxError, subprocess.SubprocessError) as error:
        # Public logs contain authored codes; only local inspection shows static-selection detail.
        detail = str(error) if sys.argv[1:2] == ['inspect'] and isinstance(error, PlanError) else type(error).__name__
        if sys.argv[1:2] == ['inspect'] and isinstance(error, PlanError) and error.missing:
            detail += ': ' + ', '.join(error.missing)
        print(f'Qualification unavailable: {detail}', file=sys.stderr)
        raise SystemExit(2) from None
