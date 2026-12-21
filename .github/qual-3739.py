"""Narrow keyless Ubuntu and Windows qualification of the repairs after #5783.

Raw pytest output stays on the runner. Public receipts name only the exact node ids embedded below,
outcome words and exception class names. Every file this tool reads or writes is ASCII or declares UTF-8.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

SYSTEMS = {'linux': ('linux', 'Linux'), 'windows': ('win32', 'Windows')}
BOTH = ('linux', 'windows')

# The 49 ids of the failing run, byte for byte (sha256 of the lines joined by LF plus a final LF is in the plan receipt).
EXACT = (
    'tests/test_boot_phase_facts.py::test_the_supervisor_records_the_fact_only_after_it_is_ready',
    'tests/test_builtin_skill_source.py::test_a_bundled_skill_payload_changes_only_with_its_version',
    'tests/test_cancel_custody.py::test_lifecycle_fault_never_frees_a_reaping_slot',
    'tests/test_cancel_task_done_validation.py::test_a_lifecycle_fault_over_a_main_turn_its_worker_never_placed_keeps_only_its_opening_ref',
    'tests/test_cancel_task_done_validation.py::test_nonterminal_task_done_without_an_owner_terminalizes_and_frees_the_slot',
    'tests/test_carried_turn_origin.py::test_a_carried_turns_completion_settles_without_the_terminal_file_detour',
    'tests/test_chat_logs_ui.py::test_static_ui_contracts[test_chat_history_replays_failed_task_summaries::web/modules/chat.js::contains]',
    'tests/test_chat_references.py::test_web_reply_quotes_a_passage_of_a_saved_agent_note[False]',
    'tests/test_chat_references.py::test_web_reply_quotes_a_passage_of_a_saved_agent_note[True]',
    'tests/test_config_extraction.py::test_settings_extraction_owner_inventory_is_exact',
    'tests/test_consciousness_clock.py::test_a_retry_takes_the_zone_and_its_time_from_the_row_it_repeats',
    'tests/test_consciousness_clock.py::test_the_zone_is_dated_by_its_own_message_and_an_older_one_never_replaces_a_newer_report',
    'tests/test_conversation_lane_presence.py::test_a_presence_turn_whose_carrier_ended_unreported_settles_at_its_published_terminal',
    'tests/test_conversation_lane_presence.py::test_a_stop_projection_change_during_first_presence_handoff[armed-lane]',
    'tests/test_conversation_lane_presence.py::test_a_stop_projection_change_during_first_presence_handoff[late-stop-for-this-turn]',
    'tests/test_conversation_lane_presence.py::test_a_stop_projection_change_during_first_presence_handoff[stop-for-this-turn]',
    'tests/test_delegated_start_resume.py::test_discovery_after_task_done_observes_the_writer_and_releases_the_ended_tree[owner_pause]',
    'tests/test_delegated_start_resume.py::test_discovery_after_task_done_observes_the_writer_and_releases_the_ended_tree[supervisor]',
    'tests/test_delegated_start_resume.py::test_discovery_after_task_done_observes_the_writer_and_releases_the_ended_tree[worker]',
    'tests/test_delivery_control_lineage.py::test_multi_improvement_explicit_selection_binds_exact_answer_before_single_delivery',
    'tests/test_dialogue_threads_once.py::test_the_public_log_and_task_event_readers_hand_clients_the_whole_thread',
    'tests/test_direct_roots_adoption.py::test_a_registered_answer_survives_the_crash_without_a_contradicting_notice[owed-valid-missing]',
    'tests/test_evolution_cleanup_placement.py::test_an_unreadable_record_takes_the_room_its_live_row_names',
    'tests/test_host_service_operation_identity.py::test_skill_injection_routes_the_accepted_reply_after_dequeue[named]',
    'tests/test_host_service_operation_identity.py::test_skill_injection_routes_the_accepted_reply_after_dequeue[unnamed]',
    'tests/test_late_answer_asker_notes.py::test_the_next_answer_to_a_live_head_of_the_same_asker_arrives_as_mail_without_the_notes',
    'tests/test_lineage_room_owed.py::test_an_evolution_cleanup_row_is_owed_while_the_bindings_cannot_be_read',
    'tests/test_main_durable_edges.py::test_main_retry_keeps_one_row_with_original_nonempty_timestamp',
    'tests/test_owner_pause_ended_members.py::test_a_member_ending_beside_a_running_root_is_looked_at_though_the_tree_was_at_rest',
    'tests/test_owner_pause_ended_members.py::test_a_root_ending_under_its_pause_keeps_fence_and_latch_through_the_real_task_done',
    'tests/test_owner_pause_ended_members.py::test_the_owners_stop_outranks_a_pause_only_an_unbound_start_holds',
    'tests/test_queue_publisher_thread.py::test_the_supervisor_loop_starts_the_writer_with_its_tick_publisher_and_stops_it_at_every_exit',
    'tests/test_record_contract.py::test_every_writer_literal_carries_the_guaranteed_fields',
    'tests/test_reply_target_carried.py::test_a_selected_passage_reaches_every_member_whole_at_receipt_and_the_next_helper_without_history[local-retry-assistant-document]',
    'tests/test_reply_target_carried.py::test_a_selected_passage_reaches_every_member_whole_at_receipt_and_the_next_helper_without_history[local-retry-owner-with-files]',
    'tests/test_reply_target_carried.py::test_a_selected_passage_reaches_every_member_whole_at_receipt_and_the_next_helper_without_history[recovery-assistant-document]',
    'tests/test_reply_target_carried.py::test_a_selected_passage_reaches_every_member_whole_at_receipt_and_the_next_helper_without_history[recovery-owner-with-files]',
    'tests/test_reply_target_carried.py::test_a_selected_passage_reaches_every_member_whole_at_receipt_and_the_next_helper_without_history[web-assistant-document]',
    'tests/test_reply_target_carried.py::test_a_selected_passage_reaches_every_member_whole_at_receipt_and_the_next_helper_without_history[web-owner-with-files]',
    'tests/test_reply_target_carried.py::test_a_selected_passage_reaches_every_member_whole_at_receipt_and_the_next_helper_without_history[web-retry-assistant-document]',
    'tests/test_reply_target_carried.py::test_a_selected_passage_reaches_every_member_whole_at_receipt_and_the_next_helper_without_history[web-retry-owner-with-files]',
    'tests/test_review_operation_collection.py::test_an_unconfirmed_or_uncaptured_send_proves_no_bytes_and_a_replay_captures_the_same',
    'tests/test_silence_attention_boundaries.py::test_pending_and_folded_child_activity_keep_their_own_progress',
    'tests/test_supervisor_loop_measurements.py::test_the_loop_publishes_one_monotonic_stamp_per_tick_phase',
    'tests/test_terminal_projection_archive_bound.py::test_a_summary_is_found_by_its_task_wherever_it_sits_and_no_chain_file_is_opened',
    'tests/test_terminal_projection_archive_bound.py::test_no_frozen_archive_is_opened_after_import',
    'tests/test_terminal_projection_archive_bound.py::test_pending_import_is_unknown_then_a_missing_publication_is_absent',
    'tests/test_terminal_projection_archive_bound.py::test_summary_lookup_has_equal_sql_work_with_one_or_thirty_foreign_rooms',
    'tests/test_worker_crash_retry.py::test_a_signal_killed_presence_carrier_settles_its_host_waiter_and_reads_as_a_settled_loss',
)
FLAKY = ('tests/test_unanswered_owner_mail.py::'
         'test_registered_relay_return_transfers_ordinary_answer_coverage[behind-progress]')
FLAKY_SIBLING = FLAKY.replace('behind-progress', 'taken-restart-tail')  # same relay id, same process receipts


def cases(base, *tags):
    return tuple(f'tests/{base}[{tag}]' for tag in tags)


# Adjacent controls of the agreed mechanics (progress writer, delivery scope, shutdown, final answer, terminal notice).
ADJACENT = (
    *cases('test_progress_intake.py::test_wrong_acceptance_does_not_enter_mail_and_an_exact_source_still_resolves',
           'wrong_sender', 'unproved_row'),
    *cases('test_task_events_progress_hold.py::test_write_opens_and_closes_during_first_frame_without_flipping_chat_order',
           'GET', 'POST'),
    *cases('test_progress_delivery.py::test_taskless_delivery_scope_survives_a_rollback_of_unrelated_progress',
           'taskless-notice-ordinary-put', 'taskless-notice-replay-put',
           'terminal-lineage-unknown-ordinary-put', 'terminal-lineage-unknown-replay-put'),
    *cases('test_progress_shutdown.py::test_stop_after_dequeue_stamp_never_enters_the_final_sender',
           'restart', 'busy-registry', 'spent-grace', 'panic'),
    *cases('test_progress_writer.py::test_child_ending_follows_its_exact_held_answer',
           'restart-after-ack-host_notice', 'restart-ack-in-recovery-host_notice'),
    *cases('test_terminal_host_notice.py::test_open_custody_is_its_own_card_row_live_and_on_history_replay',
           'with_host_notice', 'custody_only'),
    'tests/test_telegram_reply_references.py::test_a_required_answer_preserves_its_reply_destination_through_an_unreadable_route[all-absent]',
    'tests/test_telegram_reply_references.py::test_a_required_answer_preserves_its_reply_destination_through_an_unreadable_route[all-exact]',
    'tests/test_telegram_reply_references.py::test_a_required_answer_preserves_its_reply_destination_through_an_unreadable_route[all-explicit]',
    'tests/test_telegram_reply_references.py::test_a_required_answer_preserves_its_reply_destination_through_an_unreadable_route[all-late]',
    'tests/test_telegram_reply_references.py::test_a_required_answer_preserves_its_reply_destination_through_an_unreadable_route[telegram_only-absent]',
    'tests/test_telegram_reply_references.py::test_a_required_answer_preserves_its_reply_destination_through_an_unreadable_route[telegram_only-exact]',
    'tests/test_telegram_reply_references.py::test_a_required_answer_preserves_its_reply_destination_through_an_unreadable_route[telegram_only-explicit]',
    'tests/test_telegram_reply_references.py::test_a_required_answer_preserves_its_reply_destination_through_an_unreadable_route[telegram_only-late]',
    *(f'tests/{name}' for name in (
        'test_finalization_timing.py::test_selected_answer_crosses_pause_and_restart_without_a_replacement_round',
        'test_finalization_timing.py::test_rolled_back_send_keeps_retry_and_timing_failure_cannot_block_receipt',
        'test_finalization_timing.py::test_answer_reaches_the_chat_while_the_store_is_blocked_and_the_card_follows',
        'test_finalization_timing.py::test_final_answer_discloses_own_custody_before_annotation_and_keeps_failed_put_debt',
        'test_terminal_host_notice.py::test_a_failed_answer_send_stays_owed_and_owes_no_second_row',
        'test_cancel_terminal_delivery.py::test_unsent_receipts_and_new_stop_episodes_do_not_inherit_delivery',
        'test_delivery_contention.py::test_required_uncertain_commit_does_not_duplicate_its_durable_row',
        'test_agent_task_pipeline.py::test_emit_task_results_queues_restart_after_final_events',
    )),
)
SIZE = ('tests/test_repo_health_smoke.py::test_checked_in_manifest_generator_check_is_exact',
        'tests/test_smoke.py::test_size_ratchet_manifest_matches_live_tree',
        'tests/test_smoke.py::test_size_ratchet_transition_against_explicit_base',
        *(f'tests/test_reference_book_budgets.py::test_a_change_does_not_grow_{name}'
          for name in ('the_body_map', 'bible_or_the_prompts', 'first_request_low_max', 'first_request_nano')))
COST_CASE = 'tests/test_cost_contract.py::test_b4_owner_message_on_a_warm_process_is_flat[k30]'
# Ids whose parameter text itself holds "::": the one place a selector can split an id in the wrong spot.
COLON_IDS = tuple(i for i in EXACT if '::' in i.partition('[')[2])

# lane: (safe_test deadline s, per-test deadline s, systems, selection, exact ids). In "listed" mode pytest receives
# only the module paths and the id list itself (tests/ci_evidence.py --ci-listed); "args" passes each id as an argument.
LANES = {
    'cli': (480, 300, BOTH, 'args', COLON_IDS),
    'exact': (1800, 300, BOTH, 'listed', (*EXACT, FLAKY)),
    'flaky-1': (420, 300, BOTH, 'args', (FLAKY, FLAKY_SIBLING)),
    'flaky-2': (420, 300, BOTH, 'args', (FLAKY, FLAKY_SIBLING)),
    'flaky-3': (420, 300, BOTH, 'args', (FLAKY, FLAKY_SIBLING)),
    'adjacent': (1200, 300, BOTH, 'args', ADJACENT),
    'size': (1560, 900, ('linux',), 'args', SIZE),
    'cost': (480, 300, ('linux',), 'args', (COST_CASE,)),
}
ALL_IDS = frozenset(i for lane in LANES.values() for i in lane[4])
ID_FORM = re.compile(r'tests/test_[A-Za-z0-9_]+\.py::test_[A-Za-z0-9_]+(?:\[[^\[\]\r\n]*\])?')
SAFE_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_.]{0,79}')
EXIT_WORDS = {0: 'all selected tests passed', 1: 'some tests failed', 2: 'the session was interrupted',
              3: 'pytest internal error', 4: 'pytest usage error (an argument or selector was refused)',
              5: 'no tests were collected', 124: 'safe_test deadline reached'}
# Windows names a test child needs; nothing else of the runner environment crosses.
WINDOWS_ENV = ('SYSTEMROOT', 'SYSTEMDRIVE', 'WINDIR', 'COMSPEC', 'PATHEXT', 'PROGRAMDATA', 'PROGRAMFILES',
               'PROGRAMFILES(X86)', 'PROGRAMW6432', 'COMMONPROGRAMFILES', 'COMMONPROGRAMFILES(X86)',
               'ALLUSERSPROFILE', 'NUMBER_OF_PROCESSORS', 'PROCESSOR_ARCHITECTURE', 'OS', 'USERNAME',
               'COMPUTERNAME', 'USERDOMAIN')
FORCING_ENV = ('PYTHONUTF8', 'PYTHONIOENCODING', 'PYTHONLEGACYWINDOWSSTDIO', 'PYTHONCOERCECLOCALE', 'PYTHONWARNDEFAULTENCODING')
ENCODING_PROBE = ("import json, locale, sys; print(json.dumps({'utf8_mode': sys.flags.utf8_mode, "
                  "'preferred': locale.getpreferredencoding(False), 'filesystem': sys.getfilesystemencoding(), "
                  "'stdout_pipe': sys.stdout.encoding, 'python': sys.version.split()[0]}))")
SOURCE_PROBE = ("from importlib.util import find_spec; from pathlib import Path; repo = Path.cwd(); "
                "pairs = (('ouroboros', 'ouroboros/__init__.py'), ('supervisor', 'supervisor/__init__.py'), "
                "('tests', 'tests/__init__.py'), ('server', 'server.py')); "
                "specs = [(find_spec(n), rel) for n, rel in pairs]; "
                "raise SystemExit(0 if all(s and s.origin and Path(s.origin).resolve() == (repo / rel).resolve() "
                "for s, rel in specs) else 1)")


class PlanError(ValueError):
    def __init__(self, message, missing=()):
        super().__init__(message)
        known = ALL_IDS | {i.split('::', 1)[0] for i in ALL_IDS}
        self.missing = sorted(m for m in missing if m in known)  # only embedded ids and their test paths


def need(condition, message, missing=()):
    if not condition:
        raise PlanError(message, missing)


def git(*args):
    return subprocess.check_output(['git', '--no-optional-locks', *args], stderr=subprocess.DEVNULL)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)  # ASCII by default
        stream.write('\n')


def load(path):
    return json.loads(path.read_bytes())


def test_path(target):
    return target.split('::', 1)[0]


def plain_node(node):
    return node.split('[', 1)[0]


def matches(node, target):
    """A parameter id matches only itself; an id without parameters also names all its parameterizations."""
    return node == target or '[' not in target and node.startswith(target + '[')


def labels(values):
    known = ALL_IDS | {i.split('::', 1)[0] for i in ALL_IDS}
    return ', '.join(f'`{name}`' for name in values if name in known)


def identity():
    system = os.environ.get('QUAL_SYSTEM', '')
    need(system in SYSTEMS, 'unknown system')
    platform, runner_os = SYSTEMS[system]
    need(sys.platform == platform and os.environ.get('RUNNER_OS') == runner_os
         and os.environ.get('GITHUB_ACTIONS') == 'true' and os.environ.get('RUNNER_ENVIRONMENT') == 'github-hosted'
         and os.environ.get('GITHUB_RUN_ATTEMPT') == '1' and os.environ.get('GITHUB_EVENT_NAME') == 'push'
         and os.environ.get('GITHUB_REPOSITORY') == os.environ['QA_REPOSITORY']
         and os.environ.get('GITHUB_WORKFLOW_SHA') == os.environ['GITHUB_SHA'],
         'requires the admitted GitHub-hosted run')
    keys = {'candidate': 'QUAL_CANDIDATE', 'candidate_tree': 'QUAL_TREE', 'parent': 'QUAL_PARENT',
            'carrier_sha': 'GITHUB_SHA'}
    info = {key: os.environ[var] for key, var in keys.items()}
    need(all(re.fullmatch('[0-9a-f]{40}', value) for value in info.values()), 'incomplete Git identity')
    info['verifier_sha256'] = sha(Path(__file__).read_bytes())
    need(info['verifier_sha256'] == os.environ.get('QUAL_TOOL_SHA256'), 'verifier bytes differ')
    info['run_id'], info['run_attempt'] = os.environ['GITHUB_RUN_ID'], os.environ['GITHUB_RUN_ATTEMPT']
    need(re.fullmatch(r'[0-9]+', info['run_id']), 'missing run identity')
    info['ref'] = os.environ['GITHUB_REF']
    need(info['ref'] == 'refs/heads/' + os.environ['QA_BRANCH']
         and re.fullmatch(r'refs/heads/qa/3739-[a-z0-9-]+', info['ref']), 'wrong branch identity')
    info['system'] = system
    for key, var in (('image_os', 'ImageOS'), ('image_version', 'ImageVersion')):
        value = os.environ.get(var, '')
        info[key] = value if re.fullmatch(r'[A-Za-z0-9._-]{1,40}', value) else 'unavailable'
    return info


def status_rows():
    return sorted(os.fsdecode(row) for row in git('status', '--porcelain', '-z', '--untracked-files=all').split(b'\0') if row)


def check_checkout(info, baseline=None):
    need(git('rev-list', '--parents', '-n', '1', 'HEAD').strip().decode('ascii') ==
         f"{info['candidate']} {info['parent']}" and
         git('rev-parse', 'HEAD^{tree}').strip().decode('ascii') == info['candidate_tree'],
         'candidate identity lost')
    if baseline is not None:
        need(status_rows() == baseline, 'the working tree changed after its baseline')


def static_tests(path, tree):
    found = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name.startswith('Test'):
            found.update(static_tests(f'{path}::{node.name}', node))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith('test_'):
            found.add(f'{path}::{node.name}')
        elif isinstance(node, ast.ImportFrom):
            found.update(f'{path}::{name}' for a in node.names if (name := a.asname or a.name).startswith('test_'))
    return found


def ordinary_marker():
    for row in ast.parse(Path('ouroboros/preflight_runner.py').read_bytes()).body:
        if isinstance(row, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'LANE_EXCLUSION_EXPR' for t in row.targets):
            value = ast.literal_eval(row.value)
            need(isinstance(value, str) and set(value.split(' and ')) == {f'not {m}' for m in (
                'integration', 'browser', 'ui_browser', 'ui_browser_docker', 'portable_detail', 'skill_smoke',
                'size_ratchet')}, 'default marker exclusions changed')
            return value
    raise PlanError('policy constant absent: LANE_EXCLUSION_EXPR')


def plan(info, public, private):
    check_checkout(info)
    public.mkdir(mode=0o700)
    private.mkdir(mode=0o700)
    write_json(public / 'subject.json', {'subject': info})
    receipt = {'subject': info, 'system': info['system']}
    try:
        need(len(EXACT) == 49 and len(set(EXACT)) == 49, 'the exact list is not 49 distinct ids')
        need(len(COLON_IDS) >= 1, 'no id carries a colon pair in its parameter text')
        every = [i for lane in LANES.values() for i in lane[4]]
        need(all(ID_FORM.fullmatch(i) for i in every), 'a malformed node id')
        need(not set(EXACT) & set(ADJACENT) and not {FLAKY, FLAKY_SIBLING} & set(EXACT + ADJACENT),
             'a control repeats a repaired id')
        need(len(set(ADJACENT)) == len(ADJACENT) and len(set(SIZE)) == len(SIZE), 'a duplicate control id')
        names, missing = {}, set()
        for path in sorted({test_path(i) for i in every}):
            f = Path(path)
            if f.is_absolute() or '..' in f.parts or not f.is_file() or any(p.is_symlink() for p in (f, *f.parents)):
                missing.add(path)
                continue
            names[path] = static_tests(path, ast.parse(f.read_bytes()))
        missing |= {i for i in every if plain_node(i) not in names.get(test_path(i), ())}
        need(not missing, 'static selection unavailable', missing)
        ordinary = ordinary_marker()
        changed = [os.fsdecode(p) for p in git('diff', '--no-ext-diff', '--no-renames', '-z', '--name-only',
                                               info['parent'], info['candidate']).split(b'\0') if p]
        baseline = status_rows()
        need(not baseline, 'the candidate working tree is not clean before the run')
    except PlanError as error:
        write_json(public / 'receipts/plan.json', {**receipt, 'status': 'failed', 'reason': str(error),
                                                  'missing_static': error.missing})
        print('Static selection refused; inspect the plan receipt.', file=sys.stderr)
        return 2
    write_json(private / 'plan.json', {'subject': info, 'ordinary': ordinary, 'baseline': baseline})
    write_json(public / 'receipts/plan.json', {
        **receipt, 'status': 'passed', 'exact_ids': len(EXACT),
        'exact_ids_sha256': sha(('\n'.join(EXACT) + '\n').encode('ascii')),
        'colon_parameter_ids': list(COLON_IDS), 'flaky_ids': [FLAKY, FLAKY_SIBLING], 'adjacent_ids': len(ADJACENT),
        'changed_files': len(changed), 'changed_outside_tests': any(not p.startswith(('tests/', 'web/tests/')) for p in changed),
        'baseline_dirty_rows': len(baseline), 'lanes': {k: len(v[4]) for k, v in LANES.items() if info['system'] in v[2]}})
    return 0


def base_env():
    """The names a test child may see, as the earlier Linux qualification admitted them; Windows adds its system names."""
    env = {'PATH': os.environ['PATH'], 'CI': 'true', 'GITHUB_ACTIONS': 'true'}
    env.update({k: os.environ[k] for k in ('LANG', 'LC_ALL', 'LC_CTYPE') if k in os.environ})
    if sys.platform == 'win32':
        env.update({k: os.environ[k] for k in WINDOWS_ENV if k in os.environ})
    return env


def child_env(folder, info, ident):
    home = folder / 'home'
    env = {**base_env(), 'HOME': str(home)}
    if info['system'] == 'windows':
        roaming, local = home / 'AppData' / 'Roaming', home / 'AppData' / 'Local'
        roaming.mkdir(parents=True)
        local.mkdir(parents=True)
        temp = os.environ['RUNNER_TEMP']  # the work disk, as the repository's own Windows legs put it
        env.update(USERPROFILE=str(home), APPDATA=str(roaming), LOCALAPPDATA=str(local), TEMP=temp, TMP=temp)
    env.update({f'GITHUB_{k.upper()}': v for k, v in ident.items()})
    return env


def ready(info, public, private):
    import importlib
    import importlib.metadata as md
    import importlib.util
    plan_row = load(private / 'plan.json')
    need(plan_row['subject'] == info, 'wrong qualification plan')
    check_checkout(info, plan_row['baseline'])
    interpreter = Path(os.environ.get('OUROBOROS_CI_INTERPRETER', ''))
    need(interpreter.is_file(), 'the shipped interpreter was not recorded')
    need(sys.base_prefix != sys.prefix and Path(sys.base_prefix).resolve() in interpreter.resolve().parents,
         'unexpected base interpreter or missing venv')
    need(importlib.util.find_spec('ouroboros') is None, 'the candidate must not be installed in this venv')
    need(int(md.version('pytest').split('.')[0]) >= 9, 'pytest must include the native subtests fixture')
    for dist, module in (('pytest-timeout', 'pytest_timeout'), ('pytest-xdist', 'xdist.plugin'), ('anyio', 'anyio.pytest_plugin')):
        need(any(ep.group == 'pytest11' and ep.module == module for ep in md.distribution(dist).entry_points),
             f'missing pytest entry point: {dist}')
        importlib.import_module(module)
    env = {**base_env(), 'HOME': str(private)}
    need(subprocess.run([sys.executable, '-B', '-c', SOURCE_PROBE], env=env, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL).returncode == 0, 'wrong source import')
    node = subprocess.check_output(['node', '--version'], env=env).decode('ascii').strip()
    need(re.fullmatch(r'v22\.[0-9.]+', node), 'node 22 is not the active node')
    probe = json.loads(subprocess.check_output([sys.executable, '-c', ENCODING_PROBE], env=env))
    need(all(re.fullmatch(r'[A-Za-z0-9._:-]{1,40}', str(v)) for v in probe.values()), 'unexpected encoding facts')
    crlf = {}
    for path in ('tests/fixtures/chat_logs_ui_static_checks.json', 'tests/test_chat_logs_ui.py', 'web/modules/chat.js'):
        try:
            crlf[path] = b'\r\n' in Path(path).read_bytes()
        except OSError:
            crlf[path] = None
    try:
        autocrlf = git('config', '--get', 'core.autocrlf').decode('ascii').strip()
    except subprocess.CalledProcessError:
        autocrlf = 'unset'
    write_json(public / 'receipts/ready.json', {
        'subject': info, 'system': info['system'], 'status': 'passed', 'node': node,
        'test_child_encoding': probe, 'runner_env_forces_encoding': sorted(k for k in FORCING_ENV if k in os.environ),
        'autocrlf': autocrlf if autocrlf in {'true', 'false', 'input', 'unset'} else 'other',
        'crlf_in_working_tree': crlf, 'versions': {'pytest': md.version('pytest'), 'pytest-timeout': md.version('pytest-timeout')}})
    return 0


def case_facts(folder, lane, targets, mode, ident, system):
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
    outcomes = observed_outcomes(reports)
    main = [r for r in reports if not r.get('is_subtest')]
    phase = Counter((r['nodeid'], r['phase']) for r in main)
    xfails = expected_failures(reports)
    xpasses = {r['nodeid'] for r in main if r['phase'] == 'call' and r['outcome'] == 'passed'
               and isinstance(r.get('wasxfail'), str)}
    observed = {n: ('xfailed' if n in xfails else 'xpassed' if n in xpasses and f['outcome'] == 'passed'
                    else f['outcome']) for n, f in outcomes.items()}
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
            or set(begins) != items or set(ends) != items or set(outcomes) != items
            or any(v != 1 for c in (begins, ends, phase) for v in c.values())
            or any(phase[n, part] != 1 for n in items for part in ('setup', 'teardown'))
            or any(observed.get(n) in {'passed', 'xpassed', 'xfailed'} and phase[n, 'call'] != 1 for n in items)):
        gaps.append('selection, lifecycle and phases do not reconcile')
    absent = [t for t in targets if not any(matches(n, t) for n in items)]
    extra = [n for n in items if not any(matches(n, t) for t in targets)]
    if absent or extra:
        gaps.append('selected nodes differ from the exact targets')
    unmatched = None
    if mode == 'listed':
        listed = result.get('listed') if bound else None
        unmatched = listed.get('unmatched') if isinstance(listed, dict) else None
        if not isinstance(unmatched, list) or unmatched:
            gaps.append('the id list left ids unmatched or its match report is missing')
    if bound and result.get('collection_skips'):
        gaps.append('a collector skipped its tests')
    per_id = {}
    for target in targets:
        hits = sorted(n for n in items if matches(n, target))
        if not hits:
            per_id[target] = 'not_collected'
        elif all(n in passed for n in hits):
            per_id[target] = 'passed'
        else:
            bad = next(n for n in hits if n not in passed)
            case = outcomes.get(bad, {})
            if case.get('outcome') == 'failed':
                kind = case.get('error_type') or ''
                per_id[target] = {'failed_in': case.get('phase'), 'error': kind if SAFE_NAME.fullmatch(kind) else 'unnamed'}
            else:
                per_id[target] = observed.get(bad) or 'unfinished'
    if not all(v == 'passed' for v in per_id.values()):
        gaps.append('not every exact id passed once, whole')
    if lane == 'cost' and any(re.search(r'(?:\[|-)k100(?:-|\])', n) for n in items):
        gaps.append('opt-in k100 unexpectedly selected')
    env = result.get('environment') if bound else None
    env = env if isinstance(env, dict) else {}
    machine = env.get('machine') if isinstance(env.get('machine'), dict) else {}
    versions = {'python': env.get('python'), 'pytest': env.get('pytest'), 'sqlite': machine.get('sqlite')}
    public_versions = {k: v for k, v in versions.items() if isinstance(v, str) and re.fullmatch(r'[0-9]+(?:\.[0-9]+){1,3}', v)}
    if env.get('platform') != SYSTEMS[system][1] or len(public_versions) != len(versions):
        gaps.append('actual pytest runtime facts missing or from another system')
    failed_nodes = {n for n in observed if observed[n] == 'failed'}
    collectors = (result.get('collection_failures') or []) if bound else []
    counts = Counter(observed[n] for n in observed if n in settled or observed[n] == 'failed')
    unknown = (items | set(begins) | set(observed)) - settled - failed_nodes
    if unknown:
        counts['unknown'] = len(unknown)
    return {'pytest_exit': result.get('session_exit_code') if bound else None,
            'evidence': 'final' if bound else 'journal_only' if journal_ok else 'absent',
            'selected': len(items) if selected is not None else None,
            'started': len(begins) if journal_ok else None, 'finished': len(ends) if journal_ok else None,
            'test_bodies': sum(p == 'call' for _, p in phase) if bound or journal_ok else None,
            'counts': dict(counts), 'subtest_reports': dict(Counter(r['outcome'] for r in reports if r.get('is_subtest'))),
            'results': per_id, 'not_collected': sorted(absent), 'extra_selected': len(extra),
            'unmatched_listed': None if unmatched is None else len(unmatched),
            'colon_parameter_ids_selected': all(c in items for c in COLON_IDS) if COLON_IDS else None,
            'observed_failed_count': len(failed_nodes), 'collection_failures': len(collectors) if bound else None,
            'versions': public_versions, 'gaps': gaps}


def tested_source(path, info):
    """Bind this safe_test run's recorded source, not just its declared HEAD."""
    unknown = {'relation': 'unverified'}
    try:
        record = load(path)
        tested = {'head': record['head'], 'tree': record['worktree']['tree'],
                  'index_tree': record['index']['tree']}
        if record.get('source_snapshot') != 'complete' or record.get('gaps') or not all(
                isinstance(value, str) and re.fullmatch('[0-9a-f]{40}', value) for value in tested.values()):
            return unknown
    except (OSError, ValueError, TypeError, KeyError):
        return unknown
    same = (tested['head'] == info['candidate'] and tested['tree'] == tested['index_tree'] == info['candidate_tree'])
    return {'relation': 'same_bytes' if same else 'other_bytes', 'tested': tested}


def safe_facts(folder, rc, info):
    files = list((folder / 'safe').glob('*/result.json'))
    try:
        row = load(files[0]) if len(files) == 1 else {}
    except (OSError, ValueError):
        row = {}
    finalized = bool(row and 'containment_error' in row and isinstance(row.get('cleanup'), dict))
    source = tested_source(files[0].parent / 'source/source.json', info) if len(files) == 1 else {'relation': 'unverified'}
    return {'source': source, 'state': 'unknown' if not finalized else 'timeout' if row.get('stopped') == 'timeout'
            else 'interrupted' if row.get('stopped') else 'not_started' if row.get('execution') != 'executed'
            else 'exit_observed',
            'qualified': bool(finalized and row.get('execution') == 'executed' and row.get('returncode') == rc
                              and not any(row.get(k) for k in ('stopped', 'containment_error', 'launch_error',
                                                              'evidence_error', 'source_gap')))}


def run(lane, info, private, public):
    budget, per_test, systems, mode, targets = LANES[lane]
    need(info['system'] in systems, 'the lane is not defined for this system')
    plan_row = load(private / 'plan.json')
    need(plan_row['subject'] == info, 'wrong qualification plan')
    check_checkout(info, plan_row['baseline'])
    started = time.monotonic()
    folder = private / lane
    folder.mkdir()
    (folder / 'home').mkdir()
    ident = {'sha': info['candidate'], 'run_id': info['run_id'], 'run_attempt': info['run_attempt']}
    # safe_test owns import and home isolation and process custody. No job token or setting enters the test.
    env = child_env(folder, info, ident)
    ordinary = plan_row['ordinary']
    marker = {'size': 'size_ratchet and not serial and not integration', 'cost': f'scale and {ordinary}'}.get(lane, ordinary)
    prefix = ['/usr/bin/env', f"OURO_SIZE_RATCHET_BASE_REF={info['parent']}",
              'OURO_BOOK_GROWTH_MODE=block'] if lane == 'size' else []
    command = [sys.executable, '-m', 'pytest', '-o', 'addopts=', '-q', '--tb=short', '--continue-on-collection-errors',
               f'--timeout={per_test}', '-m', marker, '--ci-evidence-dir', str(folder / 'pytest')]
    if mode == 'listed':
        listing = folder / 'listed.txt'
        listing.write_bytes(('\n'.join(targets) + '\n').encode('utf-8'))
        command += [*sorted({test_path(t) for t in targets}), '--ci-listed', str(listing)]
    else:
        command += list(targets)
    argv = [sys.executable, '-I', '-S', 'scripts/safe_test.py', '--timeout', str(budget),
            '--evidence-dir', str(folder / 'safe'), '--', *prefix, *command]
    rc = subprocess.run(argv, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    report = case_facts(folder / 'pytest', lane, list(targets), mode, ident, info['system'])
    failed = bool(report['observed_failed_count'] or report['collection_failures'])
    if report['pytest_exit'] != rc:
        report['gaps'].append('pytest producer exit unavailable or different from wrapper exit')
    boundary = safe_facts(folder, rc, info)
    if not boundary['qualified']:
        report['gaps'].append('final command/custody proof incomplete')
    if boundary['source']['relation'] != 'same_bytes':
        report['gaps'].append('tested checkout source proof: ' + boundary['source']['relation'])
    try:
        check_checkout(info, plan_row['baseline'])
    except (PlanError, OSError, subprocess.SubprocessError):
        report['gaps'].append('could not re-prove the checkout after execution')
    status = 'failed' if failed else 'passed' if rc == 0 and not report['gaps'] else 'unknown'
    report.update(subject=info, system=info['system'], lane=lane, selection=mode, producer_exit=rc,
                  exit_meaning=EXIT_WORDS.get(rc, 'other exit'), boundary=boundary, status=status,
                  elapsed_seconds=int(time.monotonic() - started))
    write_json(public / 'receipts' / f'{lane}.json', report)
    print(f'{lane}: {status}; command exit {rc}; gaps {len(report["gaps"])}; observed {report["counts"]}')
    return int(status != 'passed')


def summary(public, info):
    ready_row = {}
    try:
        ready_row = load(public / 'receipts/ready.json')
    except (OSError, ValueError):
        pass
    rows = [f'## Post-5783 repair qualification: {info["system"]}', '',
            f"Candidate `{info['candidate']}`; tree `{info['candidate_tree']}`; parent `{info['parent']}`.",
            f"Carrier `{info['carrier_sha']}`; run `{info['run_id']}/{info['run_attempt']}`; "
            f"image `{info['image_os']}` `{info['image_version']}`.", '']
    if ready_row.get('test_child_encoding'):
        e = ready_row['test_child_encoding']
        rows += [f"Test child encoding: UTF-8 mode {e['utf8_mode']}, locale `{e['preferred']}`, filesystem "
                 f"`{e['filesystem']}`, piped stdout `{e['stdout_pipe']}`; autocrlf `{ready_row['autocrlf']}`; "
                 f"runner variables forcing encoding: {ready_row['runner_env_forces_encoding'] or 'none'}.", '']
    rows += ['| Lane | Qualification | Producer exit | Selected | Finished | Observed counts |', '|---|---|---:|---:|---:|---|']

    def receipt(name):
        try:
            value = load(public / 'receipts' / f'{name}.json')
            return value if value.get('subject') == info else {}
        except (OSError, ValueError, AttributeError):
            return {}

    plan_row = receipt('plan')
    incomplete = plan_row.get('status') != 'passed' or ready_row.get('subject') != info
    details = []
    if plan_row.get('status') != 'passed':
        details.append(f'- Selection: {plan_row.get("status", "missing receipt")}; {plan_row.get("reason", "")}.')
        if plan_row.get('missing_static'):
            details.append('  Missing: ' + labels(plan_row['missing_static']))
    for lane, spec in LANES.items():
        if info['system'] not in spec[2]:
            continue
        row = receipt(lane)
        if row.get('status') not in {'passed', 'failed', 'unknown'}:
            row = {'status': 'unknown: missing receipt'}
        incomplete |= row['status'] != 'passed'
        counts = ', '.join(f'{n} {v}' for n, v in sorted(row.get('counts', {}).items())) or 'unknown'
        rows.append(f'| {lane} | {row["status"]} | {row.get("producer_exit", "-")} | '
                    f'{row.get("selected", "-")} | {row.get("finished", "-")} | {counts} |')
        bad = {k: v for k, v in row.get('results', {}).items() if v != 'passed'}
        for name, why in sorted(bad.items()):
            word = f'failed in {why["failed_in"]}: {why["error"]}' if isinstance(why, dict) else str(why)
            details.append(f'- **{lane}:** {labels([name])} - {word}')
        if row.get('exit_meaning') and row.get('producer_exit') not in (0, None):
            details.append(f'- **{lane}:** {row["exit_meaning"]}.')
        for gap in row.get('gaps', []):
            details.append(f'- **{lane}, gap:** {gap}.')
    rows.append('')
    rows.append('**QUALIFIED**' if not incomplete else '**NOT QUALIFIED**')
    with Path(os.environ['GITHUB_STEP_SUMMARY']).open('a', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join([*rows, '', *details]) + '\n')
    return int(incomplete)


def main():
    verb, *args = sys.argv[1:]
    need(not args, 'unexpected arguments')
    info = identity()
    temp = Path(os.environ['RUNNER_TEMP'])
    public, private = temp / 'qual-3739-public', temp / 'qual-3739-private'
    if verb == 'plan':
        return plan(info, public, private)
    if verb == 'ready':
        return ready(info, public, private)
    if verb == 'summary':
        return summary(public, info)
    need(verb in LANES, 'unknown lane')
    return run(verb, info, private, public)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError, AttributeError, SyntaxError, IndexError,
            subprocess.SubprocessError) as error:
        # Public logs contain authored codes only.
        print(f'Qualification unavailable: {type(error).__name__}', file=sys.stderr)
        raise SystemExit(2) from None
