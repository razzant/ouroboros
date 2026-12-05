"""One serial, keyless acceptance pass for native Telegram work-status translations.
Run on an isolated Ubuntu Actions runner, under scripts/safe_test.py.
Arguments: reviewed parent, tree, product commit and output XML. This file never enters the product branch.
The reseed compares the previous bundled Telegram release and the reviewed release in a fresh, disabled profile.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from xml.etree import ElementTree

repo = Path.cwd().resolve()
base, tree, product, xml_path = sys.argv[1:5]
scratch = Path(os.environ['OUROBOROS_TEST_TEMP_ROOT']).resolve()
root = Path(os.environ['OUROBOROS_DATA_DIR']).resolve()
assert repo == Path(os.environ['OUROBOROS_REPO_DIR']).resolve()
assert scratch not in repo.parents and repo not in scratch.parents
assert all(len(oid) == 40 and all(c in '0123456789abcdef' for c in oid) for oid in (base, tree, product))
assert root.is_relative_to(scratch) and Path.home().resolve().is_relative_to(scratch)


def git(*args):
    return subprocess.check_output(['git', '-C', str(repo), *args], timeout=30)


def bind():
    assert git('rev-parse', 'HEAD^').decode().strip() == product
    assert git('rev-parse', f'{product}^').decode().strip() == base
    assert git('rev-parse', f'{product}^{{tree}}').decode().strip() == tree
    assert git('diff', '--name-only', product, 'HEAD').decode().splitlines() == [
        '.github/workflows/ui-browser-push.yml', 'tests/_tg_status_ci_profile.py',
        'tests/test_tmp_tg_status_translation.py',
    ]
    assert not git('status', '--porcelain', '--untracked-files=no')


bind()
print(f'Subject: base={base} product={product} product_tree={tree} Python={sys.version.split()[0]}', flush=True)
os.environ['OURO_SIZE_RATCHET_BASE_REF'] = base
sys.path.insert(0, str(repo))


def reseed():
    from ouroboros import config
    from ouroboros.skill_builtin import install_builtin_skill, reseed_changed_builtins
    from ouroboros.skill_install_record import read_install_record
    from ouroboros.skill_loader import compute_content_hash, find_skill, load_enabled, save_enabled
    assert Path(config.DATA_DIR).resolve() == root and Path(config.SETTINGS_PATH).resolve().is_relative_to(scratch)
    seed = repo / 'skills' / 'telegram'
    pin = json.loads((repo / 'tests' / 'fixtures' / 'builtin_skill_versions.json').read_text())['telegram']
    previous_pin = json.loads(git('show', f'{base}:tests/fixtures/builtin_skill_versions.json'))['telegram']
    with tempfile.TemporaryDirectory(prefix='tg-reseed-', dir=scratch) as temp:
        old = Path(temp) / 'old'
        source = old / 'telegram'
        source.mkdir(parents=True)
        with tarfile.open(fileobj=io.BytesIO(git('archive', '--format=tar', f'{base}:skills/telegram')), mode='r:') as ar:
            for member in ar:
                rel = PurePosixPath(member.name)
                assert not rel.is_absolute() and '..' not in rel.parts
                if member.isdir():
                    continue
                assert member.isreg() and rel.parts
                file = source / rel
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(ar.extractfile(member).read())
        initial = install_builtin_skill('telegram', drive_root=root, seed_dir=old, turn_on_when_ready=False)
        assert initial['ok'], initial
        previous = find_skill(root, 'telegram')
        assert previous.manifest.version == previous_pin['version'] != pin['version']
        assert previous.content_hash == previous_pin['content_hash'] == initial['digest']
        save_enabled(root, 'telegram', False, actor='owner_ui')
        state = root / 'state' / 'skills' / 'telegram'
        (state / 'settings.json').write_text('{"test_marker":"synthetic-reseed"}\n', encoding='utf-8')
        saved = {name: (state / name).read_bytes() for name in ('settings.json', 'enabled.json')}
        problems = []
        assert reseed_changed_builtins(root, seed_dir=seed.parent, failures=problems) == 1 and not problems, problems
        now = find_skill(root, 'telegram')
        installed = Path(now.skill_dir).resolve()
        assert installed.is_relative_to(root) and not now.load_error
        assert now.manifest.version == pin['version']
        assert now.content_hash == compute_content_hash(seed) == pin['content_hash']
        assert read_install_record(root, 'telegram')['release']['digest'] == now.content_hash
        assert now.content_hash != initial['digest'] and not load_enabled(root, 'telegram')
        assert saved == {name: (state / name).read_bytes() for name in saved}
        for name in ('SKILL.md', 'plugin.py', 'lib/telegram_health.py', 'lib/telegram_i18n.py', 'lib/telegram_api.py'):
            assert (installed / name).read_bytes() == (seed / name).read_bytes()
        print('RESEED', json.dumps({'previous': previous.manifest.version, 'version': now.manifest.version,
                                    'digest': now.content_hash, 'switch': 'off', 'state_preserved': sorted(saved)}), flush=True)


# Positional paths avoid collection of the whole monorepo for the size marker.
size = [f'tests/test_smoke.py::{name}' for name in (
    'test_no_oversized_modules', 'test_size_ratchet_manifest_matches_live_tree',
    'test_size_ratchet_transition_against_explicit_base', 'test_no_extremely_oversized_functions')]
size += [f'tests/test_reference_book_budgets.py::{name}' for name in (
    'test_a_change_does_not_grow_the_body_map', 'test_every_book_chapter_fits_one_default_read',
    'test_a_change_does_not_grow_bible_or_the_prompts')]
size += ['tests/test_repo_health_smoke.py::test_checked_in_manifest_generator_check_is_exact']
profile = [f'tests/{name}.py' for name in (
    'test_work_status', 'test_telegram_health_tasks', 'test_telegram_i18n', 'test_ui_translation',
    'test_ui_i18n_memory', 'test_ui_i18n_api', 'test_work_projection_web_fixture', 'test_client_contract_doc',
    'test_transport_commands', 'test_host_notice', 'test_ui_translation_owner_pins')]
profile += ['tests/test_builtin_skill_source.py::test_a_bundled_skill_payload_changes_only_with_its_version',
            'tests/test_generated_inventories.py::test_ui_control_text_inventory_is_byte_identical',
            'tests/test_domain_manifest.py::test_no_cross_domain_literal_copies_beyond_the_baseline',
            'tests/test_repo_health_smoke.py::test_a_touched_module_of_1001_to_1600_lines_needs_a_band_rationale']
start = time.monotonic()
node = (os.environ.get('OUROBOROS_PINNED_NODE_CARRIED') or os.environ.get('PLAYWRIGHT_NODEJS_PATH')
        or shutil.which('node'))
assert node and Path(node).is_file(), 'an actual Node interpreter is required'
xml = Path(xml_path)
print('PHASE pytest', flush=True)
pytest_result = subprocess.run([sys.executable, '-m', 'pytest', '-o', 'addopts=', '-n0', '-q', '--tb=short', '--durations=6',
                f'--ci-evidence-dir={xml.parent / "facts" / "profile"}',
                f'--junitxml={xml}', *profile, *size], check=False)
assert xml.is_file(), 'pytest produced no JUnit report'
cases = ElementTree.parse(xml).findall('.//testcase')
passed = {case.attrib['name'] for case in cases if not any(case.find(tag) is not None
                                                            for tag in ('error', 'failure', 'skipped'))}
assert {item.split('::')[1] for item in size} <= {case.get('name') for case in cases}, 'size checks did not all execute'
must_pass = {
    'test_the_three_panel_presses_translate_frames_once_and_keep_names_here',
    'test_a_panel_asks_again_for_what_a_full_or_failing_queue_did_not_take',
    'test_a_recorded_plural_form_and_a_persons_wording_are_kept',
    'test_a_row_someone_emptied_is_empty_on_a_panel_and_a_button_keeps_its_words',
    'test_every_bridge_table_is_registered_with_the_generator',
    'test_a_technical_pause_is_said_in_the_hosts_words_only',
    'test_a_panel_that_asks_while_an_ordinary_batch_is_out_stays_quiet',
    'test_a_failed_panel_request_waits_for_the_next_press_and_a_windows_own_does_not',
    'test_a_failed_ordinary_run_says_nothing_and_the_next_frame_covers_the_quiet_write',
    'test_a_panels_request_asked_again_in_smaller_batches_never_takes_another_row',
    'test_a_key_asked_for_again_while_it_is_out_keeps_its_attempts',
    'test_an_older_bridges_composed_sentence_is_let_go_and_its_text_can_still_be_asked_for',
    'test_the_web_fixture_is_the_servers_projection',
    'test_a_panel_buys_its_own_words_and_leaves_another_english_to_whoever_asked',
    'test_a_failed_panel_gives_an_ordinary_request_back_as_it_was[False]',
    'test_a_failed_panel_gives_an_ordinary_request_back_as_it_was[True]',
    'test_a_panels_row_keeps_its_attempts_only_for_the_same_english',
    'test_a_panel_never_translates_the_catalogs_other_english_as_its_own',
    'test_a_press_that_changes_nothing_in_the_queue_writes_nothing',
    'test_a_stale_report_the_catalog_overrules_is_served_as_before',
    'test_a_frame_is_checked_and_enqueued_under_one_lock_and_one_it_is_older_than_sends_nothing',
    'test_a_frame_no_running_loop_took_settles_nothing_and_the_next_heard_run_tells_it_once',
    'test_a_panel_leaves_a_windows_other_english_under_a_text_key_as_it_was',
    'test_a_persons_or_an_imports_wording_of_the_exact_sentence_holds_before_and_after_generation',
    'test_a_pooled_worker_pin_reaches_an_open_window_through_its_host',
    'test_a_settings_frame_covers_a_quiet_write_and_a_windows_own_batch_still_says_itself[import_after_the_write]',
    'test_a_settings_frame_covers_a_quiet_write_and_a_windows_own_batch_still_says_itself[import_before_its_record]',
    'test_a_settings_frame_covers_a_quiet_write_and_a_windows_own_batch_still_says_itself[regenerate]',
    'test_a_taken_frame_settles_the_quiet_write_it_covers_however_its_root_and_language_are_spelled',
    'test_a_tasks_press_asks_only_for_the_words_its_page_shows',
    'test_a_cut_reason_asks_only_for_the_clauses_its_page_shows',
    'test_a_second_tasks_press_says_the_translated_start_of_a_reason_whose_cut_clause_it_lacks',
    'test_an_exact_wording_standing_in_for_an_unfinished_template_asks_for_none_of_its_words',
    'test_draft_says_what_the_memory_has_and_where_each_english_piece_starts',
    'test_a_window_does_not_read_an_older_rows_words_for_another_english_and_the_file_keeps_them',
    'test_an_older_stores_template_is_named_by_its_hash_and_nothing_else_is_adopted[template]',
    'test_an_older_stores_template_is_named_by_its_hash_and_nothing_else_is_adopted[key]',
    'test_an_older_stores_template_is_named_by_its_hash_and_nothing_else_is_adopted[other]',
    'test_an_older_stores_template_is_named_by_its_hash_and_nothing_else_is_adopted[unhashed]',
    'test_the_misses_of_a_window_not_given_an_older_row_name_its_template_or_buy_the_keys_own_english',
    'test_a_name_the_memory_could_not_write_goes_back_to_the_queue_as_it_was',
    'test_regenerate_between_taking_an_older_row_and_naming_it_does_not_drop_the_request',
    'test_a_press_is_not_served_by_an_older_stores_words_for_another_english[generated]',
    'test_a_press_is_not_served_by_an_older_stores_words_for_another_english[owner]',
    'test_a_press_is_not_served_by_an_older_stores_words_for_another_english[imported]',
    'test_a_text_keys_request_of_the_same_english_is_one_whoever_asked',
    'test_unseen_names_the_parts_whose_own_words_a_cut_hides_whole',
    'test_a_windows_template_queued_while_a_presss_batch_is_out_is_served_only_by_its_own_english[other_english]',
    'test_a_windows_template_queued_while_a_presss_batch_is_out_is_served_only_by_its_own_english[same_english]',
    'test_a_table_registered_anew_while_a_panels_batch_is_put_together_does_not_reword_it',
    'test_an_emptied_title_over_an_emptied_line_says_english_and_one_emptied_row_is_kept',
    'test_format_fills_the_fields_str_format_reads_so_an_escaped_slot_never_drops_the_value',
    'test_pin_replaces_a_generated_wording_and_hands_on_a_refresh',
    'test_search_never_calls_a_telegram_panels_own_request_queued_for_the_generator',
    'test_status_and_its_refresh_keep_every_line_under_a_title_whose_slot_is_escaped',
    'test_the_counts_a_person_reads_leave_out_a_telegram_panels_own_row_and_keep_it_queued',
    'test_what_a_person_is_shown_as_waiting_counts_the_ordinary_rows_and_leaves_the_others_queued',
}
assert must_pass <= passed, f'required cases did not pass: {sorted(must_pass - passed)}'
if pytest_result.returncode:
    raise SystemExit(pytest_result.returncode)
print('PHASE keyless Node', subprocess.check_output([node, '--version'], text=True).strip(), flush=True)
subprocess.run([node, '--test', '--test-concurrency=1', *(
    f'web/tests/{module}.test.js' for module in ('work_status', 'i18n', 'task_control_menu'))], check=True)
print('PHASE bundled reseed', flush=True)
os.environ['OUROBOROS_TRUST_NATIVE_SEEDED_SKILLS'] = 'true'
reseed()
bind()
assert {item.split('::')[1] for item in size} <= passed, 'size checks did not all pass'
print(f'TG_STATUS_PROFILE_PASSED {tree} in {time.monotonic() - start:.1f}s', flush=True)
