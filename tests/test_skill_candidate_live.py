"""Reviewed replacement, Live and script execution share a kernel lease across workers."""
import asyncio
import json
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import call_peers, extension_registry_state as registry, live_conversation as live
from ouroboros.call_protocol import CallSpec
from ouroboros.contracts.live_conversation import LiveConfig
from ouroboros.contracts.realtime import CatalogModel, ProviderCatalog, RealtimeRoute, RealtimeSetupError, RouteFacts
from ouroboros.extension_loader import unload_extension
from ouroboros.extension_plugin_api import PluginAPIImpl, _PluginAPIConfig
from ouroboros.skill_install_record import activation_journal_path
from ouroboros.skill_loader import SkillReviewState, compute_content_hash, save_enabled, save_review_state
from ouroboros.tools import skill_exec
from ouroboros.tools.registry import ToolContext


FEATURE, PROVIDER = 'test-live-feature', 'test-live-provider'
CONFIG = LiveConfig(enabled=True, provider=f'{PROVIDER}:voice')
FEATURE_KEY = f'{FEATURE}:call'
CREDENTIAL = 'GEMINI_API_KEY'
SCRIPT = 'test-script-reader'
_PROBE = """
import json
import sys
from ouroboros.extension_registry_state import live_skill_replacement_guard, realtime_load_refusal

results = []
for name in sys.argv[2:]:
    assert realtime_load_refusal(name) == ''  # the initiating worker has no server registry entries
    with live_skill_replacement_guard(sys.argv[1], name) as refusal:
        results.append(refusal)
print(json.dumps(results))
"""


def _worker(drive, *names):
    completed = subprocess.run([sys.executable, '-c', _PROBE, str(drive), *names],
                               cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
                               check=True, timeout=15)
    return json.loads(completed.stdout)


@pytest.fixture
def publications(tmp_path, monkeypatch):
    root = tmp_path / 'installed'

    def build_api(name, role):
        path = root / 'skills' / 'external' / name
        path.mkdir(parents=True)
        api = PluginAPIImpl(_PluginAPIConfig(skill_name=name, permissions=(role, 'read_settings'),
            env_allowlist=(CREDENTIAL,), granted_keys=(CREDENTIAL,), state_dir=root / 'state' / 'skills' / name,
            drive_root=root, settings_reader=lambda: {CREDENTIAL: 'synthetic'}, skill_dir=path))
        return api, path

    feature, feature_path = build_api(FEATURE, 'live_conversation')
    provider, provider_path = build_api(PROVIDER, 'realtime_provider')
    seen = SimpleNamespace(configure=0, work=[], ending=[])

    def configure():
        seen.configure += 1
        return CONFIG

    async def handler(_host):
        # No provider session is open here: a renewal can be between transports.
        assert registry.realtime_load_refusal(PROVIDER) == ''
        seen.work = await asyncio.to_thread(_worker, root, FEATURE, PROVIDER, 'unrelated')

    feature.register_live_conversation('call', handler, configure=configure)
    provider.register_realtime_provider('voice', route=RealtimeRoute('test_live', 'wss://example.invalid', 'test::'),
        session=lambda *_a, **_kw: pytest.fail('No transport is needed to verify call ownership.'),
        catalog=ProviderCatalog('Test engine', (CatalogModel('voice', 'Voice',
            RouteFacts(10000, 10000, 1000, 'provider', 'test', '2026-12-18'), default=True),), (CREDENTIAL,)))
    feature._publish_registrations(content_hash='feature-v1', skill_dir=str(feature_path))
    provider._publish_registrations(content_hash='provider-v1', skill_dir=str(provider_path))

    # Only the host transport is synthetic. Real configuration, turn run, owned handler and teardown execute.
    def no_work(*_a, **_kw):
        pass

    async def idle():
        await asyncio.Future()

    async def ready():
        pass

    def make_host(*_a):
        return SimpleNamespace(warm=no_work, check_opening=ready, watch_controls=idle, finish=ready,
            trace={}, observe=no_work, _session_opened=False, timing={},
            executor=SimpleNamespace(shutdown=no_work), wire=SimpleNamespace(close=no_work))

    monkeypatch.setattr(live, 'ConversationHost', make_host)
    monkeypatch.setattr(call_peers, 'get_hub', lambda _id: SimpleNamespace(input_audio_evidence=dict))
    monkeypatch.setattr(call_peers, 'close_hub', lambda _id, reason, **kw: seen.ending.append((reason, kw)))
    from supervisor import workers
    monkeypatch.setattr(workers, 'get_direct_chat_agent', lambda _id: None)
    try:
        yield root, feature_path, seen
    finally:
        unload_extension(FEATURE)
        unload_extension(PROVIDER)


def _call(root):
    with live.feature_configuration(FEATURE_KEY) as (spec, config):
        turn = live.LiveConversationTurn(spec, config, CallSpec('test-call', 1, config.provider, 'voice'),
                                         publish=lambda _: None)
    ctx = SimpleNamespace(task_id='test-call', is_direct_chat=True, drive_root=root)
    return turn.run(ctx, [], [], task={'origin_message_ref': {'synthetic': True}}, initial_effort='')[1]


def test_feature_configuration_allows_parallel_readers_and_releases_last_hold(publications):
    root, _path, _seen = publications
    with live.feature_configuration(FEATURE_KEY):
        with live.feature_configuration(FEATURE_KEY):
            assert _worker(root, FEATURE, PROVIDER) == ['skill_in_use', '']
        assert _worker(root, FEATURE) == ['skill_in_use']
    assert _worker(root, FEATURE) == ['']
    files = sorted((root / 'state' / 'live_skill_leases').iterdir())
    assert [p.name for p in files] == [f'skill-{FEATURE}.lock', f'skill-{PROVIDER}.lock']
    assert all(p.stat().st_size == 0 for p in files)


def test_turn_holds_feature_and_provider_between_connections_in_a_separate_worker(publications):
    root, _path, seen = publications
    result = _call(root)
    assert result['reason_code'] == 'finished'
    assert seen.work == ['skill_in_use', 'skill_in_use', '']
    assert _worker(root, FEATURE, PROVIDER) == ['', '']


def test_replacement_fences_new_configuration_and_provider_work(publications):
    root, _path, seen = publications
    with registry.live_skill_replacement_guard(root, FEATURE) as refusal:
        assert refusal == ''
        with pytest.raises(RealtimeSetupError, match='^skill_replacement_in_progress:'):
            with live.feature_configuration(FEATURE_KEY):
                pytest.fail('Configuration entered during replacement.')
    assert seen.configure == 0

    with registry.live_skill_replacement_guard(root, PROVIDER) as refusal:
        assert refusal == ''
        result = _call(root)
    assert result['reason_code'] == seen.ending[-1][0] == 'skill_replacement_in_progress'
    assert 'being replaced' in seen.ending[-1][1]['detail']
    assert not seen.work and _worker(root, FEATURE, PROVIDER) == ['', '']


def test_a_typed_refusal_reaches_the_room_row_typed_and_bare_words_stay_literal(publications, monkeypatch):
    from ouroboros import dialogue_store, i18n_memory
    from ouroboros.host_notice import notice_line
    from ouroboros.realtime_setup import call_ending
    from ouroboros.task_finalization import prepare_terminal_send_event
    from supervisor.message_ingress import _chat_record
    from tests._dialogue import confirm_first_use
    from tests.test_chat_history_paging import request

    # A producer template without a period (a missing model) still spells today's English exactly.
    gone = RealtimeSetupError('model_unavailable', "'gone' is not in this engine's catalog", model_id='gone')
    words, usage = call_ending('model_unavailable', 'infra_failed', "'gone' is not in this engine's catalog",
                               refusal=gone.notice)
    assert words == "Call ended: 'gone' is not in this engine's catalog. Its transcript is in this room."
    assert usage['host_notice_row']['notice']['parts'][1] == {
        'template': "{model} is not in this engine's catalog.", 'values': {'model': "'gone'"}}

    root, _path, seen = publications
    with registry.live_skill_replacement_guard(root, PROVIDER) as refusal:
        assert refusal == ''
        result = _call(root)
    template = '{skill} is being replaced. Try again when the replacement finishes.'
    sentence = template.format(skill=PROVIDER)
    words = f'Call ended: {sentence} Its transcript is in this room.'
    reason, closed = seen.ending[-1]
    assert closed == {'detail': sentence, 'notice': {'code': reason, 'template': template, 'values': {'skill': PROVIDER}}}
    row = result['host_notice_row']
    assert row == {'text': words, 'record': words, 'notice': {'code': 'call_ended_detail', 'parts': [
        {'template': 'Call ended:', 'values': {}}, {'template': template, 'values': {'skill': PROVIDER}},
        {'template': 'Its transcript is in this room.', 'values': {}}]}}

    # Drive the real terminal-event, chat-record and history projections. No engine label becomes a lookup key.
    confirm_first_use(root)
    task = {'id': 'test-call', 'chat_id': 1, 'root_task_id': 'test-call'}
    frame = prepare_terminal_send_event(root, task, words, result, {'text': words}, presence=False, custody_audit={})
    assert frame['role'] == 'system' and frame['text'] == frame['terminal_record'] == words
    _, record = _chat_record('out', 1, 0, frame['text'], task_id=task['id'],
                             message_meta={**frame['progress_meta'], 'role': frame['role']}, drive_root=root)
    dialogue_store.append(root, 'chat', record)
    status, page = request(root, chat_id='1')
    assert status == 200
    [said] = [message for message in page['messages'] if message['text'] == words]
    assert said['role'] == 'system' and said['notice']['parts'] == row['notice']['parts']
    ru = {'Call ended:': 'Звонок завершён:', template: '{skill} заменяется. Повторите, когда замена закончится.',
          'Its transcript is in this room.': 'Расшифровка в этой комнате.'}
    monkeypatch.setattr(i18n_memory, 'cached_memory', lambda _root, tag: {'entries': {
        i18n_memory.key_text(key): {'text': text} for key, text in ru.items()} if tag == 'ru' else {}})
    assert notice_line(said, 'ru', drive_root=root) == (
        f'Звонок завершён: {PROVIDER} заменяется. Повторите, когда замена закончится. Расшифровка в этой комнате.')
    assert notice_line(said, 'en', drive_root=root) == words

    # A refusal with no typed phrase (an engine's own words, braces and all) stays the literal value it always was.
    made = live.ConversationHost

    async def bare_refusal():
        raise RealtimeSetupError('provider_closed', 'Quota {left} is spent.')

    def refusing_host(*args):
        host = made(*args)
        host.check_opening = bare_refusal
        return host

    monkeypatch.setattr(live, 'ConversationHost', refusing_host)
    result = _call(root)
    assert seen.ending[-1] == ('provider_closed', {'detail': 'Quota {left} is spent.'})
    assert result['host_notice_row']['notice'] == {
        'code': 'call_ended_detail', 'template': 'Call ended: {detail}. Its transcript is in this room.',
        'values': {'detail': 'Quota {left} is spent'}}


def test_call_reports_failed_coordination_without_running_configure(publications):
    root, _path, seen = publications
    (root / 'state').mkdir(exist_ok=True)
    (root / 'state' / 'live_skill_leases').write_text('not a directory', encoding='utf-8')
    with registry.live_skill_replacement_guard(root, FEATURE) as refusal:
        assert refusal == 'live_coordination_unavailable'
    with pytest.raises(RealtimeSetupError, match='^live_coordination_unavailable:'):
        with live.feature_configuration(FEATURE_KEY):
            pytest.fail('Uncoordinated configuration entered.')
    assert seen.configure == 0


def test_old_publication_cannot_start_after_another_process_landed_its_replacement(publications):
    root, feature_path, seen = publications
    replacement = feature_path.with_name('staged')
    shutil.copytree(feature_path, replacement)  # same bytes, different installation
    with registry.live_skill_replacement_guard(root, FEATURE) as refusal:
        assert refusal == ''
        feature_path.rename(feature_path.with_name('previous'))
        replacement.rename(feature_path)
    # The server still has the old configure callback; the asynchronous reload has yet to run.
    with pytest.raises(RealtimeSetupError, match='^skill_changed:'):
        with live.feature_configuration(FEATURE_KEY):
            pytest.fail('Configuration from a replaced folder entered.')
    assert seen.configure == 0


@pytest.fixture
def script_skill(tmp_path, monkeypatch):
    drive = tmp_path / 'installed'
    scripts = drive / 'skills' / 'external' / SCRIPT / 'scripts'
    scripts.mkdir(parents=True)
    (scripts.parent / 'SKILL.md').write_text(f"""---
name: {SCRIPT}
description: Bounded script lease test.
version: 1.0.0
type: script
runtime: python3
timeout_sec: 45
scripts:
  - name: hold.py
    description: Wait for a test-owned release file, then import the companion module.
---
""", encoding='utf-8')
    (scripts / 'hold.py').write_text("""from pathlib import Path
import os, sys, time

state = Path(os.environ['OUROBOROS_SKILL_STATE_DIR'])
label = sys.argv[1]
(state / f'{label}.ready').touch()
end = time.monotonic() + 35
while not (state / f'{label}.release').exists():
    if time.monotonic() >= end:
        sys.exit('release not delivered')
    time.sleep(0.025)
from sibling import word
print(word)
""", encoding='utf-8')
    (scripts / 'sibling.py').write_text("word = 'original sibling'\n", encoding='utf-8')
    save_enabled(drive, SCRIPT, True)
    digest = compute_content_hash(scripts.parent)
    save_review_state(drive, SCRIPT, SkillReviewState(status='clean', content_hash=digest))
    monkeypatch.setenv('OUROBOROS_SKILLS_REPO_PATH', '')
    monkeypatch.setattr(skill_exec, '_resolve_runtime_binary', lambda _: (sys.executable, ''))
    return drive, tmp_path


def _run_script(drive, tmp_path, label):
    # The executing task may have a forked drive. Only its canonical drive shares the activation lock.
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path / label,
                      task_metadata={'budget_drive_root': str(drive)})
    return skill_exec._handle_skill_exec(ctx, skill=SCRIPT, script='hold.py', args=[label])


def _await_interpreter(state, label, run):
    end = time.monotonic() + 12
    while not (state / f'{label}.ready').exists():
        if run.done():
            pytest.fail(f'Script ended before reporting startup: {run.result()}')
        if time.monotonic() >= end:
            pytest.fail(f'Timed out waiting for script {label!r} to start')
        time.sleep(0.025)


def test_script_readers_overlap_and_exclude_cross_process_replacement_until_both_exit(script_skill):
    drive, tmp_path = script_skill
    state = drive / 'state' / 'skills' / SCRIPT
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = (pool.submit(_run_script, drive, tmp_path, label) for label in ('one', 'two'))
        try:
            _await_interpreter(state, 'one', first)
            _await_interpreter(state, 'two', second)
            assert _worker(drive, SCRIPT, 'unrelated') == ['skill_in_use', '']
            (state / 'one.release').touch()
            assert json.loads(first.result(timeout=8))['stdout'].strip() == 'original sibling'
            assert _worker(drive, SCRIPT) == ['skill_in_use']
        finally:
            for label in ('one', 'two'):
                (state / f'{label}.release').touch()
        assert json.loads(second.result(timeout=8))['stdout'].strip() == 'original sibling'
    assert _worker(drive, SCRIPT) == ['']


def test_script_admission_refuses_active_writer_before_reading_payload(script_skill, monkeypatch):
    drive, tmp_path = script_skill
    monkeypatch.setattr(skill_exec, 'find_skill', lambda *_: pytest.fail('payload lookup ran during replacement'))
    with registry.live_skill_replacement_guard(drive, SCRIPT) as refusal:
        assert refusal == ''
        result = _run_script(drive, tmp_path, 'blocked')
    assert 'SKILL_EXEC_BLOCKED' in result and 'skill_replacement_in_progress' in result


def test_script_admission_omits_conflict_from_unsettled_peer(script_skill):
    drive, tmp_path = script_skill
    peer = drive / 'skills' / 'external' / 'conflicting-peer'
    peer.mkdir()
    (peer / 'SKILL.md').write_text(f"""---
name: {peer.name}
description: Declares a symmetric conflict with the script test skill.
type: instruction
conflicts: [{SCRIPT}]
---
""", encoding='utf-8')
    save_enabled(drive, peer.name, True)
    result = _run_script(drive, tmp_path, 'peer-check')
    assert 'conflicts with enabled skills' in result and peer.name in result

    journal = activation_journal_path(drive, peer.name)
    journal.parent.mkdir(parents=True)
    journal.write_text('{}', encoding='utf-8')  # an unreadable decision remains unresolved
    (drive / 'state' / 'skills' / SCRIPT / 'peer-check.release').touch()
    assert json.loads(_run_script(drive, tmp_path, 'peer-check'))['stdout'].strip() == 'original sibling'
