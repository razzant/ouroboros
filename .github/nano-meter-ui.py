"""Run a two-client Nano meter check under safe_test in a keyless Linux checkout.

Usage: python -I -B nano-meter-ui.py PIN_ROOT DEST LABEL
Hosts the candidate UI and both real settings GETs, sharing one synthetic saved document.
Pinned Qwen vocab/template provide the input counts, without loading weights or generating.
"""
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import urlsplit
import hashlib
import json
import os
import re
import sys


def main():
    pins_root, dest, label = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    repo = Path.cwd().resolve()
    assert (repo / 'web/modules/settings_main_memory.js').is_file() and re.fullmatch(r'[a-z0-9-]+', label)
    boundary = Path(os.environ['OUROBOROS_TEST_TEMP_ROOT']).resolve(strict=True)
    profile = Path(os.environ['OUROBOROS_DATA_DIR']).resolve()
    settings_path = Path(os.environ['OUROBOROS_SETTINGS_PATH']).resolve()
    assert boundary.name.startswith('ob-') and profile == boundary / 'data'
    assert settings_path == profile / 'settings.json' and not settings_path.exists()
    assert not (profile / 'memory' / 'identity.md').exists(), 'fixture requires a disposable profile'
    profile.mkdir(exist_ok=True)
    out = dest / ('meter-ui-' + label)
    out.mkdir()
    sys.path[:0] = [str(repo), str(pins_root / 'nano-ref-wheels')]

    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient
    from ouroboros import config, local_model, local_model_server
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.gateway import settings as gateway
    from ouroboros.memory import Memory
    from ouroboros.nano_budget_reference import MIXED, prompt_sha
    from scripts.nano_reference_capacity import MODELS, read_pin, reference_counter
    from tests.settings_browser_helpers import SETTLED, go_back, open_settings, settings_page
    from tests.test_subscription_setup_browser import subscription_ui

    assert Path(config.SETTINGS_PATH).resolve() == settings_path
    _, _, bos, pins = MODELS['qwen35']
    render, tokenize = reference_counter({
        name: read_pin(pins_root / 'nano-ref-assets' / 'qwen35' / name, pin, '', False)
        for name, pin in pins.items()
    }, bos)
    binding = {'confirmed': True, 'context_window': 80000, 'port': 7817, 'process_id': 23}
    base = {'USE_LOCAL_MAIN': True, 'OUROBOROS_CONTEXT_MODE': 'nano', 'LOCAL_MODEL_PORT': 7817,
            'LOCAL_MODEL_SOURCE': 'Qwen/Qwen3.5-9B', 'LOCAL_MODEL_FILENAME': 'Qwen3.5-9B-Q8_0.gguf'}
    key = 'OUROBOROS_MODEL_CONTEXT_WINDOWS'
    revisions = {'A': base}
    saved = 'A'
    busy = False
    history, frames = [], []

    def save_fixture(revision):
        nonlocal saved
        content = json.dumps(revisions[revision]).encode()
        staged = settings_path.with_suffix('.fixture-next')
        staged.write_bytes(content)
        staged.replace(settings_path)
        saved = revision

    def exact(payload, *, expected_port, loaded_only):
        assert expected_port == binding['port'] and loaded_only
        if busy:
            return {'reason': 'count_busy', 'input_is_exact': False}
        rendered = render(payload['messages'], payload.get('tools'),
                          arguments=local_model_server.template_arguments(payload), text=True)
        return {**binding, 'input_is_exact': True, 'input_tokens': tokenize(rendered),
                'reference_text_tokens': tokenize(MIXED), 'tokenizer_template_provenance': {
                    'source': 'serving_llama_formatter', 'library_version': 'pinned-qa',
                    'formatter': 'qwen35', 'rendered_prompt_sha256': prompt_sha(rendered)}}

    manager = SimpleNamespace(serving_context_evidence=lambda **_: dict(binding), serving_artifact=lambda: {},
                              measure_prepared_input=exact)
    from ouroboros import memory_budget_counter

    @contextmanager
    def builtin(observed_manager, bound):
        assert observed_manager is manager and bound == binding
        def count(payload):
            return exact(payload, expected_port=bound['port'], loaded_only=True)
        @contextmanager
        def open_batch():
            audit = []
            def checked(payload):
                public = payload['messages'][0]['content'] == 'Keep the owner’s words.'
                assert public == (not audit)
                audit.append(public)
                return count(payload)
            yield checked
            assert audit == [True,False,False,False]
        yield SimpleNamespace(probe=count, open_batch=open_batch), bound

    memory = Memory(profile, repo)
    value = 'Synthetic memory, for the Nano budget browser check. Запомнить это решение.\n' * 35
    path, budget_query = '/api/settings', 'main_memory_budget=1'

    with ExitStack() as stack:
        stack.enter_context(patch.object(local_model, 'get_manager', lambda **_: manager))
        stack.enter_context(patch.object(memory_budget_counter, 'built_in_counter', builtin))
        stack.enter_context(patch.object(local_model, 'local_dispatch_port', lambda: binding['port']))
        save_fixture('A')
        memory.ensure_files()
        memory.identity_path().write_text(value, encoding='utf8')
        assert ChronicleStore(profile).ensure_activated(wait=True)['kind'] == 'activation'
        app = Starlette(routes=[Route(path, gateway.api_settings_get, methods=['GET'])])
        app.state.drive_root = profile
        app.state.port_file = profile / '.fixture-port'
        app.state.bind_host = '127.0.0.1'
        api = stack.enter_context(TestClient(app))
        ui = stack.enter_context(contextmanager(subscription_ui.__wrapped__)())

        def client(name, width, height, theme):
            page = ui['new_page'](viewport={'width': width, 'height': height}, has_touch=width < 720)
            # Per-client faults affect transport only. Both normal responses use the same real handler and file.
            faults = {'advance_on_measurement': None, 'omit_display_tokens': False}
            reads, meters = [], []

            def answer(route):
                assert route.request.method == 'GET'
                query = urlsplit(route.request.url).query
                if query and (advance := faults.pop('advance_on_measurement', None)):
                    save_fixture(advance)
                before = settings_path.read_bytes()
                result = api.get(path + ('?' + query if query else ''))
                assert result.status_code == 200, (result.status_code, result.text[:500])
                assert settings_path.read_bytes() == before
                payload = result.json()
                row = {'client': name, 'revision': saved, 'kind': 'meter' if query else 'settings'}
                if query:
                    assert result.headers.get('cache-control') == 'no-store'
                    row.update(fact=payload)
                    meters.append(row)
                else:
                    tokens = payload['_meta']['tokens']
                    row.update(window_token=tokens[key], intentional_missing_tokens=faults['omit_display_tokens'])
                    reads.append({**row, 'tokens': tokens})
                    if faults['omit_display_tokens']:
                        del payload['_meta']['tokens']
                history.append(row)
                route.fulfill(status=result.status_code, json=payload,
                              headers={'cache-control': result.headers.get('cache-control', 'no-store')})

            page.route(lambda url: urlsplit(url).path == path and urlsplit(url).query in ('', budget_query), answer)
            page.goto(ui['url'] + '/#settings')
            page.wait_for_function('() => Boolean(window.__ouroSettings && window.ouroTheme)')
            page.evaluate('theme => window.ouroTheme.set(theme)', theme)
            meter = page.locator('[data-settings-page="models"] [data-main-memory]')
            return SimpleNamespace(page=page, meter=meter, name=name, width=width, reads=reads, meters=meters, faults=faults,
                                   summary=meter.locator('summary'), detail=meter.locator('p'))

        def wait_line(tab, text):
            tab.page.wait_for_function('''text => [...document.querySelectorAll('[data-settings-page="models"] [data-main-memory]')]
                .some(el => !el.hidden && el.getClientRects().length && el.querySelector('summary').textContent.includes(text))''',
                arg=text, timeout=15000)

        def refresh(tab, count=1):
            tab.page.evaluate('''count => {
                for (let i = 0; i < count; i++) window.dispatchEvent(new CustomEvent('ouro:settings-page-shown',
                    {detail:{path:'models', place:'settings'}}));
            }''', count)

        def measured(tab, revision, expected):
            try:
                wait_line(tab, expected)
            except Exception:
                print('Last meter status:', [(r['fact'].get('status'), r['fact'].get('reason')) for r in tab.meters[-2:]])
                raise
            row = tab.meters[-1]
            fact = row['fact']
            assert row['revision'] == revision and fact['status'] == 'measured', row
            assert fact['reference'] == 'qwen35' and fact['used_tokens'] > 0 and fact['write_limited'] is False, fact
            w = fact['window_tokens']
            assert fact['reply_reserve_tokens'] == 8192 and fact['work_reserve_tokens'] == max(15000, (3*w+15)//16)
            assert fact['available_tokens'] == w - 8192 - max(15000, (3*w+15)//16) - fact['frame_tokens'] - fact['installation_tokens']
            assert fact['settings_tokens'] and any(
                r['revision'] == revision and not r['intentional_missing_tokens']
                and all(r['tokens'].get(k) == v for k, v in fact['settings_tokens'].items())
                for r in tab.reads
            ), (row, [r['revision'] for r in tab.reads])
            expected_counts = tab.page.evaluate('''([used, available]) => {
                const fmt = new Intl.NumberFormat(); return `${fmt.format(used)} of ${fmt.format(available)} tokens`;
            }''', [fact['used_tokens'], max(0, fact['available_tokens'])])
            assert expected_counts in tab.summary.inner_text() and 'writes unrestricted' in tab.summary.inner_text()
            return fact

        def frame(tab, name):
            tab.meter.scroll_into_view_if_needed()
            bounds = tab.meter.bounding_box()
            assert bounds and bounds['x'] >= 0 and bounds['x'] + bounds['width'] <= tab.width + 1, bounds
            img = out / f'{label}-{tab.name}-{name}.png'
            tab.page.screenshot(path=str(img), animations='disabled')
            frames.append({'client': tab.name, 'state': name, 'bbox': bounds, 'summary': tab.summary.inner_text(),
                           'detail': tab.detail.inner_text() if tab.detail.is_visible() else '',
                           'screenshot_sha256': hashlib.sha256(img.read_bytes()).hexdigest()})

        desktop = client('desktop-dark', 1100, 750, 'dark')
        phone = client('phone-light', 390, 844, 'light')
        open_settings(desktop.page, 'models')
        a = measured(desktop, 'A', 'writes unrestricted')
        assert not a['excess_tokens']
        revisions['B'] = {**base, key: {'main': a['frame_tokens'] + a['installation_tokens']
                                                       + a['reply_reserve_tokens'] + a['work_reserve_tokens'] + 100}}
        frame(desktop, 'A-closed')
        desktop.summary.click()
        assert desktop.detail.is_visible() and 'Presence' in desktop.detail.inner_text()
        assert 'reference web request' in desktop.detail.inner_text()
        assert 'does not stop memory writes' in desktop.detail.inner_text()
        frame(desktop, 'A-open')
        open_settings(phone.page, 'models')
        measured(phone, 'A', 'writes unrestricted')
        frame(phone, 'A')

        # Delay one genuine response after the HTTP exchange. Abort cannot recall its already received bytes.
        desktop.page.evaluate('''() => {
            const original = window.fetch.bind(window);
            window.fetch = async (url, options) => {
                if (!String(url).endsWith('main_memory_budget=1')) return original(url, options);
                window.fetch = original;
                const result = await original(url, options);
                const body = await result.text();
                await new Promise(resolve => { window.releaseOldMeter = resolve; });
                return new Response(body, {status: result.status, headers: result.headers});
            };
        }''')
        preceding = len(desktop.meters)
        refresh(desktop, 3)
        desktop.page.wait_for_function('() => Boolean(window.releaseOldMeter)')
        desktop.page.evaluate(SETTLED)
        assert len(desktop.meters) == preceding + 1 and desktop.meters[-1]['revision'] == 'A'
        save_fixture('B')
        refresh(desktop)
        b = measured(desktop, 'B', 'tokens over budget')
        assert a['settings_tokens'][key] != b['settings_tokens'][key] and b['excess_tokens'] > 0
        b_line = desktop.summary.inner_text()
        desktop.page.evaluate('() => window.releaseOldMeter()')
        desktop.page.evaluate(SETTLED)
        assert desktop.summary.inner_text() == b_line, 'late A repainted B'
        assert len(desktop.meters) == preceding + 2
        frame(desktop, 'B')

        # Cover Models in client 2; a batch of refresh signals cannot start a read there.
        settings_page(phone.page, 'models').locator('.models-main-row').click()
        settings_page(phone.page, 'models/role/main').wait_for(state='visible')
        phone.page.evaluate(SETTLED)
        before = len(phone.meters)
        refresh(phone, 3)
        phone.page.evaluate(SETTLED)
        assert len(phone.meters) == before and not phone.meter.is_visible()
        assert go_back(phone.page) == 'models'
        measured(phone, 'B', 'tokens over budget')
        frame(phone, 'B')

        # Race: real settings GET sees B, first real meter GET sees A. A new settings GET must follow.
        n = len(phone.meters)
        h = len(history)
        phone.faults['advance_on_measurement'] = 'A'
        refresh(phone, 3)
        phone.page.wait_for_function('''() => {
            const summary = document.querySelector('[data-main-memory] summary');
            return summary?.textContent.includes('writes unrestricted') && !summary.textContent.includes('over budget');
        }''', timeout=15000)
        measured(phone, 'A', 'writes unrestricted')
        assert len(phone.meters) == n + 2, phone.meters[n:]
        new = [row for row in history[h:] if row['client'] == phone.name]
        first_meter = next(i for i, row in enumerate(new) if row['kind'] == 'meter')
        assert any(r['kind'] == 'settings' and r['revision'] == 'B' for r in new[:first_meter])
        retry_meter = next(i for i in range(first_meter + 1, len(new)) if new[i]['kind'] == 'meter')
        assert any(r['kind'] == 'settings' and r['revision'] == 'A' for r in new[first_meter + 1:retry_meter])

        # Missing web revision is an explicit JS transport fault, not a fabrication of meter values.
        before = len(phone.meters)
        phone.faults['omit_display_tokens'] = True
        refresh(phone)
        wait_line(phone, 'measurement unavailable')
        assert len(phone.meters) == before and 'settings could not be read' in phone.detail.text_content()
        phone.faults['omit_display_tokens'] = False
        busy = True
        refresh(phone)
        phone.page.wait_for_function('''() => document.querySelector('[data-main-memory] p')?.textContent.includes('busy with a reply')''')
        fact = phone.meters[-1]['fact']
        assert fact['reason'] == 'count_busy' and 'used_tokens' not in fact and fact['write_limited'] is False
        phone.summary.click()
        frame(phone, 'busy')
        busy = False
        assert not any(p.startswith(('/api/settings', '/api/owner/')) for p, _ in ui['posts']), ui['posts']
        assert memory.identity_path().read_text(encoding='utf8') == value
        assert settings_path.read_bytes() == json.dumps(revisions['A']).encode()
        desktop.page.close()
        phone.page.close()

    report = {'frontend': 'web/modules/model_roles.js', 'requests': [{**row, **({'fact': {k: v for k, v in row['fact'].items() if k != 'settings_tokens'}} if 'fact' in row else {})} for row in history], 'screens': frames,
              'fixture': 'Candidate Settings UI in two browser clients; real settings GET + budget GET from one disposable file; pinned Qwen vocabulary/template, fixture process and busy lock outcome, no inference. Revision switching is an explicit edit of only the disposable fixture; no Settings POST.'}
    (out / f'facts-{label}.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf8')
    print([(row['client'], row['state'], row['summary']) for row in frames])
    print('UI_METER_CHECK_OK')


if __name__ == '__main__':
    main()
