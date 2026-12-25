import assert from 'node:assert/strict';
import test from 'node:test';

import { applyPayload, currentPayload, pendingMisses } from '../modules/i18n.js';
import { createLogRaw, logRawHtml } from '../modules/logs_raw.js';
import { installDom, restoreDom } from './chat_dom_fixture.js';

test('a Raw fold opened after a language change uses current labels; showing a loaded page rereads nothing', async () => {
    const prior = currentPayload();
    const sha256 = 'a'.repeat(64), source = { log: 'events', sha256 };
    const text = 'Literal <raw> log';
    const payload = { language: 'ru', english: false, entries: {
        'First page': { text: 'Первая страница' }, 'Next page': { text: 'Следующая страница' },
        Retry: { text: 'Повторить' }, 'Download full': { text: 'Скачать всё' },
    } };
    const calls = [];
    const env = installDom(async url => {
        calls.push(url);
        return { ok: true, json: async () => ({ source, representation: 'original', offset: 0,
            next_offset: text.length, total_bytes: 100, has_more: true, sha256, text }) };
    });
    let shown = true;
    const raw = createLogRaw({ visible: () => shown });
    try {
        applyPayload({ language: 'en', english: true, entries: {} });
        const fold = env.mount.appendChild(document.createElement('details'));
        fold.innerHTML = logRawHtml();
        const next = fold.querySelector('[data-raw-action="next"]');
        next.textContent = 'Next page';  // the flat double creates the button, but does not parse its text
        raw.bind(fold, () => ({ _raw: { source, ref: 'one-row', representation: 'original' } }));
        applyPayload(payload);
        raw.resayLabels();
        assert.equal(calls.length, 0, 'an unopened fold makes no read');
        fold.open = true;
        assert.equal(raw.toggled(fold), true);
        assert.equal(next.textContent, 'Следующая страница');
        assert.equal(fold.querySelector('.log-raw-download').textContent, 'Скачать всё');
        await new Promise(resolve => setImmediate(resolve));
        const pre = fold.querySelector('.log-raw');
        assert.equal(pre.textContent, text);
        assert.equal(next.hidden, false);
        assert.equal(calls.length, 1, 'only the normal opening read');
        shown = false;
        raw.exposure();
        applyPayload({ ...payload, entries: {} });
        shown = true;
        const misses = pendingMisses().length;
        next.focus();
        pre.scrollTop = 10;
        raw.exposure();
        assert.equal(document.activeElement, next);
        assert.equal(next.textContent, 'Next page');
        assert.equal(pre.textContent, text);
        assert.equal(pre.scrollTop, 10);
        assert.equal(pendingMisses().length, misses);
        assert.equal(calls.length, 1);
    } finally { raw.remove(env.mount); restoreDom(env.prior); applyPayload(prior); }
});
