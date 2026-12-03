"""Small text that wraps reads at the scale's leading; compact one-line controls keep theirs (DESIGN "Type scale").

The issue's named captions are laid out in the real page with the product's own sheets, in a column narrow enough to
wrap them, and the compact controls beside them on one line. Uses the real UI on a static-server fixture; never starts
the runtime or reads live data."""
from __future__ import annotations

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.test_design_system_gate_browser import save_evidence, seed_page, settle

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

# Each caption as its renderer composes it: its own classes, the role it shares an element with (a `.ui-status`, a
# `.ui-field`) and the parent whose leading it sits in, where that matters.
CAPTIONS = [
    ('.voice-offer-note', 'p', ''), ('.skills-read-more', 'button', ''), ('.skills-detail-label', 'span', 'skills-detail-row'),
    ('.skills-browse-status.ui-status', 'p', ''), ('.nav-projects-more', 'button', ''), ('.updates-branch', 'div', ''),
    ('.updates-empty', 'p', ''), ('.chat-file-meta', 'span', ''), ('.room-archive-files', 'div', ''),
    ('.chat-quiz-more', 'button', ''), ('.available-subagent-purpose.ui-field', 'label', ''),
    ('.resource-provenance', 'p', ''), ('.files-preview-meta', 'div', ''), ('.skills-load-error', 'div', ''),
]
# Compact controls that are one line by design, each in the parent it stands in.
COMPACT = [
    ('.status-badge', 'span', ''), ('.msg-time', 'div', 'chat-bubble assistant'), ('.sender', 'div', 'chat-bubble assistant'),
    ('.chat-live-phase', 'span', ''), ('.filter-chip', 'button', ''), ('.btn.btn-sm', 'button', ''),
    ('.chat-find-count', 'span', ''),
]
LAYOUT = """([captions, compact]) => {
    const holder = document.createElement('div');
    holder.style.cssText = 'position:absolute; inset-inline-start:0; top:0; width:170px; visibility:hidden';
    document.body.append(holder);
    const make = ([classes, tag, parent], text) => {
        const outer = document.createElement('div');
        if (parent) outer.className = parent;
        const node = document.createElement(tag);
        node.className = classes.split('.').filter(Boolean).join(' ');
        const words = document.createTextNode(text);
        node.append(words);
        outer.append(node);
        holder.append(outer);
        const range = document.createRange();
        range.selectNodeContents(words);
        const style = getComputedStyle(node);
        const fact = { rule: classes, size: parseFloat(style.fontSize), leading: style.lineHeight,
            lines: new Set([...range.getClientRects()].map((r) => Math.round(r.top))).size,
            height: node.getBoundingClientRect().height };
        outer.remove();
        return fact;
    };
    const long = 'A long caption with several words at the reader chosen size, in a narrow column. ';
    const facts = { captions: captions.map((each) => make(each, long.repeat(2))), compact: compact.map((each) => make(each, 'Ready')) };
    holder.remove();
    return facts;
}"""


@pytest.fixture(params=['webkit', 'chromium'])
def leading_ui(request, monkeypatch):
    monkeypatch.setenv('OUROBOROS_UI_BROWSER_ENGINE', request.param)
    ui = request.getfixturevalue('subscription_ui')
    ui['engine'] = request.param
    return ui


def test_wrapping_small_text_takes_the_meta_leading_and_compact_controls_keep_theirs(leading_ui, tmp_path):
    page = seed_page(leading_ui, 1230, 838)
    facts = {}
    try:
        page.goto(leading_ui['url'] + '/')
        page.wait_for_selector('#chat-input', state='attached')
        settle(page)
        facts = page.evaluate(LAYOUT, [CAPTIONS, COMPACT])
    finally:
        save_evidence(tmp_path, f'small-text-leading-{leading_ui["engine"]}', facts)
        page.close()
    for caption in facts['captions']:
        assert caption['size'] == 12 and caption['lines'] >= 2, ('the case: small text that wraps', caption)
        assert caption['leading'].endswith('px') and float(caption['leading'][:-2]) == pytest.approx(12 * 1.35, abs=0.05), (
            'its lines at the scale leading', caption)
    for control in facts['compact']:
        assert control['lines'] == 1, ('one line by design', control)
    stated = {control['rule']: control['leading'] for control in facts['compact']}
    # The leading each states (or its shared part does) keeps the height it had before small text took a leading.
    assert {rule: stated[rule] for rule in ('.status-badge', '.msg-time', '.sender')} == dict.fromkeys(
        ('.status-badge', '.msg-time', '.sender'), 'normal'), facts['compact']
    assert float(stated['.chat-live-phase'][:-2]) == pytest.approx(12 * 1.35, abs=0.05), facts['compact']
