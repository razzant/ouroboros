// The timeline identifies the assigned executor, not the coordinator model and not a generated persona.
// Local T3 fallback artwork, source and license: web/vendor/licenses/t3-provider-marks.txt.
import { harnessPresentation } from './harness_presentation.js';
import { tr } from './i18n.js';

const images = new Map([['claude', 'claude.svg'], ['codex', 'codex.svg'], ['agy', 'antigravity.png']]);

export function avatarLabel(record) {
    const driver = String(record?.executorChip?.harness || '').trim();
    return driver ? harnessPresentation(driver).label : tr('task.subagent.executor', 'Subagent');
}

export function avatarImage(record) {
    const driver = String(record?.executorChip?.harness || '').toLowerCase();
    const file = images.get(driver);
    // Never use a URL from a frame. Unknown routes keep a neutral glyph, not a guess from the name.
    const fallback = harnessPresentation(driver);
    return file ? `<img data-avatar-driver="${driver}" src="/static/providers/t3-${file}" alt="" width="14" height="14">`
        : `<svg width="14" height="14" viewBox="${fallback.viewBox}" aria-hidden="true"><path fill="currentColor" d="${fallback.path}"/></svg>`;
}

export function avatarStack(children) {
    const circles = children.slice(0, 3).map(child => `<span class="chat-agent-circle">${avatarImage(child)}</span>`);
    if (children.length > 3) circles.push(`<span class="chat-agent-overflow">+${children.length - 3}</span>`);
    return circles.join('');
}
