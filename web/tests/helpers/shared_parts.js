// Two shared parts read from the controls a renderer drew, the way the owner meets them, never from source text, so a
// renderer may format its markup freely (owner decision of 27.11.2026, #4373 item 6 and #4374 item 4): a card's More holds
// the shell's one ⋯ (SHELL_ICONS.more) and no mark typed as its words, its name also its tooltip; a counted filter's
// words stand in its .filter-chip-label and its number, if any, in its .filter-count, with nothing else written beside
// them. Works over the node tests' DOM doubles (dom_double.js, dashboard_dom_fixture.js, helpers/settings_dom.js), whose
// nodes keep their own text apart from their children's.
import { SHELL_ICONS } from '../../modules/page_icons.js';
import { appendHtml, domDouble } from '../dom_double.js';

/** Markup a renderer returned, built into nodes as a browser builds it. */
export const drawn = (html) => appendHtml(domDouble().el(), html);

const MORE_PATH = /\sd="([^"]+)"/.exec(SHELL_ICONS.more)[1];
const each = (root, selector) => [...root.querySelectorAll(selector)];

/** Each card's More under `root` (`.skills-card-menu-trigger`) that is not the shell's ⋯ named by its tooltip, as
 *  sentences; [] when every one is. */
export function moreTriggerFaults(root) {
    return each(root, '.skills-card-menu-trigger').flatMap((trigger) => {
        const name = trigger.getAttribute('aria-label') || '';
        const said = name || 'a More';
        const [glyph, ...others] = trigger.children;
        const shellGlyph = Boolean(glyph) && !others.length && glyph.tagName.toLowerCase() === 'svg'
            && glyph.querySelector('path')?.getAttribute('d') === MORE_PATH;
        return [
            !shellGlyph && `${said}: not the shell's ⋯`,
            Boolean(trigger.textContent.trim()) && `${said}: a mark typed as its text`,
            (!name || trigger.getAttribute('title') !== name) && `${said}: its name is not its tooltip`,
        ].filter(Boolean);
    });
}

/** Each filter chip under `root` (`.filter-chip`) whose words are not its .filter-chip-label, whose number stands
 *  outside its .filter-count, or whose count comes before its words, as sentences; [] when every chip writes the shared
 *  parts. The order read here is the document's: the shared chip lays its parts out in that order in the writing
 *  direction, no page may restyle them (ui_primitives.test.js), and the browser module measures it in both directions. */
export function countedFilterFaults(root) {
    return each(root, '.filter-chip').flatMap((chip) => {
        const label = chip.querySelector('.filter-chip-label');
        if (!label) return [`${chip.textContent.trim()}: its words are not its .filter-chip-label`];
        const count = chip.querySelector('.filter-count');
        const outside = chip.textContent.replace(label.textContent, '').replace(/\s/g, '');
        const number = (count?.textContent || '').replace(/\s/g, '');
        const parts = each(chip, '.filter-chip-label, .filter-count');
        return [
            outside !== number && `${label.textContent}: "${outside}" stands outside its .filter-count`,
            !/^\d*$/.test(number) && `${label.textContent}: its .filter-count holds "${number}", not a number`,
            count && parts.indexOf(count) < parts.indexOf(label) && `${label.textContent}: its count comes before its words`,
        ].filter(Boolean);
    });
}
