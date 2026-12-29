// The skill pages (skills.js) in the Settings that hold them, as app.js wires the two.
import { initSettings } from '../../modules/settings.js';
import { initSkills } from '../../modules/skills.js';

/** Mount both in a `world()` (settings_dom.js). `open(address)` is the way in from outside Settings, `destroy()` the page's
 *  end. One column: Settings' list, which reads for itself, is not on screen beside the pages (`list`: it is). */
export function mountSkillPages({ env, list = false, ...ctx }) {
    const settings = initSettings({ ws: env.ws, ...ctx });
    settings.page.querySelector('[data-settings-home]').getClientRects = () => (list ? [{}] : []);
    initSkills({ ws: env.ws, ...ctx, openSettings: settings.open, hold: settings.hold });
    return { page: settings.page, open: settings.open, destroy: () => env.window.dispatchEvent({ type: 'pagehide', persisted: false }) };
}
