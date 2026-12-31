import { apiClient } from './api_client.js';
import { fmt } from './i18n.js';
import { setInlineStatus } from './ui_primitives.js';

/* Host computer › Start and background: two host switches that act at once through the host's own endpoints, never
   through the settings save. Sign-in startup is the OS registration; keep-running is the host's own settings choice
   (the desktop's first close may also set it). Both are read when the page is opened and again whenever it is shown
   (`ouro:settings-page-shown`), because the OS or another client can change them meanwhile. A host that cannot offer
   a switch says so in its row as a plain note (a fact about the host, not a problem); a state the owner can change
   is a warning; a failed read or write is an error (docs/DESIGN.md §3-§5). */

/* What the host holds for a switch is one fact, for the switch here and, of the startup entry, for the row of Settings'
   list beside it (settings_home.js): whoever asks the host, everyone hears the answer, also of a form left before it
   came, and nobody takes it another way, so an older one is never put back over a newer. A read stands in the order it
   was asked, a change in the order the host confirmed it, and nothing asked before the last answer speaks over it. A
   change waits for the host's answer to the one before it, a left form's included: two at once it may apply in either
   order; one never answered ends with its request (api_client.js) and holds the next no longer. One that failed may still
   have been applied: nothing asked before it failed speaks after it, and no earlier answer stands until the next one
   comes. A failed read leaves the fact unknown (null) while the last answer, if one
   stands, keeps its place; one its own signal ended says nothing. */
function hostFact(ask, change) {
    const listeners = new Set();
    let asked = 0;
    let answered = 0;
    let changing = null;  // the change the host has not answered yet
    let lost = false;  // a change failed and nothing has been answered since
    const tell = (at, snapshot, failure) => {
        if (at < answered) return;
        if (snapshot) { answered = at; lost = false; }
        listeners.forEach((listener) => listener(snapshot, lost ? failure : null));
    };
    return {
        /** Hear each answer as it takes its place, null for a read that failed (with its error, where a failed change
            left no answer standing). Answers the disposer. */
        follow(listener) {
            listeners.add(listener);
            return () => listeners.delete(listener);
        },
        /** Ask the host. Rejects when this read failed and nothing newer, an answer or a failed change, overtook it. */
        async read(init) {
            const at = ++asked;
            let snapshot = null, failure = null;
            try { snapshot = await ask(init); } catch (error) { failure = error; }
            if (!init?.signal?.aborted) tell(at, snapshot, failure);
            if (failure && at > answered) throw failure;
        },
        /** Change it, after the changes asked before. Rejects when the host refused this one. */
        async write(enabled) {
            while (changing) await changing.catch(() => {});
            changing = change(enabled);
            try {
                const snapshot = await changing;
                tell(++asked, snapshot);
            } catch (error) {
                answered = ++asked;  // a read asked while it was out may have reached the host before it
                lost = true;
                throw error;
            } finally {
                changing = null;
            }
        },
    };
}
const startup = hostFact((init) => apiClient.desktopAutostart(init), (enabled) => apiClient.setDesktopAutostart(enabled));
const background = hostFact(() => apiClient.desktopBackground(), (enabled) => apiClient.setDesktopBackground(enabled));
export const readAutostart = startup.read;
export const onAutostartRead = startup.follow;

const STARTUP_NOTES = {
    unavailable: 'Sign-in startup is unavailable on this host.',
    on: '',
    off: '',
    other_copy: 'This host starts Ouroboros at sign-in from a different entry (another copy, or one set up by hand). Turn this on to start this copy instead.',
    disabled_by_os: 'Turned off in the host operating system. Turn this on to enable it, or check the host’s startup settings if it stays disabled.',
};
const BACKGROUND_NOTES = {
    unavailable: 'Keeping Ouroboros running after its window closes is unavailable on this host.',
    on: '',
    off: '',
};

function paintNote(status, text) {
    setInlineStatus(status, text, 'muted');
    if (status?.dataset) delete status.dataset.tone;  // no status dot: a note, not a status
}

// A request that ended without an answer (its lifetime ran out, the connection broke, the body named no state) does not
// say whether the change it asked for was made.
const unanswered = (error) => error.name === 'StateReadEnded' || error.unreadable || error instanceof TypeError;
// Why the host refused, as a value of a phrase and marked as the server's: a fixed refusal is translated, one that holds
// a path or another detail stays as it came.
const hostReason = (error) => ({ own: error.message, said: 'server' });

function bindHostToggle({ row, box, status, notes, noun, fact, onPaint = () => {} }) {
    if (!box) return null;
    let destroyed = false;
    let busy = false;
    let generation = 0;
    let refused = null;  // the error of a change the host did not confirm: the row's line until the owner's next press or visit
    let answer = null;  // what the host holds, as last heard, whoever asked; null while it is unknown
    let shown = null;  // what the row says now: { state, note } once a known state is painted
    let speaks = false;  // the row has something to say: a state known here, or why none could be read

    // Said when it is painted, in the language of that moment.
    const refusal = () => (unanswered(refused)
        ? fmt('The host did not confirm the change to the {setting}, which may still take effect', { setting: { own: noun } })
        : fmt('Could not change the {setting}: {reason}', { setting: { own: noun }, reason: hostReason(refused) }));

    const paint = ({ state, reason }) => {
        const known = Object.hasOwn(notes, state);
        speaks = known;
        box.checked = state === 'on';
        box.disabled = state === 'unavailable';
        const note = known ? (reason || notes[state]) : '';
        if (refused) setInlineStatus(status, refusal(), 'danger');
        else if (state === 'unavailable') paintNote(status, note);
        else setInlineStatus(status, note, note ? 'warn' : 'muted');
        shown = known && !refused ? { state, note } : null;
        onPaint();
    };
    const fail = (message) => {
        setInlineStatus(status, message, 'danger');
        shown = null;
        onPaint();
    };
    // Shown even before any state is known: a lasting read failure stays explained.
    const unread = (error) => {
        speaks = true;
        box.disabled = true;
        fail(fmt('Could not read the {setting}: {reason}', { setting: { own: noun },
            reason: unanswered(error) ? { own: 'no readable answer from the host' } : hostReason(error) }));
    };

    const refresh = async () => {
        if (busy || destroyed) return;
        const current = ++generation;
        refused = null;
        try {
            await fact.read();
        } catch (error) {
            if (answer || destroyed || busy || current !== generation) return;
            unread(error);
        }
    };

    const onChange = async () => {
        if (busy || destroyed) return;
        const wanted = box.checked;
        busy = true;
        refused = null;
        generation += 1; // a read that started before the click must not repaint over it
        box.disabled = true;
        setInlineStatus(status, '', 'muted');
        try {
            await fact.write(wanted);
        } catch (error) {
            refused = error;
            // A refusal may land between two writes, an unanswered change may be made: show what the host now holds.
            await fact.read().catch(() => {});
        }
        busy = false;
        if (destroyed) return;
        if (answer) {
            paint(answer);
        } else {
            box.checked = !wanted; // last observed value, not a claim about the current host state
            fail(fmt('{refusal}. Current host state could not be read; open this page again to retry.', { refusal: refusal() }));
        }
    };

    // Every answer comes to this switch here, those it asked for too: another reader's (a form left before its own came,
    // the list) is its state as well. Only its own change on its way stands over it. Where a failed change left no answer
    // standing, a failed read takes back what the switch says; the words of its own refusal already say it is unknown.
    const unfollow = fact.follow((snapshot, failure) => {
        answer = snapshot;
        if (busy) return;
        if (snapshot) paint(snapshot);
        else if (failure && !refused) unread(failure);
    });
    box.addEventListener('change', onChange);
    return {
        row,
        box,
        status,
        describedBy: box.getAttribute?.('aria-describedby') || '',
        shown: () => shown,
        speaks: () => speaks,
        refresh,
        dispose: () => {
            destroyed = true;
            unfollow();
            box.removeEventListener('change', onChange);
        },
    };
}

export function bindAutostartControl(page) {
    const section = page.querySelector('[data-autostart-settings]');
    if (!section) return () => {};
    // Each row is shown by its own switch's answer and the group with the first of them: a slow one holds back neither.
    // Two rows that cannot be used for the same reason say it once, after both, for both.
    const shared = section.querySelector('[data-autostart-shared-note]');
    let controls = [];
    const paintGroup = () => {
        section.hidden = !controls.some((control) => control.speaks());
        const rows = controls.map((control) => control.shown());
        const same = rows.length === 2 && rows.every((row) => row?.state === 'unavailable' && row.note)
            && rows[0].note === rows[1].note;
        if (shared) {
            shared.hidden = !same;
            shared.textContent = same ? rows[0].note : '';
        }
        for (const control of controls) {
            if (control.row) control.row.hidden = !control.speaks();
            if (control.status) control.status.hidden = Boolean(same && shared);
            // The row's own line describes its switch; the shared note takes its place while it speaks for both.
            const described = same && shared ? shared.id : control.describedBy;
            if (described) control.box.setAttribute?.('aria-describedby', described);
            else control.box.removeAttribute?.('aria-describedby');
        }
    };
    controls = [
        bindHostToggle({
            row: section.querySelector('[data-setting-row="computer:autostart"]'), box: section.querySelector('[data-autostart-toggle]'),
            status: section.querySelector('[data-autostart-status]'), notes: STARTUP_NOTES, noun: 'host startup entry',
            fact: startup, onPaint: () => paintGroup(),
        }),
        bindHostToggle({
            row: section.querySelector('[data-background-row]'), box: section.querySelector('[data-background-toggle]'),
            status: section.querySelector('[data-background-status]'), notes: BACKGROUND_NOTES, noun: 'background setting',
            fact: background, onPaint: () => paintGroup(),
        }),
    ].filter(Boolean);
    if (!controls.length) return () => {};

    const refreshAll = () => controls.forEach((control) => { void control.refresh(); });
    // The shell mounts the page and says in the same turn that it is shown: one visit, one read. It does not say it for
    // every opening (settings.js `paint`, quiet), so the read of the mount is the one that stands.
    let opening = true;
    queueMicrotask(() => { opening = false; });
    const onPageShown = (event) => {
        if (event.detail?.path === 'computer' && !opening) refreshAll();
    };
    const dispose = () => {
        controls.forEach((control) => control.dispose());
        window.removeEventListener('ouro:settings-page-shown', onPageShown);
        window.removeEventListener('pagehide', onPageHide);
    };
    const onPageHide = (event) => {
        if (!event.persisted) dispose();
    };

    window.addEventListener('ouro:settings-page-shown', onPageShown);
    window.addEventListener('pagehide', onPageHide);
    refreshAll();
    return dispose;
}
