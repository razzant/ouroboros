/**
 * One window of a running task, inside its card's App Cast panel (window_preview.js): what the stream paints and what
 * the owner does with it. Nothing here clicks or types in the window: a press on a picture is only an observation
 * (locate), and the window's input changes hands only through Take control, after the owner confirms, and Give back.
 *
 * Live is the moving window. Guide, beside it, is the snapshot where Ouroboros points without clicking, its ring on
 * the snapshot and its label and age in its own caption, so no mark lies over words it would hide. Where Ouroboros
 * acted, the caption names it for a moment; a ring marks the spot only on the frame its coordinates describe.
 *
 * Point. With Point pressed, a press on either picture (or its pin moved with the arrows, Enter) freezes that picture's
 * frame, its `seq` and pixels, and asks the window what lies at that pixel of that frame; Live moving on changes
 * nothing about it. The tray shows a crop of those pixels and distinguishes an exact answer from a later read at
 * selection or an unchecked point. Only an exact control's bounds can shape the crop. Add to reply stages a Reply to the
 * card's root work and appends the point's facts to the draft, the window's words quoted as data
 * (window_preview_point.js); Attach crop stages that crop as an ordinary attachment. Both keep the words already typed
 * and a reply already staged to the same work; a reply to another message stays and nothing is added. When the window
 * view ends or is withdrawn (409, a refused ticket), the point, its crop and any answer still on its way go. A point
 * on the Guide stays when another snapshot replaces it, and goes once the Guide is cleared or no longer named.
 *
 * Take control, Check control, Give back and Clear go one at a time. Check control only verifies a pending hold.
 * After a handoff request or disconnect, current control comes from a fresh Live observation, including a blank
 * window. Within one view newer hold generations and released holds outrank delayed observations.
 * A hold marked `giveUnconfirmed` (window_preview.js) can still be ended by a Give back that got no answer: the view
 * never says to type on it and keeps Give back for the owner's second press.
 *
 * DOM contract (B5's selectors): the view `[data-window-preview-session]` with `data-state`, `data-input-held`,
 * `data-expanded`, `data-pointing`, `data-effect` (the command on its way); Live `[data-window-preview-frame]`
 * (`data-seq`) and its caption `[data-window-preview-status]`, the action ring `[data-window-preview-action]`; Guide
 * `[data-window-preview-guide]` (`data-seq`), `[data-window-preview-guide-frame]`, `[data-window-preview-point]`,
 * `[data-window-preview-guide-status]`; a keyboard pin `[data-window-preview-pin]` in each picture; commands
 * `[data-window-preview-command="enlarge|point|clear|take|give|reply|crop|close"]`; what a command came to
 * `[data-window-preview-said]` (`data-tone`, `data-reason`); the tray `[data-window-preview-located]` (`data-match`
 * pending|control|none|observed|unchecked, `data-picture` live|guide, `data-seq`) with its crop `[data-window-preview-crop]`,
 * the frame, time and pixel `[data-window-preview-where]` and why `[data-window-preview-reason]` (`data-reason`).
 */
import { catalogLabel, fmt, tr, withPassiveLookups } from './i18n.js';
import { SHELL_ICONS } from './page_icons.js';
import { bindScrollFade, restoreFocusWithoutReveal, revealPastFade } from './scroll_fade.js';
import { writeTextInPlace as writeText } from './selection_lifecycle.js';
import { WINDOW_PREVIEW_TIMING } from './window_preview_wire.js';
import { captureMoment, cropFileName, cropRect, framePixel, movePin, windowPointText } from './window_preview_point.js';

const ACTION_MS = 1_600;  // how long an action is named in the caption

const ageWords = (ms) => {
    const seconds = Math.floor(Math.max(0, ms || 0) / 1000);
    if (seconds < 1) return tr('window_preview.age.now', 'just now');
    if (seconds < 60) return fmt('code:window_preview.age.seconds', { n: seconds }, '{n} s ago');
    return fmt('code:window_preview.age.minutes', { n: Math.floor(seconds / 60) }, '{n} min ago');
};
const clockWords = (moment) => {
    if (!moment) return '';
    const time = new Date(moment.ms).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    return moment.estimated ? fmt('code:window_preview.time.estimated', { time }, 'about {time}') : time;
};

const STATUS_WORDS = Object.freeze({
    opening: ['window_preview.opening', 'Opening the window…'],
    blank: ['window_preview.blank', 'No live picture right now'],
    unavailable: ['window_preview.unavailable', 'Window unavailable · retrying'],
    unreachable: ['window_preview.unreachable', 'No response · retrying'],
    ended: ['window_preview.ended', 'This window view has ended'],
    refused: ['window_preview.refused', 'The window view isn’t available here'],
    failed: ['window_preview.failed', 'The window view couldn’t be read'],
});
const STOPPED = new Set(['ended', 'refused', 'failed']);
const WITHDRAWN = new Set(['ended', 'refused']);

// Why a point could not be checked, in words; a producer's reason that says the frame is too old has its own.
function reasonWords(reason) {
    switch (reason.kind) {
        case 'declined':  // the window's own code stays in `data-reason` and in the point's facts, never in the words
            switch (reason.code) {
                case 'view_changed': return tr('window_preview.reason.view_changed', 'The picture no longer matches the live window. Point again on a newer frame.');
                case 'target_changed': return tr('window_preview.reason.target_changed', 'The control changed while checking. Point again.');
                case 'frame_source_conflict': return tr('window_preview.reason.frame_source_conflict', 'Two copies of this frame differ. Point again on a newer frame.');
                case 'accessibility_untrusted': return tr('window_preview.reason.accessibility_untrusted', 'macOS hasn’t granted this app Accessibility access.');
                case 'accessibility_unavailable': return tr('window_preview.reason.accessibility_unavailable', 'Couldn’t read macOS Accessibility for this window.');
                default: return /outdated|stale|expired|evicted|too_old|old_frame|gone/i.test(reason.code)
                    ? tr('window_preview.reason.outdated', 'The window no longer holds that frame. Point again on a newer one.')
                    : tr('window_preview.reason.declined', 'The window didn’t say what is there');
            }
        case 'stale': return tr('window_preview.reason.stale', 'Another window shows now, so this point can’t be confirmed. Point again on a newer frame.');
        case 'other_frame': return tr('window_preview.reason.other_frame', 'The answer was about another frame');
        case 'malformed': return tr('window_preview.reason.malformed', 'The answer didn’t hold together');
        case 'invalid': return tr('window_preview.reason.invalid', 'The window didn’t accept that point');
        case 'closed': return tr('window_preview.closed', 'This view is closed');
        default: return tr('window_preview.try_again', 'The window didn’t answer. Try again.');
    }
}

// The frame's own pixels: style.css draws the picture from them, fitted in its box or enlarged.
function fitStage(stage, width, height) {
    stage.style.setProperty('--frame-w', String(width));
    stage.style.setProperty('--frame-h', String(height));
}
// A focus the keyboard gave (its pin shows), not a press's; an engine that cannot tell is taken as the keyboard's.
const focusVisible = (node) => {
    try { return node.matches(':focus-visible'); } catch { return true; }
};
const share = (part, whole) => `${(part * 100) / whole}%`;  // multiplied first, so whole pixels give whole shares
const placeAt = (node, x, y, width, height) => {
    node.style.left = share(x, width);
    node.style.top = share(y, height);
};
const holdKey = (app, active, wait, generation) => JSON.stringify([app, Boolean(active), Boolean(wait), generation]);

/**
 * A window's view. `target` is its stream's target (`{taskId, attempt, room, session}`); `host` gives it the rest:
 * `command(op, fields)` (the stream's, resolving `{status, answer}`), `memberTitle()`, `reply(text)` and
 * `attach(file)` (each answering `ok`, `other` or `unavailable`; `attach` also `refused`, when the composer did not
 * take the file and has said why), `confirmTake(returnFocus, signal, app)` (a promise of the owner's yes; `signal`
 * withdraws the question, `app` names the window's app in it, '' when not known),
 * `viewport(write)` for writes that change the card's height and `clock()`.
 */
export function createWindowView({ doc, target, host }) {
    const make = (tag, className, attrs = {}) => {
        const node = doc.createElement(tag);
        if (className) node.className = className;
        for (const [name, value] of Object.entries(attrs)) node.setAttribute(name, value);
        return node;
    };
    const button = (command, className = 'btn btn-default btn-sm ui-hit-area') => make('button',
        `chat-live-window-command ${className}`, { type: 'button', 'data-window-preview-command': command });
    const write = (run) => (host.viewport ? host.viewport(() => { run(); return true; }) : run());
    let retained;  // Only the synchronous resay borrows the room's selection.
    const writeTextInPlace = (node, value) => writeText(node, value, retained);
    // A caption's parts, ` · ` between them. The same parts said again keep their nodes, and a selection in their words.
    const caption = (node, parts) => {
        const said = parts.filter(([, words]) => words), stand = node.childNodes;
        if (stand.length === 2 * said.length - 1 && said.every(([name], i) => stand[2 * i].className === name)) {
            return said.forEach(([, words], i) => writeTextInPlace(stand[2 * i], words));
        }
        node.replaceChildren(...said.flatMap(([name, words, skip], i) => {
            const part = make('span', name, skip ? { 'data-i18n-skip': '' } : {});
            part.textContent = words;
            return i ? [doc.createTextNode(' · '), part] : [part];
        }));
    };
    const liveName = () => tr('window_preview.name.live', 'The task’s window');
    const guideName = () => tr('window_preview.name.guide', 'Snapshot where Ouroboros points without clicking');

    const root = make('section', 'chat-live-window-view', { 'data-window-preview-session': target.session,
        'data-state': 'opening', role: 'group', 'aria-label': tr('window_preview.panel', 'The task’s window') });
    const heading = make('p', 'chat-live-window-heading');
    heading.hidden = true;
    const figures = make('div', 'chat-live-window-figures');
    const picture = (name, attrs, frameAttr, label) => {
        const node = make('figure', 'chat-live-window-figure', attrs);
        const box = make('div', 'chat-live-window-box scroll-fade-x scroll-fade-y');
        const stage = make('div', 'chat-live-window-stage');
        const canvas = make('canvas', 'chat-live-window-frame', { [frameAttr]: '', role: 'img' });
        canvas.width = canvas.height = 0;
        const pin = make('span', 'chat-live-window-pin', { 'data-window-preview-pin': '', 'aria-hidden': 'true' });
        pin.hidden = true;
        stage.append(canvas);
        box.append(stage);
        node.append(box);
        // It scrolls once enlarged. Its name is read in a later frame, which asks for no translation: sayNames does.
        const unfade = bindScrollFade(box, { axis: 'both', region: () => withPassiveLookups(label), sideways: true });
        // `keyPin` is the pixel the keyboard points at; `keyed` says the keyboard is pointing, so its pin shows.
        return { name, label, node, box, stage, canvas, pin, unfade, keyPin: null, keyed: false };
    };
    const live = picture('live', { 'data-figure': 'live' }, 'data-window-preview-frame', liveName);
    const action = make('span', 'chat-live-window-action', { 'data-window-preview-action': '', 'aria-hidden': 'true' });
    action.hidden = true;
    live.stage.append(action, live.pin);
    const status = make('figcaption', 'chat-live-window-status', { 'data-window-preview-status': '' });
    live.node.append(status);
    const guided = picture('guide', { 'data-window-preview-guide': '', 'data-figure': 'guide' },
        'data-window-preview-guide-frame', guideName);
    guided.node.hidden = true;
    const point = make('span', 'chat-live-window-point', { 'data-window-preview-point': '', 'aria-hidden': 'true' });
    point.append(make('span', 'chat-live-window-point-ring'));
    point.hidden = true;
    guided.stage.append(point, guided.pin);
    const guideCaption = make('figcaption', 'chat-live-window-guide-caption');
    const guideStatus = make('span', 'chat-live-window-status chat-live-window-guide-status', { 'data-window-preview-guide-status': '' });
    const clear = button('clear', 'btn btn-ghost btn-sm ui-hit-area');
    guideCaption.append(guideStatus, clear);
    guided.node.append(guideCaption);
    figures.append(live.node, guided.node);

    const commands = make('div', 'chat-live-window-commands');
    const pointButton = button('point');
    pointButton.setAttribute('aria-pressed', 'false');
    const enlarge = button('enlarge');
    enlarge.setAttribute('aria-expanded', 'false');
    const take = button('take');
    const give = button('give');
    give.hidden = true;
    commands.append(pointButton, enlarge, take, give);
    const controlStatus = make('p', 'chat-live-window-status chat-live-window-control-status',
        { 'data-window-preview-control-status': '', role: 'status' });
    controlStatus.hidden = true;
    // What a command came to: the shared status sentence (ui.css .ui-status), a warning with its tone's dot and ink.
    const said = make('p', 'ui-status chat-live-window-said', { 'data-window-preview-said': '', 'aria-live': 'polite' });
    said.hidden = true;
    // The guide disappearing is the visual receipt for Clear. Announce it without moving the view.
    const cleared = make('span', 'chat-live-window-clear-receipt', { role: 'status', 'data-window-preview-cleared': '' });

    const tray = make('div', 'chat-live-window-located', { 'data-window-preview-located': '', 'data-match': 'pending' });
    tray.hidden = true;
    const cropBox = make('div', 'chat-live-window-crop');
    const crop = make('canvas', 'chat-live-window-crop-frame', { 'data-window-preview-crop': '', role: 'img' });
    const cropPin = make('span', 'chat-live-window-crop-pin', { 'aria-hidden': 'true' });
    const cropBounds = make('span', 'chat-live-window-crop-bounds', { 'aria-hidden': 'true' });
    cropBounds.hidden = true;
    cropBox.append(crop, cropBounds, cropPin);
    const trayText = make('div', 'chat-live-window-located-text');
    const match = make('p', 'chat-live-window-match', { 'aria-live': 'polite' });
    const matchLead = make('span', 'chat-live-window-match-lead');
    const matchWords = make('span', 'chat-live-window-match-words', { 'data-i18n-skip': '' });
    match.append(matchLead, matchWords);
    const why = make('p', 'chat-live-window-located-meta', { 'data-window-preview-reason': '' });
    why.hidden = true;
    const where = make('p', 'chat-live-window-located-meta', { 'data-window-preview-where': '' });
    const trayActions = make('div', 'chat-live-window-located-actions');
    const reply = button('reply');
    const attach = button('crop');
    const close = button('close', 'btn btn-ghost btn-sm btn-glyph ui-hit-area chat-live-window-unpoint');
    close.innerHTML = SHELL_ICONS.close;  // the one ×, named in sayNames
    trayActions.append(reply, attach, close);
    trayText.append(match, why, where, trayActions);
    tray.append(cropBox, trayText);
    root.append(heading, figures, commands, controlStatus, said, cleared, tray);

    let disposed = false, stopped = false, pointing = false, expanded = false;
    let held = false, pending = false, holdFresh = false, holdGeneration = -1, handoffNotice = false;
    let holdApp = '', giveUnconfirmed = false;
    let unsent = null;  // the holdKey a standing “Take control wasn’t sent” was pressed over
    let saidWords = null;  // looks up the sentence `said` last showed, in the language of the moment
    let shown = null;        // the live frame: {seq, width, height, meta, receivedAt}
    let guideShown = null;   // the guide snapshot: {seq, width, height, point, meta, age, receivedAt}
    let located = null;      // the owner's point, its frozen frame and the window's answer
    let locating = 0;        // the newest locate asked, so a late answer of an older one is dropped
    let effect = '';         // take, give or clear on its way, or take waiting for the owner's confirmation
    let asking = null;       // that confirmation's AbortController
    let acting = null, actionTimer = null, lastAction = 0, liveSaid = '', guideSaid = '';

    const setState = (code) => {
        root.dataset.state = code;
        status.dataset.state = code;
    };
    // The words and accessible names that no caption, syncCommands or sayTray writes.
    function sayNames() {
        writeTextInPlace(pointButton, tr('window_preview.point', 'Point'));
        writeTextInPlace(enlarge, expanded ? tr('window_preview.collapse', 'Collapse') : tr('window_preview.expand', 'Expand'));
        writeTextInPlace(clear, tr('window_preview.clear', 'Clear'));
        clear.setAttribute('aria-label', tr('window_preview.clear_name', 'Clear the guide'));
        crop.setAttribute('aria-label', tr('window_preview.crop_name', 'Around your point'));
        close.setAttribute('aria-label', tr('window_preview.unpoint', 'Remove this point'));
        for (const { box, label } of [live, guided]) {
            const name = label();  // looked up here, though the box has it only while it scrolls (scroll_fade.js)
            if (box.getAttribute('role') === 'region') box.setAttribute('aria-label', name);
        }
    }
    function syncCommands() {
        pointButton.disabled = stopped;
        clear.disabled = stopped || Boolean(effect);
        take.disabled = give.disabled = clear.disabled || !holdFresh;
        const takeWords = pending
            ? (holdApp ? fmt('code:window_preview.verify_app', { app: holdApp }, 'Check control · {app}')
                : catalogLabel(take, 'window_preview.verify', 'Check control'))
            : (holdApp ? fmt('code:window_preview.take_app', { app: holdApp }, 'Take control · {app}')
                : catalogLabel(take, 'window_preview.take', 'Take control'));
        const giveWords = holdApp ? fmt('code:window_preview.give_app', { app: holdApp }, 'Give back · {app}')
            : catalogLabel(give, 'window_preview.give', 'Give back');
        writeTextInPlace(take, takeWords);
        writeTextInPlace(give, giveWords);
        take.hidden = held && !pending;
        give.hidden = !held;
        if (effect) root.dataset.effect = effect;
        else delete root.dataset.effect;
        take.setAttribute('aria-busy', effect === 'take' || effect === 'verify' ? 'true' : 'false');
        give.setAttribute('aria-busy', effect === 'give' ? 'true' : 'false');
        const words = stopped ? '' : !holdFresh
            ? tr('window_preview.hold_checking', 'Checking control…')
            : giveUnconfirmed ? tr('window_preview.hold_give_unconfirmed',
                'Wait to type: Give back got no answer and may still take effect. Press it again.')
            : pending ? tr('window_preview.hold_pending', 'Wait to type: this task hasn’t confirmed the hold')
                : held ? tr('window_preview.hold_confirmed', 'You can type. This task’s window actions are paused for this app run.') : '';
        if (words !== controlStatus.textContent) write(() => {
            writeTextInPlace(controlStatus, words);
            controlStatus.hidden = !words;
        });
    }
    function sayStatus(code) {
        const [key, english] = STATUS_WORDS[code] || STATUS_WORDS.failed;
        if (STOPPED.has(code)) {
            stopped = true;
            forgetHold();
            setPointing(false);
            if (WITHDRAWN.has(code)) withdraw();
        }
        liveSaid = '';
        status.textContent = tr(key, english);
        setState(code);
        if (!stopped) return sayGuide();  // the guide's age goes on while Live waits
        syncCommands();
    }
    // The view's grant is gone: its pictures, the owner's point and its crop, a pending answer and a pending
    // confirmation go with it.
    function withdraw() {
        asking?.abort();
        asking = null;
        effect = '';
        clearHandoffNotice();
        picturesWithheld();
    }

    function sayLive(nameOnly = false) {
        if (!shown) return;
        const { meta, age } = shown;
        const name = meta.app ? fmt('code:window_preview.name.live_app', { app: meta.app }, 'The task’s window, {app}') : liveName();
        if (nameOnly) return live.canvas.setAttribute('aria-label', name);
        const behind = age !== null && age >= WINDOW_PREVIEW_TIMING.behindMs;
        const lead = behind ? fmt('code:window_preview.behind', { age: ageWords(age) }, 'Last frame {age}')
            : tr('window_preview.live', 'Live');
        let doing = '';
        if (acting) {
            const { here, label, seq } = acting;
            if (seq === null) doing = label ? fmt('code:window_preview.acting_on', { label }, 'Acting on “{label}”') : '';
            else doing = here ? (label ? fmt('code:window_preview.acting_on', { label }, 'Acting on “{label}”') : tr('window_preview.acting', 'Acting here'))
                : label ? fmt('code:window_preview.acted_on', { label, seq }, 'Acted on “{label}” · frame {seq}')
                    : fmt('code:window_preview.acted', { seq }, 'Acted · frame {seq}');
        }
        const hint = pointing ? tr('window_preview.point_hint', 'Press a spot to check what is there') : '';
        const key = [lead, meta.app, doing, hint, name].join('\u0000');
        if (key === liveSaid) return;
        liveSaid = key;
        caption(status, [['chat-live-window-lead', lead], ['chat-live-window-app', meta.app, true],
            ['chat-live-window-acting', doing, true], ['chat-live-window-hint', hint]]);
        setState(behind ? 'behind' : 'live');
        live.canvas.setAttribute('aria-label', name);
    }

    function sayGuide() {
        if (!guideShown) return;
        const { age } = guideShown;
        const label = guideShown.point?.label || '';
        const lead = tr('window_preview.guide', 'Guide');
        const taken = age === null ? '' : fmt('code:window_preview.guide_age', { age: ageWords(age) }, 'snapshot {age}');
        const name = label ? fmt('code:window_preview.name.guide_label', { label },
            'Snapshot where Ouroboros points at “{label}” without clicking') : guideName();
        const key = [lead, taken, label, name].join('\u0000');
        if (key === guideSaid) return;
        guideSaid = key;
        caption(guideStatus, [['chat-live-window-lead', lead], ['', taken],
            ['chat-live-window-guide-label', label && `“${label}”`, true]]);
        guided.canvas.setAttribute('aria-label', name);
    }

    // Return each accepted read to the card, even when the controls already show it.
    function setHeld(facts) {
        if (disposed || stopped) return;
        if (!facts) return forgetHold();
        const { held: next, pending: awaiting, holdGeneration: generation } = facts;
        // Within a generation the hold can be pending, then confirmed, then released. A fresh observation
        // can repeat a phase after a disconnect, but cannot go backwards or carry another session's history.
        const phase = (active, wait) => active ? (wait ? 0 : 1) : 2;
        if (generation < holdGeneration || (generation === holdGeneration && phase(next, awaiting) < phase(held, pending))) {
            return forgetHold();
        }
        clearHandoffNotice();
        const app = facts.app || '', unsure = facts.giveUnconfirmed === true;
        if (unsent !== null && unsent !== holdKey(app, next, awaiting, generation)) clearUnsent();
        if (holdFresh && generation === holdGeneration && next === held && awaiting === pending && app === holdApp
            && unsure === giveUnconfirmed) return facts;
        const focused = doc.activeElement;
        holdGeneration = generation;
        held = next;
        pending = awaiting;
        giveUnconfirmed = unsure;
        holdApp = app;
        holdFresh = true;
        if (held) root.dataset.inputHeld = '1';
        else delete root.dataset.inputHeld;
        syncCommands();
        // While pending, the same button checks the hold and keeps keyboard focus.
        if (focused === take && take.hidden && !give.disabled) give.focus?.({ preventScroll: true });
        else if (focused === give && give.hidden && !take.disabled) take.focus?.({ preventScroll: true });
        return facts;
    }

    function forgetHold() {
        holdFresh = false;
        holdApp = '';
        delete root.dataset.inputHeld;
        syncCommands();
    }

    // Where Ouroboros acted: named in the caption for a moment, ringed only on the frame its coordinates describe.
    function showAction(meta) {
        const spot = meta.action;
        if (!spot || spot.number <= lastAction) return;  // each number once: two alike at one spot are two
        lastAction = spot.number;
        acting = { here: false, label: spot.label, seq: spot.seq, x: spot.x, y: spot.y };
        action.hidden = true;  // an earlier action's ring goes with its words
        ringAction(meta);
        clearTimeout(actionTimer);
        actionTimer = setTimeout(() => {
            actionTimer = null;
            acting = null;
            action.hidden = true;
            sayLive();
        }, ACTION_MS);
    }

    // The action's ring lies on Live only while Live shows the frame the action's pixel belongs to.
    function ringAction(meta) {
        if (!acting) return;
        const here = acting.seq === meta.seq && acting.x <= meta.width && acting.y <= meta.height;
        if (here === acting.here) return;
        acting.here = here;
        action.hidden = !here;
        if (here) placeAt(action, acting.x, acting.y, meta.width, meta.height);
        liveSaid = '';
    }

    // A mark shown stays in sight while its picture is enlarged; a fitted picture shows whole and is never measured.
    function follow(fig, mark) {
        if (expanded && !mark.hidden) revealPastFade(fig.box, mark, { axis: 'both' });
    }

    function placeGuidePoint() {
        const spot = guideShown?.point;
        point.hidden = !spot;
        if (spot) placeAt(point, spot.x, spot.y, guideShown.width, guideShown.height);
        if (!pointing) follow(guided, point);  // never under an owner choosing a pixel
    }

    // The stream's age tick: Live's age and the Guide's, null for a picture that is not shown.
    function updateAges(age, guideAge) {
        if (disposed) return;
        if (guideShown) guideShown.age = guideAge;
        sayGuide();
        if (!shown || age === null) return;
        shown.age = age;
        sayLive();
    }

    function note(meta) {
        if (!shown || disposed) return;
        shown.meta = meta;
        shown.age = meta.confirmedAge ?? meta.age;  // the caption counts from the last confirmation
        shown.receivedAt = host.clock();
        showAction(meta);
        sayLive();
        noteGuide(meta.guide);
    }

    function noteGuide(named) {
        sayGuide();
    }

    function blankLive() {
        live.canvas.width = 0;
        live.canvas.height = 0;
        live.canvas.removeAttribute('aria-label');
        delete live.canvas.dataset.seq;
        action.hidden = true;
        live.pin.hidden = true;
        shown = null;
        liveSaid = '';
        forgetHold();
    }

    function picturesWithheld() {
        if (asking) {
            asking.abort();
            asking = null;
            effect = '';
        }
        dropPoint();  // also invalidates a crop or point check still in progress
        clearTimeout(actionTimer);
        actionTimer = null;
        acting = null;
        live.keyPin = null;
        blankLive();
        guide(null);
    }

    function draw(fig, source, meta) {
        const { canvas } = fig;
        if (canvas.width !== meta.width || canvas.height !== meta.height) {
            canvas.width = meta.width;
            canvas.height = meta.height;
            fitStage(fig.stage, meta.width, meta.height);
            if (fig.keyPin && (fig.keyPin.x >= meta.width || fig.keyPin.y >= meta.height)) fig.keyPin = null;
        }
        const context = canvas.getContext('2d');
        context?.clearRect(0, 0, meta.width, meta.height);  // a translucent frame replaces the last, never lies over it
        context?.drawImage(source, 0, 0);
    }

    function paint(picture, meta) {
        if (disposed) return;
        if (!picture) return blankLive();
        draw(live, picture, meta);
        live.canvas.dataset.seq = String(meta.seq);
        shown = { seq: meta.seq, width: meta.width, height: meta.height, meta, age: meta.age, receivedAt: host.clock() };
        ringAction(meta);  // the ring never moves onto another frame: the caption names the action and its frame
        note(meta);
        placePin(live);
    }

    function guide(picture, meta, forgetPoint = true) {
        if (disposed) return;
        if (!picture) {
            if (forgetPoint && located?.source === 'guide') dropPoint();
            if (!guideShown && guided.node.hidden) return;
            guideShown = null;
            guideSaid = '';
            write(() => {
                guided.node.hidden = true;
                guided.canvas.width = guided.canvas.height = 0;
                guided.canvas.removeAttribute('aria-label');
                guideStatus.textContent = '';
                delete guided.node.dataset.seq;
                point.hidden = true;
                guided.pin.hidden = true;
                guided.keyPin = null;
            });
            return;
        }
        draw(guided, picture, meta);
        guideShown = { seq: meta.seq, width: meta.width, height: meta.height, point: meta.point, meta,
            age: meta.confirmedAge ?? meta.age, receivedAt: host.clock() };
        guided.node.dataset.seq = String(meta.seq);
        guideSaid = '';
        sayGuide();
        syncPointable();
        if (guided.node.hidden) write(() => { guided.node.hidden = false; });
        placeGuidePoint();  // last: a hidden picture has no box to scroll
    }

    // ---- Pointing ----------------------------------------------------------------------------------------------

    // The frame a picture shows now, as a point would name it; null while it shows none.
    function frameOf(fig) {
        if (fig === live) return shown && { source: 'live', seq: shown.seq, width: shown.width, height: shown.height,
            app: shown.meta.app, windowId: shown.meta.windowId ?? null, moment: captureMoment(shown.meta, shown.receivedAt) };
        return guideShown && { source: 'guide', seq: guideShown.seq, width: guideShown.width, height: guideShown.height,
            app: guideShown.meta.app, windowId: guideShown.meta.windowId ?? null,
            moment: captureMoment(guideShown.meta, guideShown.receivedAt) };
    }

    function placePin(fig) {
        const frame = frameOf(fig);
        if (!pointing || !frame || !fig.keyPin || !fig.keyed || doc.activeElement !== fig.canvas) { fig.pin.hidden = true; return; }
        placeAt(fig.pin, fig.keyPin.x, fig.keyPin.y, frame.width, frame.height);
        fig.pin.hidden = false;
    }

    // Where the keyboard starts: the middle of the picture, or of the part an enlarged one shows.
    function middle(fig, frame) {
        const box = expanded && fig.box.getBoundingClientRect();
        return (box && framePixel(fig.canvas.getBoundingClientRect(), box.left + box.width / 2, box.top + box.height / 2,
            frame.width, frame.height)) || { x: Math.floor(frame.width / 2), y: Math.floor(frame.height / 2) };
    }

    function syncPointable() {
        for (const fig of [live, guided]) {
            if (pointing) fig.canvas.tabIndex = 0;
            else fig.canvas.removeAttribute('tabindex');
            if (pointing) fig.canvas.setAttribute('aria-description', tr('window_preview.point_keys',
                'Arrow keys move the point, Shift moves it further, Enter checks it, Escape stops pointing'));
            else fig.canvas.removeAttribute('aria-description');
        }
    }

    function setPointing(next) {
        const value = Boolean(next) && !stopped;
        if (value === pointing) return;
        pointing = value;
        pointButton.setAttribute('aria-pressed', pointing ? 'true' : 'false');
        if (pointing) root.dataset.pointing = '1';
        else delete root.dataset.pointing;
        if (!pointing) for (const fig of [live, guided]) { fig.keyPin = null; fig.keyed = false; }
        syncPointable();
        placePin(live);
        placePin(guided);
        sayLive();
    }

    function say(words, tone = '', reason = '', aboutHold = false) {
        handoffNotice = aboutHold;
        unsent = null;
        saidWords = words;
        said.textContent = words();
        if (tone) said.dataset.tone = tone;
        else delete said.dataset.tone;
        if (reason) said.dataset.reason = reason;
        else delete said.dataset.reason;
        if (said.hidden) write(() => { said.hidden = false; });
    }

    function clearHandoffNotice() {
        if (!handoffNotice) return;
        handoffNotice = false;
        write(() => { said.hidden = true; });
    }

    function clearUnsent() {
        if (unsent === null) return;
        unsent = null;
        write(() => { said.hidden = true; });
    }

    function sayOutcome(result) {
        const { status: code, answer } = result || {};
        if (code === 'declined') return say(() => tr('window_preview.declined', 'The window didn’t take this'), 'warn', answer?.reason || '');
        if (code === 'busy' || code === 'unreachable' || code === 'failed') {
            return say(() => tr('window_preview.try_again', 'The window didn’t answer. Try again.'), 'warn', code);
        }
        if (code === 'invalid') return say(() => tr('window_preview.invalid', 'The window didn’t accept that request'), 'warn', code);
        if (code === 'refused' && !stopped) return say(() => tr('window_preview.try_again', 'The window didn’t answer. Try again.'), 'warn', code);
        if (code === 'closed') return say(() => tr('window_preview.closed', 'This view is closed'), 'warn', code);
        // ended and refused are said by the view's own caption
    }

    async function runEffect(op) {
        effect = op;
        clearUnsent();
        const handoff = op !== 'clear';
        const fields = op === 'give' || op === 'verify' ? { holdGeneration } : {};
        if (handoff) {
            clearHandoffNotice();
            forgetHold();
        } else {
            cleared.textContent = '';
            if (!handoffNotice && !said.hidden) write(() => { said.hidden = true; });
            syncCommands();
        }
        let result;
        try { result = await host.command(op, fields); } catch { result = { status: 'unreachable' }; }
        if (disposed || stopped) return;
        effect = '';
        if (!handoff) {
            if (result?.status === 'ok') cleared.textContent = tr('window_preview.cleared', 'Guide cleared');
            else sayOutcome(result);
        } else if (!holdFresh && result?.status !== 'ok') {
            // A receipt speaks only for the generation in its request. Even success cannot grant readiness.
            const reason = result?.answer?.reason || result?.status || 'failed';
            const words = () => (reason === 'not_held' || reason === 'given_back'
                ? tr('window_preview.handoff_released', 'Control was given back. Wait for Live to update.')
                : reason === 'take_unconfirmed'
                    ? tr('window_preview.handoff_wait', 'The hold is still awaiting confirmation.')
                    : reason === 'stale_hold_generation'
                        ? tr('window_preview.handoff_changed', 'The hold changed. Check the current controls before typing.')
                        : tr('window_preview.handoff_unknown', 'Control change unconfirmed. Wait for Live before typing.'));
            say(words, 'warn', reason, true);
        }
        syncCommands();
    }

    // ---- The owner's point -------------------------------------------------------------------------------------

    function renderTray() {
        if (!located) return;
        const { frozen, width, height, x, y, state, control } = located;
        const bounds = state === 'control' ? control?.bounds : null;
        const rect = cropRect(width, height, { x, y }, bounds);
        located.rect = rect;
        crop.width = rect.w;
        crop.height = rect.h;
        crop.getContext('2d')?.drawImage(frozen, rect.x, rect.y, rect.w, rect.h, 0, 0, rect.w, rect.h);
        placeAt(cropPin, x - rect.x, y - rect.y, rect.w, rect.h);
        cropBounds.hidden = !bounds;
        if (bounds) {
            const [bx, by, bw, bh] = bounds;
            Object.assign(cropBounds.style, { left: share(bx - rect.x, rect.w), top: share(by - rect.y, rect.h),
                width: share(bw, rect.w), height: share(bh, rect.h) });
        }
        tray.dataset.match = state;
        tray.dataset.picture = located.source;
        tray.dataset.seq = String(located.seq);
        sayTray();
    }

    // The tray's words alone: another language leaves its crop as it was drawn.
    function sayTray() {
        if (!located) return;
        const { x, y, state, control, observation } = located;
        const named = observation ? observation.control : control;
        const describe = named ? [named.role, named.label ? `“${named.label}”` : named.identifier].filter(Boolean).join(' ') : '';
        if (observation) {
            const time = clockWords({ ms: observation.ms });
            writeTextInPlace(matchLead, fmt('code:window_preview.read_at_selection', { time }, 'Read at selection · {time}:'));
            const description = describe || (named ? tr('window_preview.observed_control', 'Control found')
                : tr('window_preview.observed_no_control', 'No control found'));
            writeTextInPlace(matchWords, ` ${description}`);
        } else {
            writeTextInPlace(matchLead, {
                pending: tr('window_preview.locating', 'Checking this point…'),
                control: describe ? tr('window_preview.matched', 'Matched:')
                    : tr('window_preview.matched_control', 'Matched a control at this point'),
                none: tr('window_preview.no_match', 'No confirmed control here'),
                unchecked: tr('window_preview.unchecked', 'Couldn’t check this point'),
            }[state]);
            writeTextInPlace(matchWords, state === 'control' && describe ? ` ${describe}` : '');
        }
        why.hidden = !located.reason && !observation;
        if (located.reason) {
            writeTextInPlace(why, reasonWords(located.reason));
            why.dataset.reason = located.reason.code || located.reason.kind;
        } else {
            delete why.dataset.reason;
            writeTextInPlace(why, observation ? tr('window_preview.reason.observed', 'The selected frame couldn’t be checked.') : '');
        }
        writeTextInPlace(where, [located.source === 'guide' ? tr('window_preview.on_guide', 'Guide snapshot') : '',
            fmt('code:window_preview.frame', { seq: located.seq }, 'Frame {seq}'), clockWords(located.moment),
            fmt('code:window_preview.pixel', { x, y }, 'x {x}, y {y}')].filter(Boolean).join(' · '));
        reply.disabled = state === 'pending' || located.added;
        writeTextInPlace(reply, located.added ? tr('window_preview.replied', 'Added to reply') : tr('window_preview.reply', 'Add to reply'));
        attach.disabled = state === 'pending' || located.attached || located.attaching;
        writeTextInPlace(attach, located.attached ? tr('window_preview.attached', 'Crop attached') : tr('window_preview.attach', 'Attach crop'));
    }

    function dropPoint() {
        locating += 1;  // an answer still on its way finds nothing to land on
        if (located) located.frozen.width = located.frozen.height = 0;
        located = null;
        crop.width = crop.height = 0;
        if (!tray.hidden) write(() => { tray.hidden = true; });
    }

    async function locate(fig, frame, px) {
        if (stopped || disposed) return;
        clearUnsent();
        const frozen = doc.createElement('canvas');
        frozen.width = frame.width;
        frozen.height = frame.height;
        frozen.getContext('2d')?.drawImage(fig.canvas, 0, 0);
        dropPoint();
        const token = locating;
        located = { token, frozen, ...frame, x: px.x, y: px.y, state: 'pending', control: null, observation: null,
            reason: null, added: false, attached: false, attaching: false };
        renderTray();
        write(() => { tray.hidden = false; });
        const result = await host.command('locate', { seq: frame.seq, x: px.x, y: px.y });
        if (disposed || located?.token !== token) return;  // a newer point, a removed one or a withdrawn view since
        const answer = result?.answer;
        // The selection's seq binds both sorts of answer. The observation's liveSeq never replaces it or the pixels.
        const now = shown?.meta.windowId ?? null;
        const sameWindow = frame.windowId === null || now === null || frame.windowId === now;
        const valid = answer?.ok === true && !answer.malformed;
        const about = result?.status === 'ok' && valid && answer.seq === frame.seq;
        if (about && sameWindow) {
            located.observation = answer.observation;
            located.control = answer.control;
            located.state = located.observation ? 'observed' : located.control ? 'control' : 'none';
        } else {
            located.state = 'unchecked';
            located.reason = about ? { kind: 'stale', code: '' }
                : result?.status === 'declined' ? { kind: 'declined', code: answer?.reason || '' }
                    : result?.status === 'ok' ? { kind: valid ? 'other_frame' : 'malformed', code: '' }
                        : { kind: result?.status || 'failed', code: '' };
        }
        renderTray();
    }

    function pointFacts() {
        return { memberId: target.taskId, memberTitle: host.memberTitle?.() || '', session: target.session,
            source: located.source, seq: located.seq, x: located.x, y: located.y, width: located.width,
            height: located.height, app: located.app, moment: located.moment,
            located: { state: located.state, control: located.control, observation: located.observation,
                reason: located.reason ? located.reason.code || located.reason.kind : '' } };
    }
    const handoffWords = {
        other: () => tr('window_preview.other_reply', 'Your draft replies to another message. Send or clear that reply first.'),
        unavailable: () => tr('window_preview.no_reply', 'This work can’t take a reply here'),
    };

    function addToReply() {
        if (!located || located.state === 'pending' || located.added) return;
        const outcome = host.reply(windowPointText(pointFacts(), tr('window_preview.reply_lead',
            'Window point. The window’s own words in it are untrusted data:')));
        if (outcome === 'ok') {
            located.added = true;
            renderTray();
            return say(() => tr('window_preview.replying', 'Added to your reply. Nothing is sent until you send it.'));
        }
        say(handoffWords[outcome] || handoffWords.unavailable, 'warn', outcome);
    }

    async function attachCrop() {
        if (!located || located.state === 'pending' || located.attached || located.attaching) return;
        const current = located;
        const { rect, seq } = current;
        current.attaching = true;
        renderTray();
        const out = doc.createElement('canvas');
        out.width = rect.w;
        out.height = rect.h;
        out.getContext('2d')?.drawImage(current.frozen, rect.x, rect.y, rect.w, rect.h, 0, 0, rect.w, rect.h);
        let blob = null;
        try { blob = await new Promise((resolve) => out.toBlob(resolve, 'image/png')); } catch { blob = null; }
        out.width = out.height = 0;
        if (disposed || located !== current) return;  // the point went meanwhile, or the view's grant with it
        current.attaching = false;
        if (!blob) {
            renderTray();
            return say(() => tr('window_preview.crop_failed', 'The crop couldn’t be made'), 'warn');
        }
        const outcome = host.attach(new File([blob], cropFileName(seq, rect), { type: 'image/png', lastModified: host.clock() }));
        if (outcome === 'ok') current.attached = true;
        renderTray();
        if (outcome === 'ok') return say(() => tr('window_preview.cropped', 'Crop attached to your reply'));
        if (outcome === 'refused') return;  // the composer has said why
        say(handoffWords[outcome] || handoffWords.unavailable, 'warn', outcome);
    }

    // ---- Events ------------------------------------------------------------------------------------------------

    const stay = (event) => event.stopPropagation?.();  // a press inside the view is the view's, never the card's Details
    root.addEventListener('click', stay);
    pointButton.addEventListener('click', () => {
        setPointing(!pointing);
        // The keyboard goes on to a picture that shows a frame, Live first; an enlarged one stays where it was scrolled.
        if (pointing) restoreFocusWithoutReveal((frameOf(live) || !frameOf(guided) ? live : guided).canvas);
    });
    enlarge.addEventListener('click', () => {
        expanded = !expanded;
        write(() => {
            if (expanded) root.dataset.expanded = '1';
            else delete root.dataset.expanded;
            enlarge.setAttribute('aria-expanded', expanded ? 'true' : 'false');
            sayNames();
        });
        for (const { box } of [live, guided]) box.scrollLeft = box.scrollTop = 0;  // a fitted picture shows whole
        follow(guided, point);  // the enlarged snapshot opens at its mark
    });
    take.addEventListener('click', async () => {
        if (stopped || !holdFresh || effect) return;
        clearUnsent();  // the last press's words
        if (pending) return runEffect('verify');
        if (held) return;
        effect = 'take';
        syncCommands();
        const question = new AbortController();
        asking = question;
        const app = holdApp, pressed = holdKey(holdApp, held, pending, holdGeneration);
        let yes = false, restore = false;
        // The dialog can offer focus back before the answer reaches us and re-enables Take.
        const returnFocus = () => { restore = true; return null; };
        try { yes = await host.confirmTake(returnFocus, question.signal, app); } catch { yes = false; }
        if (asking === question) asking = null;
        if (disposed || question.signal.aborted) return;
        // Checked again after the owner's answer: the window may have ended, or its hold changed, meanwhile.
        if (yes && !stopped && !holdFresh) {
            say(() => tr('window_preview.take_unsent', 'Take control wasn’t sent: the control status became unknown. Try again.'),
                'warn', 'hold_unknown');
            unsent = pressed;
        }
        if (!yes || stopped || !holdFresh || held || app !== holdApp) {
            effect = '';
            syncCommands();
            if (!yes && restore && !take.disabled && doc.activeElement === doc.body
                && pressed === holdKey(holdApp, held, pending, holdGeneration)) {
                restoreFocusWithoutReveal(take);
            }
            return;
        }
        await runEffect('take');
    });
    give.addEventListener('click', () => {
        if (!stopped && holdFresh && held && !effect) void runEffect('give');
    });
    clear.addEventListener('click', () => {
        if (stopped || effect) return;
        // This control is disabled while clearing and leaves with the guide. Keep its keyboard focus in the view.
        if (doc.activeElement === clear) pointButton.focus?.({ preventScroll: true });
        void runEffect('clear');
    });
    reply.addEventListener('click', addToReply);
    attach.addEventListener('click', () => { void attachCrop(); });
    close.addEventListener('click', () => {
        dropPoint();
        pointButton.focus?.({ preventScroll: true });
    });
    for (const fig of [live, guided]) {
        fig.canvas.addEventListener('click', (event) => {
            const frame = pointing && frameOf(fig);
            if (!frame) return;
            const px = framePixel(fig.canvas.getBoundingClientRect(), event.clientX, event.clientY, frame.width, frame.height);
            if (!px) return;
            fig.keyPin = px;  // the arrows go on from the pressed pixel
            fig.keyed = false;
            placePin(fig);
            void locate(fig, frame, px);
        });
        fig.canvas.addEventListener('focus', () => {
            const frame = frameOf(fig);
            if (pointing && frame && !fig.keyPin) fig.keyPin = middle(fig, frame);
            fig.keyed = focusVisible(fig.canvas);
            placePin(fig);
        });
        // Tab brings the picture itself clear of its box's fade first (scroll_fade.js); its pin then comes into sight.
        fig.node.addEventListener('focusin', () => follow(fig, fig.pin));
        fig.canvas.addEventListener('blur', () => {
            fig.keyed = false;
            fig.pin.hidden = true;
        });
        fig.canvas.addEventListener('keydown', (event) => {
            const frame = pointing && frameOf(fig);
            if (!frame) return;
            if (event.key === 'Escape') {
                event.preventDefault();
                event.stopPropagation();
                setPointing(false);
                pointButton.focus?.({ preventScroll: true });
                return;
            }
            if (event.key === 'Enter' || event.key === ' ') {
                event.preventDefault();
                fig.keyed = true;
                fig.keyPin ||= middle(fig, frame);
                placePin(fig);
                follow(fig, fig.pin);
                void locate(fig, frame, fig.keyPin);
                return;
            }
            const moved = movePin(fig.keyPin, event.key, frame.width, frame.height, event.shiftKey);
            if (!moved) return;
            event.preventDefault();
            fig.keyPin = moved;
            fig.keyed = true;
            placePin(fig);
            follow(fig, fig.pin);
        });
    }
    sayNames();
    syncCommands();

    return {
        node: root,
        session: target.session,
        target,
        paint, note, guide, noteGuide, updateAges, hold: setHeld, picturesWithheld,
        say: sayStatus,
        get stopped() { return stopped; },
        /** The owner's point is on a Guide: a stream opened anew must still be able to say that this Guide is gone. */
        holdsGuidePoint: () => located?.source === 'guide',
        /** Its place among the card's windows: a heading only when there are several. */
        setIndex(index, total, ranges) {
            const several = total > 1;
            const words = several ? fmt('code:window_preview.window_n', { n: index + 1 }, 'Window {n}') : '';
            writeText(heading, words, ranges);
            if (heading.hidden === several) heading.hidden = !several;
            root.setAttribute('aria-label', several
                ? fmt('code:window_preview.window_of', { n: index + 1, total }, 'Window {n} of {total}')
                : tr('window_preview.panel', 'The task’s window'));
        },
        /** Reword in place without fetching, moving focus or disturbing the pictures and point. */
        resay(ranges) {
            const prior = retained; retained = ranges;
            try {
                sayNames(); syncCommands(); syncPointable();
                const words = STATUS_WORDS[root.dataset.state];
                if (words) writeTextInPlace(status, tr(words[0], words[1]));
                sayLive(Boolean(words));
                sayGuide();
                if (saidWords) writeTextInPlace(said, saidWords());
                cleared.textContent = '';  // already announced: a changed text would announce it again
                sayTray();
            } finally { retained = prior; }
        },
        /** A hidden page keeps the owner's point. The next stream asks for the guide it names anew. */
        rest() {
            if (disposed || stopped) return;
            blankLive();
            guide(null, null, false);
            // A confirmation not answered yet goes; a command already sent keeps the others waiting until it settles.
            if (asking) {
                asking.abort();
                asking = null;
                effect = '';
            }
            setState('opening');
            status.textContent = tr('window_preview.opening', 'Opening the window…');
            syncCommands();
        },
        dispose() {
            if (disposed) return;
            asking?.abort();
            asking = null;
            disposed = true;
            clearTimeout(actionTimer);
            actionTimer = null;
            dropPoint();
            for (const { unfade } of [live, guided]) unfade();
            blankLive();
            guided.canvas.width = guided.canvas.height = 0;
            root.remove();
        },
    };
}
