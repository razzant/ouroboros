/**
 * The Model sheet (docs/DESIGN.md "Composer owner controls", owner 12.11 «A»): one floating sheet that a press on a
 * Model capsule (composer_model.js) or on a work's model fact (card_model.js) opens, never hover. From the top: what
 * the caller puts first (a work's own acts), the search field and its help, the list of models (model_list.js: Main,
 * Pinned, Recent, All sources), and at its foot the processing tier strip (processing_choice.js) with what its choice
 * applies to; redundant Standard controls are hidden, and a caller that only picks a model (the model rules' page,
 * settings_model_rules.js) has no strip. It floats above its anchor without moving the composer or
 * transcript; in the stack layout a bottom sheet over a scrim, whose field waits for its own press (no keyboard raised
 * by opening).
 *
 * One sheet in the window: opening another closes this one. A press outside, Escape (after the field's own), focus
 * leaving for the page, or the caller's `close()` close it; a pick closes it through the caller, a Pin and a tier
 * do not. Focus returns to `returnFocus` when the keyboard closed it. The bottom sheet is modal over its scrim
 * (DESIGN §10 "Layers and dismissal"): a press on the scrim closes it and only it, at the press's own click, so the
 * tap that dismisses reaches nothing beneath; Back closes it alone (layers.js bindDialogLayer). Being modal, it
 * holds the focus (bindDialogFocus): opened by a finger the sheet itself takes it, so no keyboard rises, and Tab and
 * Shift+Tab wrap inside it, never reaching what lies under the scrim. The page's notices wait behind it (toast.js), so
 * what a Pin or a tier answers while it stays open is said in it (`modalNotice(handle.el, page)`, named at the press) and
 * leaves with it; the desktop's floating sheet is not modal and its answers stay the page's. Only its room's media
 * acknowledgement, which it would cover, waits for its close (room_notice.js).
 *
 * All of that is the sheet's own (`openSheet`), whatever it lists: what waits for the owner opens in one too
 * (main_waiting.js).
 */
import { routeKey, routeSource, settingsPlanSource } from './chat_model_routes.js';
import { translateNow } from './i18n.js';
import { MODEL_ID_HELP } from './model_chooser.js';
import { createModelList, modelSearchField } from './model_list.js';
import { createTierStrip, pinDecides } from './processing_choice.js';
import { holdMediaSharingNotice } from './room_notice.js';
import { disposeNotices } from './toast.js';
import { bindDialogFocus } from './ui_interactions.js';
import { bindDialogLayer } from './layers.js';

let serial = 0;
let current = null;

/** Closes the open sheet, if any; with `within`, only one whose anchor lies there (a room leaving the screen takes its
 *  own sheet with it, never another room's). */
export function closeModelSheet({ within = null } = {}) {
    if (current && (!within || within.contains?.(current.anchor))) current.close({ focus: false });
}

/**
 * `anchor` is what it stands by (the composer row, a card's fact), `label` its accessible name, `head` an optional
 * node above the field, `list` the options of createModelList (minus its field and element), `tier` the strip's
 * `{ onChoose(tier), view(), mainRoute() }` (`view()` returns the strip's paint; `mainRoute()` names the route using
 * Main's pin, if any, so this sheet can ask for that exact binding), null for a sheet without one. The rest are the
 * sheet's own (`openSheet`), whose handle comes back with `{ input, paint }`.
 */
export function openModelSheet({ label = 'Model', head = null, list, tier = null, coarse = () => false,
    onClose = () => {}, doc = globalThis.document, ...own }) {
    const id = `model-sheet-${++serial}`;
    const { label: field, input } = modelSearchField(doc, `${id}-list`);
    // Under the field, its help: any model ID the source supports can be typed (the chooser's one sentence).
    const help = doc.createElement('span');
    help.className = 'ui-field-help';
    help.id = `${id}-help`;
    help.textContent = MODEL_ID_HELP;
    input.setAttribute('aria-describedby', help.id);
    const grid = doc.createElement('div');
    grid.className = 'model-sheet-list';
    grid.id = `${id}-list`;
    let sheet = null;
    const strip = tier ? createTierStrip({ doc, id: `${id}-tier`, onChoose: (choice) => tier.onChoose(choice),
        onFocusLost: () => (sheet.bottom && coarse() ? sheet.el : input).focus({ preventScroll: true }) }) : null;
    let askedPin = '';
    let askedSettings = false;
    let settingsRead = null;
    let activePlans = [], visiblePlans = new Set();
    const plansWhileReading = new Set();
    const omitsPlan = (index, id) => index.connectionPlansKnown && !index.connections.some((key) => key.id === id);
    function readSettings() {
        // A fresh read covers every source already seen, even when the store queues it behind another GET.
        plansWhileReading.clear();
        const reading = list.store.readConnections?.({ fresh: true });
        if (!reading || reading === settingsRead) return;
        settingsRead = reading;
        void reading.then(() => {
            if (!sheet.isOpen() || settingsRead !== reading) return;
            settingsRead = null;
            const index = list.store.index();
            const missed = [...plansWhileReading].some((id) => visiblePlans.has(id) && omitsPlan(index, id));
            plansWhileReading.clear();  // failure or repeated omission alone cannot re-arm a source
            if (missed) readSettings();
        });
    }
    function readBindings() {
        const { store } = list;
        const index = store.index();
        const pinRoute = tier?.mainRoute?.(), pinKey = routeKey(pinRoute);
        if (pinKey !== askedPin) askedPin = '';
        const needsPin = pinRoute && !askedPin && pinDecides(index, pinRoute);
        // Settings alone names a compatible key's plan. Main and the current choice can move independently of the
        // list: read when either comes onto a new source, even on returning to one still shown in Pins or Recent.
        // The current choice need not ask again for the source Main already holds. A key that only joins the list (the
        // pins answer while the first read is out) asks again when a confirmed document omits it: the read out names
        // every key, and an unconfirmed document names none.
        const active = [list.main(), list.current()].map(routeSource);
        const [main, chosen] = active;
        const sources = new Set([...active, ...index.sources.map(({ id }) => id),
            ...store.pins().map(routeSource), ...list.recents().map(routeSource)].filter(settingsPlanSource));
        const addedPlans = [...sources].filter((id) => !visiblePlans.has(id));
        const needsPlan = (settingsPlanSource(main) && main !== activePlans[0])
            || (chosen !== main && settingsPlanSource(chosen) && chosen !== activePlans[1])
            || addedPlans.some((id) => !askedSettings || omitsPlan(index, id));
        if (settingsRead && !index.connectionPlansKnown) {
            for (const id of addedPlans) plansWhileReading.add(id);
        }
        // Record the observation before reading: the store withdraws old facts synchronously and can repaint here.
        // A failed answer, catalogue repaint or reorder alone does not make the same source new again.
        activePlans = active;
        visiblePlans = sources;
        if (!needsPin && !needsPlan) return;
        askedSettings = true;
        askedPin = pinKey;
        readSettings();
    }
    const rows = createModelList({ ...list, el: grid, input, id,
        onLeave: ({ focus }) => sheet.close({ focus }), onPaint: () => sheet?.reposition() });
    const paint = () => {
        if (sheet && !sheet.isOpen()) return;
        readBindings();
        rows.paint();
        strip?.paint(tier.view());
        sheet?.reposition();
    };
    sheet = openSheet({ ...own, label, coarse, doc, paint, start: () => input,
        parts: [head, field, help, grid, strip?.el].filter(Boolean),
        onClose: () => {
            rows.destroy();
            strip?.destroy();
            onClose();
        } });
    return Object.assign(sheet, { input, paint });
}

/**
 * The sheet itself. `anchor` is what it stands by, `label` its accessible name, `name` a class of its own, `parts` its
 * nodes from the top; `paint()` writes their words before it is measured and `start()` names what a keyboard or a mouse
 * starts on. `stack()` says whether the layout is the phone's, `coarse()` whether a finger opened it, `place(sheet,
 * anchor)` binds its position (bindPopoverPosition). `onClose()` follows its close. Returns `{ el, anchor, bottom,
 * reposition, isOpen, close }`.
 */
export function openSheet({ anchor, label, name = '', parts, paint = () => {}, start, stack = () => false,
    coarse = () => false, place, onClose = () => {}, returnFocus = null, doc = globalThis.document }) {
    current?.close({ focus: false });
    const sheet = doc.createElement('div');
    sheet.className = `ui-popup model-sheet ${name}`.trim();
    sheet.setAttribute('role', 'dialog');
    sheet.setAttribute('aria-label', label);
    const bottom = Boolean(stack());
    let scrim = null;
    if (bottom) {
        sheet.dataset.sheet = 'bottom';
        sheet.setAttribute('aria-modal', 'true');
        scrim = doc.createElement('div');
        scrim.className = 'model-sheet-scrim';
        scrim.setAttribute('aria-hidden', 'true');
        const grab = doc.createElement('span');
        grab.className = 'model-sheet-grab';
        grab.setAttribute('aria-hidden', 'true');
        sheet.append(grab);
    }
    sheet.append(...parts);
    if (scrim) doc.body.append(scrim);
    doc.body.append(sheet);
    const releaseSharing = bottom ? null : holdMediaSharingNotice(anchor);
    let closed = false;
    let position = null;
    let disposeFocus = null, disposeLayer = null;

    // A press outside closes it (the anchor's own press is its caller's: it toggles); Escape from anywhere closes it
    // (inside, the field's Escape comes first); focus leaving for the page closes it. The scrim is the sheet's own:
    // its click closes it, so a finger lifting there never lands on what lies under it.
    // A page notice beside the floating sheet is still usable: its × only hides the notice, never the sheet.
    // The bottom sheet is modal and keeps its own trap; nothing outside it is exempt.
    const inside = (node) => sheet.contains(node) || Boolean(scrim?.contains(node)) || Boolean(anchor?.contains?.(node))
        || (!bottom && Boolean(node?.closest?.('.toast')));
    const onOutside = (event) => { if (!inside(event.target)) close({ focus: false }); };
    const onScrim = (event) => { event.preventDefault?.(); close({ focus: false }); };
    const onPageKey = (event) => {
        if (event.key !== 'Escape' || event.defaultPrevented) return;
        event.preventDefault();
        event.stopPropagation?.();
        close({ focus: true });
    };
    const onFocusOut = (event) => {
        const to = event.relatedTarget;
        if (to && !inside(to)) close({ focus: false });
    };
    function close({ focus = false } = {}) {
        if (closed) return;
        closed = true;
        doc.removeEventListener('pointerdown', onOutside, true);
        doc.removeEventListener('keydown', onPageKey);
        sheet.removeEventListener('focusout', onFocusOut);
        scrim?.removeEventListener('click', onScrim);
        position?.destroy?.();
        disposeLayer?.();
        disposeFocus?.({ restoreFocus: false });  // the focus goes back below, once, as it does for the floating sheet
        disposeNotices(sheet);
        sheet.remove();
        scrim?.remove();
        releaseSharing?.();
        if (current === handle) current = null;
        onClose();
        if (focus && returnFocus?.isConnected) returnFocus.focus({ preventScroll: true });
    }
    const handle = {
        el: sheet, anchor, bottom, close,
        reposition: () => position?.reposition(),
        isOpen: () => !closed,
    };
    current = handle;
    paint();
    translateNow(sheet);  // its words before it is measured against its anchor, not at the overlay's next frame
    position = bottom ? null : place(sheet, anchor);
    doc.addEventListener('pointerdown', onOutside, true);
    doc.addEventListener('keydown', onPageKey);
    sheet.addEventListener('focusout', onFocusOut);
    scrim?.addEventListener('click', onScrim);
    // Under a finger opening raises no keyboard: a field takes focus on its own press. A keyboard or a mouse starts
    // in it. The bottom sheet traps Tab; a finger's sheet starts on itself, so the focus is already inside.
    const finger = Boolean(coarse());
    if (bottom) {
        disposeFocus = bindDialogFocus(sheet, { initialFocus: finger ? sheet : start(), returnFocus: null });
        disposeLayer = bindDialogLayer(sheet, () => close({ focus: true }));
    } else if (!finger) start()?.focus({ preventScroll: true });
    return handle;
}
