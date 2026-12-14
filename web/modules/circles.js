// Circles (docs/DESIGN.md "Circles"): the one home of the places Ouroboros lives in, gathered into circles of people
// whose shared words every place in a circle inherits beside its own notes. The page header carries New circle; the
// body is one .ui-card directory: each circle is a row that opens (details.ui-disclosure, the Dashboard's Details
// recipe), its head the circle's name, its words in one ellipsized line and the factual count of its places; one
// circle is open at a time. Open, a circle shows its words in the voice of whoever wrote them, three lines fading on
// the shared edge while they run longer, More opening them whole in place (Edit swaps them for its name, the whole
// words and model with Save, Cancel and Delete; the words themselves are not a control), Add a place and its place
// rows; the last row holds the places in no circle, open at once while there is no circle to choose. A
// circle may have a model: its places think with it unless one has its own, and the default is the consciousness
// model (owner 10.11); the head names the circle's model only when it has one, and the open circle says how many of
// its places keep their own. placeRowHtml is the app's one place row: the place's own name, the service as a quiet
// label, the state word, readiness only when it is not simply on, the time of its last captured event, its model only
// when the place overrides, and under them its optional one-line description; a press opens the place sheet. No wake
// list, spend, summary or feed here: Main is where attention goes.
import { bindPageHeader, renderPageHeader } from './page_header.js';
import { escapeHtmlAttr as escapeHtml } from './ui_primitives.js';
import { tr, fmt } from './i18n.js';
import { chipHtml, relativeAge, skillIconHtml } from './skill_presentation.js';
import { PLACES_CHANGED_EVENT, announcePlacesChange, connectorKey, createCircle, deleteCircle, failureText, isOwnerBotPair, readPlaceConnector, readPlaces, updateCircle } from './consciousness_api.js';
import { noKindChecked, placeInstance, placeModelWord, placeService, placeStateWord, placeTitle, sameWords, writtenByWord } from './consciousness_words.js';
import { getContributions, isPlaceChange } from './contributions.js';
import { bindModelChoosers, modelChooserHtml, updateModelChooser } from './model_chooser.js';
import { modelCatalog } from './model_catalog_store.js';
import { modelSuggestions, openPlaceSheet, ownerBotGroupsOff, statusLine } from './place_sheet.js';
import { catalogPrograms } from './model_program.js';
import { openConnectPlace, ownerWordsFieldHtml } from './place_connect.js';
import { openConfirmDialog } from './confirm_dialog.js';
import { circlePlaces, createOwnOuroboroses, ownFocusKey, wroteRoom } from './own_ouroboroses.js';
import { openCodeCheck, openIntroduction } from './peer_intro.js';
import { PEER_VISIBILITY_EVENT } from './read_ahead.js';
import { bindVisitOverlay } from './ui_interactions.js';

const SEP = ' · ';
const UNASSIGNED = 'none';
const OWNER_VOICE = new Set(['owner', 'migration']);
// The state word's tone: a live place is the ok dot, a silent or paused one the muted dot, and so is a place a cause
// keeps quiet (the host's `quiet`: the switch off, Panic, the allowance spent, Advises) or that has no wake kind
// checked (`noKindChecked`).
const STATE_TONE = { active: 'ok', silent: 'muted', paused: 'muted' };

/** «model glm-5.3»: a model named as a fact of a row or a head. The words name a model, so the overlay leaves them. */
const modelFactHtml = (model) => `<span data-i18n-fmt="model {model}">${escapeHtml(fmt('model {model}', { model: placeModelWord(model) }))}</span>`;
/** A place that thinks with a model of its own, not its circle's or the consciousness model. */
const overrides = (place) => place.modelRoute?.layer === 'place';

/** «2 h ago» from the last captured event; a place without one says so (never «no activity»). */
export const lastEventText = (place) => (place.lastActivityAt
    ? relativeAge(place.lastActivityAt) || tr('places.event.unknown', 'last event unknown')
    : tr('places.no_event', 'no captured event'));

/** One place row for every list of places: a door to its sheet (DESIGN "Doors and containers"). `source` is the row's
 *  quiet service label (the service, with the instance when two rows of the list would read the same). */
export function placeRowHtml(place, { title = '', source = '', status = null } = {}) {
    const groupOff = ownerBotGroupsOff(place, status);
    const readiness = groupOff?.text || (place.readiness && place.readiness.tone !== 'ok'
        ? tr(`places.readiness.${place.readiness.text}`, place.readiness.text) : '');
    const word = tr(`places.state.${place.state}`, placeStateWord(place.state));
    // Why it is quiet, in the host's words (owner 15.11, 5A: the Panic, the switch, the allowance, the level), in place
    // of a stored word it does not do now; the stored choice stays the sheet's. A place no cause keeps quiet, not
    // Paused, with no kind checked says that setting beside its state, promising neither a wake nor silence: the kinds
    // themselves stay in the sheet's "What calls it here".
    const unchecked = place.connector !== 'ouroboros' && !place.quiet && place.state !== 'paused' && noKindChecked(place);
    const state = place.quiet ? tr(place.quiet.word, place.quiet.word)
        : unchecked ? `${word}${SEP}${tr('places.unchecked', 'no wake kinds checked')}` : word;
    const when = lastEventText(place);
    const name = title || placeTitle(place);
    // The service as a quiet label, unless the name already is it (a whole account no status has named yet).
    const service = source || placeService(place);
    const where = sameWords(name, service) ? '' : service;
    const description = place.description?.text || '';
    // A personal Telegram group whose bridge is unavailable keeps its saved Active word, without a green dot.
    const ownerBotNotReady = isOwnerBotPair(place) && readiness;
    const tone = place.quiet || unchecked || ownerBotNotReady ? 'muted' : STATE_TONE[place.state] || 'muted';
    // Its model is a fact of the row only when the place overrides: an inheriting place says nothing.
    const own = overrides(place) ? place.model || place.modelRoute.value : '';
    // The state and why it is quiet own the status slot; the last event rides the quiet service label, so a cause never
    // reads as «since then» (Panic · yesterday).
    const facts = `<span class="ui-status" data-tone="${tone}">${escapeHtml(state)}</span>${readiness
        ? `${SEP}<span data-tone="${escapeHtml(groupOff?.tone || place.readiness.tone)}">${escapeHtml(readiness)}</span>` : ''}${own
        ? `${SEP}${modelFactHtml(own)}` : ''}`;
    const label = fmt(where ? 'Open {place} ({where}): {facts}' : 'Open {place}: {facts}', { place: name, where,
        facts: [state, readiness, fmt('last event {when}', { when }), own ? fmt('model {model}', { model: placeModelWord(own) }) : '']
            .filter(Boolean).join('; ') });
    return `<li><button type="button" class="place-row"${place.connector === 'ouroboros' ? ' data-i18n-skip' : ''} data-place-open="${escapeHtml(place.id)}" data-state="${escapeHtml(place.state || '')}" aria-label="${escapeHtml(label)}">
        <span class="place-row-main"><span class="place-glyph" aria-hidden="true">${skillIconHtml(place.icon, 18)}</span><span class="consciousness-place-name" data-i18n-authored>${escapeHtml(name)}</span><span class="place-row-source">${where
            ? `<span data-i18n-authored>${escapeHtml(where)}</span>${SEP}` : ''}${escapeHtml(when)}</span><span class="consciousness-place-facts">${facts}</span></span>
        ${description ? `<span class="place-row-meta" data-i18n-authored>${escapeHtml(description)}</span>` : ''}
    </button></li>`;
}

function placeConnectorStatus(place, statuses = {}) {
    if (!statuses || typeof statuses !== 'object') return null;
    const keyed = statuses[connectorKey(place)];
    const siblingKey = Object.keys(statuses).find((k) => k.startsWith(`${place.connector}:`) && k !== 'telegram-bot:owner_bot');
    const raw = keyed !== undefined ? keyed
        : isOwnerBotPair(place) ? null
            : statuses[place.connector] ?? statuses[`${place.connector}:place`] ?? (siblingKey ? statuses[siblingKey] : null);
    if (isOwnerBotPair(place) && (!raw || (place.accountId && raw.account_id !== place.accountId && !ownerBotGroupsOff(place, raw)))) return null;
    return raw;
}

/** The rows of one list: titles without the circle's name, the instance on the source label where two would read the same. */
export function placeRowsHtml(places, { circle = null, statuses = {} } = {}) {
    const titled = places.map((place) => {
        const status = placeConnectorStatus(place, statuses);
        return { place, status, title: placeTitle(place, { circle, status }) };
    });
    const counts = new Map();
    for (const { title } of titled) counts.set(title, (counts.get(title) || 0) + 1);
    return titled.map(({ place, title, status }) => {
        const instance = counts.get(title) > 1 ? placeInstance(place) : '';
        return placeRowHtml(place, { title, status, source: instance ? `${placeService(place)}${SEP}${instance}` : placeService(place) });
    }).join('');
}

/** «Could not move an old connection: <detail>. Connect it again.», each distinct sentence once (the places
 *  migration's leftovers, said where the places are listed). */
export function migrationProblemLines(problems = []) {
    const lines = problems.map((problem) => {
        const why = (problem.detail || problem.code.replace(/_/g, ' ')).trim().replace(/\.+$/, '');
        return `Could not move an old connection${why ? `: ${why}` : ''}. Connect it again.`;
    });
    return [...new Set(lines)];
}

/** «10 places · 1 paused»: the count, and the places that are not simply active, by state (facts, no summary). */
export function placeCountText(places) {
    const parts = [fmt(places.length === 1 ? '{n} place' : '{n} places', { n: places.length })];
    for (const state of ['silent', 'paused']) {
        const n = places.filter((place) => place.state === state).length;
        if (n) parts.push(fmt(`{n} ${state}`, { n }));
    }
    return parts.join(SEP);
}

/** «2 places here keep a model of their own and do not follow the circle's.»: the member places that override, said
 *  in the open circle because the circle's model does not reach them; '' when none does. */
export function ownModelsText(circle, places) {
    const n = places.filter(overrides).length;
    if (!n) return '';
    if (circle.model) {
        return fmt(n === 1 ? '{n} place here keeps a model of its own and does not follow the circle\'s.'
            : '{n} places here keep a model of their own and do not follow the circle\'s.', { n });
    }
    return fmt(n === 1 ? '{n} place here uses a model of its own.' : '{n} places here use a model of their own.', { n });
}

/** A circle's words in the voice of whoever wrote them: my human's in the owner's tint, Ouroboros's neutral and named.
 *  `long` (measured: they run past three lines) folds them on the shared edge with More beside them in the foot, unless
 *  the owner opened them (`unfolded`: whole, with Less). */
export function circleWordsHtml(circle, { long = false, unfolded = false } = {}) {
    if (!circle.text) return `<p class="consciousness-copy">${tr('circles.words.empty', 'No words yet. Edit says who is here and what Ouroboros is here for.')}</p>`;
    const owner = OWNER_VOICE.has(circle.textAuthor);
    const id = escapeHtml(circle.id);
    const more = actButton('more', unfolded ? tr('circles.words.less', 'Less') : tr('circles.words.more', 'More'),
        `data-circle="${id}" aria-controls="circle-words-${id}" aria-expanded="${unfolded}"${long ? '' : ' hidden'}`, 'btn-ghost');
    return `<div class="place-note circle-words-text${owner ? ' is-owner' : ''}"><p id="circle-words-${id}" data-circle-words="${id}"${unfolded
        ? ' data-unfolded' : long ? ' data-fold-clipped' : ''} data-i18n-authored>${escapeHtml(circle.text)}</p><div class="place-note-foot"${owner && !long
        ? ' hidden' : ''}>${more}${owner ? '' : chipHtml(writtenByWord(circle.textAuthor), 'neutral')}</div></div>`;
}

const rowsHtml = (places, options) => (places.length
    ? `<ul class="place-rows">${placeRowsHtml(places, options)}</ul>`
    : `<p class="consciousness-copy">${tr('circles.empty', 'No place here yet.')}</p>`);
const actButton = (act, label, attrs = '', tone = 'btn-default') => `<button type="button" class="btn ${tone} btn-sm" data-circles-act="${act}" ${attrs}>${escapeHtml(label)}</button>`;

/** The name, words and model of a circle being made or edited: the owner's voice in its field; Delete only for a
 *  saved one. The model is the place sheet's own chooser: suggestions assist typing, and an empty field inherits. */
function circleEditorHtml(key, { name = '', text = '', model = '' }, { saved = false, busy = false, models = null, catalog, modelsFailed = false, own = '' } = {}) {
    const id = escapeHtml(key);
    const disabled = busy ? ' disabled' : '';
    const help = [tr('circles.model.help', 'The model its places think with when they wake; empty uses the Consciousness model in Models. A place may keep its own.'),
        own, modelsFailed ? tr('places.models.unavailable', 'Model suggestions could not be read; your model is kept.') : ''].filter(Boolean).join(' ');
    return `<div class="circle-words circle-editor">
        <label class="ui-field">${tr('circles.name', 'Name')}<input class="ui-control" data-circles-draft="${id}:name" data-i18n-authored value="${escapeHtml(name)}" autocomplete="off" spellcheck="false"></label>
        <label class="ui-field">${tr('circles.words', 'Its words: who is here and what Ouroboros is here for')}${ownerWordsFieldHtml(`data-circles-draft="${id}:text"`, text, 4)}</label>
        <label class="ui-field">${tr('circles.model', 'Model')}${modelChooserHtml(`data-circles-draft="${id}:model" aria-label="${escapeHtml(tr('circles.model', 'Model'))}" aria-describedby="circle-model-help-${id}"`,
            model, `circle-model-options-${id}`, models || [], { placeholder: tr('circles.model.empty', 'Empty uses the consciousness model'), programs: catalogPrograms(catalog) })}</label>
        <div class="ui-field-help" id="circle-model-help-${id}" data-i18n-fmt="circles.model.help">${escapeHtml(help)}</div>
        <div class="place-sheet-actions">${actButton(saved ? 'save' : 'create', tr('circles.save', 'Save'), `data-circle="${id}"${disabled}`)}${actButton(saved ? 'cancel' : 'cancel-new', tr('circles.cancel', 'Cancel'), `data-circle="${id}"${disabled}`, 'btn-ghost')}${saved
            ? `<span class="circle-editor-end">${actButton('delete', tr('circles.delete', 'Delete circle'), `data-circle="${id}"${disabled}`, 'btn-ghost place-danger')}</span>` : ''}</div>
    </div>`;
}

/** One circle: a row of the directory. Its head (the summary) is the one control that opens it; open, the body has
 *  its words, Edit, Add a place and its rows. */
export function circleFoldHtml(circle, places, ui = {}, statuses = {}) {
    const id = escapeHtml(circle.id);
    const open = ui.open === circle.id;
    const drafts = ui.drafts || {};
    const editing = open && ui.editing === circle.id;
    const own = ownModelsText(circle, places);
    const words = editing
        ? circleEditorHtml(circle.id, { name: drafts[`${circle.id}:name`] ?? circle.name, text: drafts[`${circle.id}:text`] ?? circle.text,
            model: drafts[`${circle.id}:model`] ?? circle.model }, { saved: true, busy: ui.busy, models: ui.models, catalog: ui.catalog, modelsFailed: ui.modelsFailed, own })
        : `<div class="circle-words">${circleWordsHtml(circle, { long: ui.long?.get(circle.id) === circle.text,
            unfolded: ui.unfolded?.get(circle.id) === circle.text })}${own
            ? `<p class="consciousness-copy" data-circle-own-models>${escapeHtml(own)}</p>` : ''}
            <div class="place-sheet-actions">${actButton('edit', tr('circles.edit', 'Edit'), `data-circle="${id}"`, 'btn-ghost')}${actButton('add-place', tr('circles.add_place', 'Add a place'), `data-circle="${id}"`)}</div>
        </div>`;
    const line = circle.text.split('\n')[0];
    // The head names the circle's model only when it has one: without one its places follow the consciousness model.
    return `<details class="ui-disclosure circle-fold" data-circle="${id}"${open ? ' open' : ''}>
        <summary class="circle-head">
            <span class="circle-head-main"><span class="dashboard-card-title circle-head-name" data-i18n-authored>${escapeHtml(circle.name)}</span><span class="circle-head-line"${line ? ' data-i18n-authored' : ''}>${escapeHtml(line)}</span></span>
            <span class="consciousness-place-facts circle-head-count">${escapeHtml(placeCountText(places))}${circle.model ? `${SEP}${modelFactHtml(circle.model)}` : ''}</span>
        </summary>
        <div class="circle-body">${words}${statusLine(ui.status?.[circle.id])}${rowsHtml(places, { circle, statuses })}</div>
    </details>`;
}

/** The last row: places in no circle (only their own notes apply there); open while there is no circle at all, so a
 *  new install shows its places rather than a folded page. */
export function unassignedFoldHtml(places, ui = {}, statuses = {}, { alone = false } = {}) {
    if (!places.length && !alone) return '';
    const open = alone || ui.open === UNASSIGNED;
    return `<details class="ui-disclosure circle-fold" data-circle="${UNASSIGNED}"${open ? ' open' : ''}>
        <summary class="circle-head">
            <span class="circle-head-main"><span class="dashboard-card-title circle-head-name">${tr('circles.none', 'Not in a circle')}</span><span class="circle-head-line">${tr('circles.none.line', 'Only their own notes apply here')}</span></span>
            <span class="consciousness-place-facts circle-head-count">${escapeHtml(placeCountText(places))}</span>
        </summary>
        <div class="circle-body">
            <p class="consciousness-copy">${places.length ? tr('circles.none.note', 'Only its own notes apply in a place here. Open one to choose its circle.')
        : tr('circles.none.empty', 'No place yet. Add one to start; a circle gathers places that share words.')}</p>
            <div class="place-sheet-actions">${actButton('add-place', tr('circles.add_place', 'Add a place'), `data-circle="${UNASSIGNED}"`)}</div>
            ${statusLine(ui.status?.[UNASSIGNED])}${places.length ? rowsHtml(places, { statuses }) : ''}
        </div>
    </details>`;
}

/** The card a New circle opens with: name, words, Save and Cancel. */
export function newCircleCardHtml(ui = {}) {
    const drafts = ui.drafts || {};
    return `<section class="ui-card consciousness-card" aria-label="${escapeHtml(tr('circles.new', 'New circle'))}" data-circle-new>
        <div class="consciousness-card-head"><h3 class="dashboard-card-title">${tr('circles.new', 'New circle')}</h3></div>
        ${circleEditorHtml('new', { name: drafts['new:name'] || '', text: drafts['new:text'] || '', model: drafts['new:model'] || '' },
            { busy: ui.busy, models: ui.models, catalog: ui.catalog, modelsFailed: ui.modelsFailed })}
        ${statusLine(ui.status?.new)}
    </section>`;
}

/** The circles with their places, in the owner's order, then the places in no circle (or in a circle the read lacks). */
export function groupPlaces(circles, places) {
    const known = new Set((circles || []).map((circle) => circle.id));
    const groups = (circles || []).map((circle) => ({ circle, places: (places || []).filter((place) => place.circle?.id === circle.id) }));
    const unassigned = (places || []).filter((place) => !known.has(place.circle?.id));
    return { groups, unassigned };
}

// The window's one catalog read (model_catalog_store.js) as the Model field's suggestions; a read that failed with
// nothing listed earlier rejects, so the field says its suggestions could not be read.
async function readCatalog() {
    await Promise.all([modelCatalog.read(), modelCatalog.readConnections()]);  // the tiers say whether a price is paid
    if (modelCatalog.status().failed && !modelCatalog.catalog()?.items?.length) throw new Error('The model catalog could not be read.');
    return modelCatalog.catalog();
}

/** Mount the page: its shell now, its data when it is shown. */
export function initCircles({ ws, state, showPage, openSettings, read = readPlaces, readStatus = readPlaceConnector,
    openSheet = openPlaceSheet, openConnect = openConnectPlace, askConfirm = openConfirmDialog, readModels = readCatalog,
    writes = { createCircle, updateCircle, deleteCircle }, contributions = getContributions() } = {}) {
    const page = document.createElement('div');
    page.id = 'page-circles';
    page.className = 'page app-page-glass';
    page.innerHTML = `
        ${renderPageHeader({ page: 'circles', named: false, actionsHtml: actButton('new', tr('circles.new', 'New circle')) })}
        <div class="dashboard-shell">
            <div class="dashboard-body scroll-fade-y circles-body" data-circles-body></div>
        </div>
    `;
    document.getElementById('content').appendChild(page);
    const disposeBar = bindPageHeader(page.querySelector('.app-page-header'));
    const body = page.querySelector('[data-circles-body]');
    // While a circle is being made its form is the one place to finish or cancel: New circle gives up its place in the
    // band (every paint says so) and Cancel gives it back, with the focus.
    const newCircle = page.querySelector('[data-circles-act="new"]');
    // The owner's own Ouroboroses: a block of their own above the circles (own_ouroboroses.js); their places are its.
    // Its conversation opens where every place's does, in the place sheet, at its room when it has one: the one its
    // arrivals list, else the one the host names as where this side wrote first (`peerRoom`; a message sent is no arrival).
    const introduced = (placeId) => { own.reveal(placeId); announcePlacesChange({ placeId }); };
    const own = createOwnOuroboroses(body, { places: () => view?.places || [], paint, refresh,
        shown: () => shown(), readRoster: (init) => read(init, { peerHistory: false }),
        openIntro: ({ returnFocus, again }) => openIntroduction({ returnFocus, name: again?.label || '', onChanged: introduced, refresh }),
        openCodeCheck: (place, options) => openCodeCheck(place, { ...options, onChanged: introduced, refresh }),
        openConversation: (place, options) => openSheet(place, { ...options, circles: view?.circles || null,
            openRoomChatId: place.rooms?.[0]?.chatId ?? null,
            openRoom: wroteRoom(place) ? { room_chat_id: wroteRoom(place).roomChatId } : null }),
        // The work a letter started here opens in the room its acceptance record names (its arrival index may list
        // none: a letter is no arrival), read as that work's own rows.
        openWork: (place, options) => openSheet(place, { ...options, circles: view?.circles || null,
            openRoom: { room_chat_id: place.peerWork.roomChatId, work: { ...place.peerWork } } }) });
    // One circle open at a time; the first one opens on the first visit. A circle's words that run past three lines
    // (`long`) and those the owner opened with More (`unfolded`) are kept by its id with the words they were, so every
    // repaint draws them so, and new words (saved here or elsewhere) open folded and are measured again.
    const ui = { open: '', opened: false, editing: '', drafts: {}, creating: false, status: {}, busy: false, models: null, modelsFailed: false,
        long: new Map(), unfolded: new Map() };
    let view = null, readError = '', reading = null, behind = false, away = window.__ouroPeerAway === true;
    let disposeChoosers = () => {}, modelsAsked = false, destroyed = false;
    // The connectors' status (the account's own name for a whole-account place), read once per declared route: each
    // connector's read is {url, data}, data null while it is out. A failed read leaves nothing, so the next refresh asks
    // again; a connector gone or declaring another route forgets its read, and an answer for that read is dropped.
    const statusReads = new Map();
    const statuses = () => Object.fromEntries([...statusReads].filter(([, read]) => read.data).map(([name, read]) => [name, read.data]));
    // A fold inserted open fires its own toggle a moment later: an echo of the paint, never the owner opening it.
    const paintedOpen = new WeakSet();
    const shown = () => !destroyed && !away && !document.hidden && state?.activePage === 'circles';
    const circleById = (id) => (view?.circles || []).find((entry) => entry.id === id) || null;
    const disposeVisit = bindVisitOverlay(document, {
        holdsWork: () => ui.busy || Boolean(telegramSetup) || own.holdsWork() || Object.entries(ui.drafts).some(([key, value]) => {
            const at = key.lastIndexOf(':'), id = key.slice(0, at), field = key.slice(at + 1);
            return field !== 'revision' && value !== (id === 'new' ? '' : circleById(id)?.[field]);
        }),
    });

    function html() {
        const top = readError ? { text: readError, tone: 'error' } : !view ? { text: tr('circles.reading', 'Reading…'), tone: '' } : ui.status.page;
        const moved = migrationProblemLines(view?.migrationProblems || []).map((line) => `<p class="consciousness-foot ui-status" data-tone="warn" role="status">${escapeHtml(line)}</p>`).join('');
        let directory = '';
        if (view) {
            const { groups, unassigned } = groupPlaces(view.circles, view.places);
            const answered = statuses();
            directory = own.html(view.places) + `<section class="ui-card circles-directory" aria-label="${escapeHtml(tr('circles.title', 'Circles'))}">`
                + groups.map(({ circle, places }) => circleFoldHtml(circle, places, ui, answered)).join('')
                + unassignedFoldHtml(circlePlaces(unassigned), ui, answered, { alone: !groups.length }) + '</section>';
        }
        return `<p class="ui-status consciousness-read-status" role="status"${top?.tone ? ` data-tone="${escapeHtml(top.tone)}"` : ''}>${escapeHtml(top?.text || '')}</p>${moved}`
            + (ui.creating ? newCircleCardHtml(ui) : '') + directory;
    }

    // An open circle's words are measured in their own box whenever it is laid out at a new width or size: past three
    // lines they fold on the shared edge (`data-fold-clipped`, ui.css) and More shows; within three, neither. What the
    // measure decides is drawn on the next frame: a door shown inside the observer's delivery grows the page other
    // observers watch (its scroller) within that same delivery, which WebKit reports as a ResizeObserver loop.
    const nextFrame = (draw) => (typeof requestAnimationFrame === 'function' ? requestAnimationFrame(draw) : draw());
    const wordsSizes = typeof ResizeObserver === 'function' ? new ResizeObserver((entries) => entries.forEach(({ target: words }) => {
        if (!words.isConnected || !words.clientHeight) return;
        const style = getComputedStyle(words), id = words.dataset.circleWords, text = circleById(id)?.text;
        const long = words.scrollHeight > parseFloat(style.lineHeight) * parseFloat(style.getPropertyValue('--circle-words-lines')) + 1;
        if (long) ui.long.set(id, text); else ui.long.delete(id);
        nextFrame(() => {
            words.toggleAttribute('data-fold-clipped', long && ui.unfolded.get(id) !== text);
            const more = words.parentElement.querySelector('[data-circles-act="more"]');
            more.hidden = !long;
            more.parentElement.hidden = !long && !more.nextElementSibling;  // the owner's short words have no foot at all
        });
    })) : null;

    // A repaint keeps the reader's place: the scroll, the focused control and a field's selection.
    function paint() {
        const scroll = body.scrollTop;
        const active = document.activeElement;
        const key = body.contains(active) ? focusKeyOf(active) : '';
        const selection = active?.selectionStart == null ? null : [active.selectionStart, active.selectionEnd, active.selectionDirection];
        disposeChoosers();
        newCircle.hidden = ui.creating;
        body.innerHTML = html();
        wordsSizes?.disconnect();
        body.querySelectorAll('[data-circle-words]').forEach((words) => wordsSizes?.observe(words));
        disposeChoosers = bindModelChoosers(body);
        for (const fold of body.querySelectorAll('.circle-fold')) if (fold.hasAttribute('open')) paintedOpen.add(fold);
        body.scrollTop = scroll;
        const node = key ? body.querySelector(key) : null;
        node?.focus({ preventScroll: true });
        if (selection && node?.setSelectionRange) node.setSelectionRange(...selection);
        own.painted();  // the block's results, and focus where its finished sheet or write sends it
    }

    // Settings broadcasts every catalog read, a failed one too: that one leaves the suggestions as they are.
    const onBroadcast = (event) => { if (Array.isArray(event?.detail?.items) && event.detail.read_state !== 'failed') onCatalog(event); };
    function onCatalog(event) {
        if (destroyed) return;
        const data = event.detail;
        ui.models = modelSuggestions(data, { tierPriced: modelCatalog.tierPriced('lead') });
        ui.catalog = data;
        for (const field of body.querySelectorAll('[data-model-chooser]')) updateModelChooser(field, ui.models, catalogPrograms(data));
    }
    // The prices beside the suggestions follow the tier Settings saves and the page's language.
    const resay = () => { if (ui.catalog) onCatalog({ detail: ui.catalog }); };

    // The Model field's suggestions, read once when an editor first shows; the field works without them (any id can be
    // typed), and they reach the open field without a repaint, so the caret stays where it is.
    async function readSuggestions() {
        if (modelsAsked) return;
        modelsAsked = true;
        try {
            onCatalog({ detail: await readModels() });
        } catch {
            if (destroyed) return;
            modelsAsked = false;  // asked again by the next editor
            ui.modelsFailed = true;
            paint();
        }
    }

    // Navigation, a write's follow-up and Letters share the pending read. Only a new invalidation replaces one
    // already started; a consumer awaiting a replaced read follows the current one, never the previously painted list.
    function refresh({ invalidate = false } = {}) {
        if (destroyed) return Promise.resolve(null);
        if (reading && !reading.done && (!invalidate || !reading.started)) return reading.result;
        const previous = reading;
        const ticket = { controller: new AbortController(), started: false, done: false };
        reading = ticket;
        const replaced = new Promise((follow) => { ticket.follow = follow; });
        ticket.result = Promise.race([Promise.resolve().then(() => readView(ticket)), replaced]).finally(() => { ticket.done = true; });
        if (previous && !previous.done) { previous.follow(ticket.result); previous.controller.abort(); }
        return ticket.result;
    }

    async function readView(ticket) {
        if (destroyed) return null;
        ticket.started = true;
        behind = false;
        let data = null, error;
        try {
            data = await read({ signal: ticket.controller.signal });
            if (!Array.isArray(data?.circles) || !Array.isArray(data?.places)) {
                throw new Error(tr('circles.unavailable', 'Circles could not be read.'));
            }
        } catch (cause) { data = null; error = cause; }
        if (destroyed) return null;
        if (reading !== ticket) return reading.result;
        if (behind) return null;
        if (data) {
            view = data;
            // More and Less end with the words they were set on: new or restored words open folded.
            for (const marks of [ui.long, ui.unfolded]) for (const [id, text] of marks) if (circleById(id)?.text !== text) marks.delete(id);
            readError = '';
        } else readError = fmt('Places could not be read: {reason}', { reason: failureText(error) });
        if (view && !ui.opened) { ui.opened = true; ui.open = view.circles[0]?.id || UNASSIGNED; }
        if (shown()) { readStatuses(); paint(); }
        else behind = true;
        return data;
    }

    // Each declared route is asked once, whichever refresh is the newest when it answers: a read still out is not asked
    // again. A shown page repaints with the answer; a hidden one is behind, and reads again when it is shown.
    function readStatuses() {
        const declared = new Map((view?.connectors || []).filter((connector) => connector.source?.url)
            .map((connector) => [connectorKey(connector), connector]));
        for (const [name, read] of statusReads) if (declared.get(name)?.source.url !== read.url) statusReads.delete(name);
        for (const [name, connector] of declared) {
            if (statusReads.has(name)) continue;
            const read = { url: connector.source.url, data: null };
            statusReads.set(name, read);
            readStatus(connector).then((data) => {
                if (statusReads.get(name) !== read) return;  // another route since, or a disposed page
                if (!data || typeof data !== 'object') { statusReads.delete(name); return; }  // asked again, as a failure is
                read.data = data;
                if (shown()) paint(); else behind = true;
            }).catch(() => { if (statusReads.get(name) === read) statusReads.delete(name); });
        }
    }

    // A sheet gives focus back where it was opened; a write repaints this page meanwhile, so its control is named
    // at close: the row (its circle's head when that circle is folded) or the circle's Add a place.
    const current = (selector) => () => {
        const node = body.querySelector(selector);
        return node?.getClientRects().length ? node : node?.closest('.circle-fold')?.querySelector('summary') || null;
    };

    // One draft lives in this page only while its owner is doing Telegram setup elsewhere in the app.
    let telegramSetup = null;
    function addPlace(circle, resumeTelegram = null) {
        const saved = circle ? { id: circle.id, name: circle.name } : null;
        openConnect({ returnFocus: current(`[data-circles-act="add-place"][data-circle="${CSS.escape(saved?.id || UNASSIGNED)}"]`),
            openSettings, circle: saved, resumeTelegram,
            onTelegramSetup: (draft, nextCircle) => {
                const target = nextCircle === undefined ? saved : nextCircle ? { id: nextCircle.id, name: nextCircle.name } : null;
                telegramSetup = { circle: target, draft };
            } });
    }

    // The fields stay open while a write is out: `onConflict` hears the circle as it stands now, the facts a resave uses.
    async function write(key, run, onConflict = null) {
        if (ui.busy) return false;
        ui.busy = true; ui.status = { [key]: { text: tr('circles.saving', 'Saving…'), tone: 'muted' } }; paint();
        try {
            await run();
            return true;
        } catch (error) {
            const conflict = error?.status === 409 && error.body?.code === 'circle_revision_conflict';
            ui.status = { [key]: { text: conflict ? tr('places.conflict', 'Changed elsewhere; your text is kept.') : failureText(error),
                tone: conflict ? 'warn' : 'error' } };
            if (conflict) { onConflict?.(error.body.circle); void refresh({ invalidate: true }); }
            return false;
        } finally {
            ui.busy = false;
            paint();
        }
    }

    // A draft is its name and words with the revision they were written on (`{id}:revision`, set at the first key).
    // After a confirmed write, what it sent is done; words typed since stay, as an edit of `circle` on the revision
    // that write made. True when such words stay.
    function keepNewer(from, circle, sent) {
        let kept = false;
        for (const field of ['name', 'text', 'model']) {
            const draft = ui.drafts[`${from}:${field}`];
            delete ui.drafts[`${from}:${field}`];
            if (draft !== undefined && draft !== sent[field]) { ui.drafts[`${circle.id}:${field}`] = draft; kept = true; }
        }
        delete ui.drafts[`${from}:revision`];
        if (kept) ui.drafts[`${circle.id}:revision`] = circle.revision;
        return kept;
    }

    async function remove(circle, opener) {
        const members = groupPlaces(view.circles, view.places).groups.find((group) => group.circle.id === circle.id)?.places.length || 0;
        const ok = await askConfirm({
            title: fmt('Delete {circle}?', { circle: circle.name }),
            body: fmt(members === 1 ? 'Its {n} place stays connected and keeps its own notes, but loses these words.'
                : 'Its {n} places stay connected and keep their own notes, but lose these words.', { n: members }),
            details: circle.text ? { summary: tr('circles.delete.words', 'Its words'), rows: [{ label: circle.name, value: circle.text }] } : null,
            confirmLabel: tr('circles.delete.confirm', 'Delete'), danger: true,
        });
        if (!ok) { opener?.focus?.(); return; }
        let removed = null;
        const done = await write(circle.id, async () => { removed = await writes.deleteCircle(circle.id, circle.revision); });
        if (!done) return;
        ui.editing = ''; ui.open = UNASSIGNED;
        Object.keys(ui.drafts).filter((key) => key.startsWith(`${circle.id}:`)).forEach((key) => delete ui.drafts[key]);
        ui.status = { page: { text: fmt(removed.detached.length === 1 ? 'Deleted {circle}; its place is in no circle now.'
            : 'Deleted {circle}; its {n} places are in no circle now.', { circle: circle.name, n: removed.detached.length }), tone: 'ok' } };
        await refresh();
    }

    let openRequest = 0;
    const onClick = async (event) => {
        const row = event.target.closest?.('[data-place-open]');
        if (row && body.contains(row)) {
            ++openRequest;
            const place = (view?.places || []).find((entry) => entry.id === row.dataset.placeOpen);
            if (place) openSheet(place, { returnFocus: current(`[data-place-open="${CSS.escape(place.id)}"]`), circles: view.circles,
                connectorStatus: placeConnectorStatus(place, statuses()) });
            return;
        }
        const button = event.target.closest?.('[data-circles-act]');
        if (!button || button.disabled || ui.busy) return;
        ++openRequest;
        const act = button.dataset.circlesAct;
        const circle = circleById(button.dataset.circle);
        if (act === 'new') {
            ui.creating = true; ui.status = {}; ui.modelsFailed = false; paint();
            void readSuggestions();
            body.scrollTop = 0;
            body.querySelector('[data-circles-draft="new:name"]')?.focus();
            return;
        }
        if (act === 'cancel-new') { ui.creating = false; ['name', 'text', 'model'].forEach((field) => delete ui.drafts[`new:${field}`]); ui.status = {}; paint(); newCircle.focus(); return; }
        if (act === 'create') {
            const name = String(ui.drafts['new:name'] || '').trim();
            if (!name) { ui.status = { new: { text: tr('circles.name.first', 'Name the circle first.'), tone: 'muted' } }; paint(); body.querySelector('[data-circles-draft="new:name"]')?.focus(); return; }
            const sent = { name: ui.drafts['new:name'], text: ui.drafts['new:text'], model: ui.drafts['new:model'] };
            let made = null;
            const model = String(sent.model || '').trim();  // a circle made without one sends none
            if (!await write('new', async () => { made = await writes.createCircle({ name, text: String(sent.text || '').trim(), ...(model ? { model } : {}) }); })) return;
            // Made once: words typed after the press open as its edit (the caret where it was), never a second New circle.
            const active = document.activeElement, typing = active?.dataset?.circlesDraft || '';
            const caret = active?.selectionStart == null ? null : [active.selectionStart, active.selectionEnd, active.selectionDirection];
            const kept = keepNewer('new', made, sent);
            ui.creating = false; ui.open = made.id; ui.editing = kept ? made.id : ''; ui.status = {};
            await refresh();
            if (!kept) body.querySelector(`[data-circle="${CSS.escape(made.id)}"] [data-circles-act="add-place"]`)?.focus();
            else if (typing.startsWith('new:')) {
                const field = body.querySelector(`[data-circles-draft="${CSS.escape(`${made.id}:${typing.slice(4)}`)}"]`);
                field?.focus({ preventScroll: true });
                if (caret) field?.setSelectionRange?.(...caret);
            }
            return;
        }
        if (act === 'add-place') { telegramSetup = null; addPlace(circle); return; }
        if (!circle) return;
        if (act === 'more') {  // More: the words whole in place, read from where they start; Less: folded, More back in sight
            const folding = ui.unfolded.get(circle.id) === circle.text;
            if (folding) ui.unfolded.delete(circle.id); else ui.unfolded.set(circle.id, circle.text);
            paint();
            if (folding) body.querySelector(focusKeyOf(button))?.scrollIntoView?.({ block: 'nearest' });
            return;
        }
        if (act === 'edit') {
            ui.open = circle.id; ui.editing = circle.id; ui.status = {}; ui.modelsFailed = false; paint();
            void readSuggestions();
            const field = body.querySelector(`[data-circles-draft="${CSS.escape(circle.id)}:text"]`);
            field?.focus({ preventScroll: true }); field?.setSelectionRange?.(field.value.length, field.value.length);
            return;
        }
        const editAgain = () => body.querySelector(`[data-circle="${CSS.escape(circle.id)}"] [data-circles-act="edit"]`)?.focus();
        const discard = () => { ui.editing = ''; ['name', 'text', 'model', 'revision'].forEach((field) => delete ui.drafts[`${circle.id}:${field}`]); };
        if (act === 'cancel') {
            discard(); ui.status = {}; paint(); editAgain();
            return;
        }
        if (act === 'save') {
            const name = String(ui.drafts[`${circle.id}:name`] ?? circle.name).trim();
            const words = String(ui.drafts[`${circle.id}:text`] ?? circle.text).trim();
            // An emptied Model field clears the circle's model: its places follow the consciousness model again.
            const model = String(ui.drafts[`${circle.id}:model`] ?? circle.model).trim();
            if (!name) { ui.status = { [circle.id]: { text: tr('circles.name.first', 'Name the circle first.'), tone: 'muted' } }; paint(); return; }
            const change = { ...(name !== circle.name ? { name } : {}), ...(words !== circle.text ? { text: words } : {}),
                ...(model !== circle.model ? { model } : {}) };
            if (!Object.keys(change).length) { discard(); ui.status = { [circle.id]: { text: tr('circles.unchanged', 'Nothing to save.'), tone: 'muted' } }; paint(); editAgain(); return; }
            // Sent on the draft's own revision: a newer read never turns another client's edit into ours to overwrite.
            // A conflict re-bases the draft on the circle as it stands, so only a second Save writes over it.
            const sent = { name: ui.drafts[`${circle.id}:name`], text: ui.drafts[`${circle.id}:text`], model: ui.drafts[`${circle.id}:model`] };
            let saved = null;
            if (!await write(circle.id, async () => { saved = await writes.updateCircle(circle.id, change, ui.drafts[`${circle.id}:revision`] ?? circle.revision); },
                (now) => { if (Number.isSafeInteger(now?.revision)) ui.drafts[`${circle.id}:revision`] = now.revision; else delete ui.drafts[`${circle.id}:revision`]; })) return;
            const kept = keepNewer(circle.id, saved, sent);
            if (!kept) ui.editing = '';
            ui.status = { [circle.id]: { text: kept ? tr('circles.saved.newer', 'Saved. Newer edits are still unsaved.') : tr('circles.saved', 'Saved.'), tone: kept ? 'muted' : 'ok' } };
            await refresh();
            if (!kept) editAgain();
            return;
        }
        if (act === 'delete') await remove(circle, button);
    };
    // One circle open at a time: opening a row closes the row that was open (the summary is the control).
    const onToggle = (event) => {
        const fold = event.target.closest?.('.circle-fold');
        if (!fold || !body.contains(fold)) return;
        // Its echo may come after the page chose another circle (a new or deleted one) and before that repaint.
        if (paintedOpen.delete(fold) && fold.open) return;
        if (fold.open) {
            ui.open = fold.dataset.circle;
            for (const other of body.querySelectorAll('.circle-fold[open]')) if (other !== fold) other.open = false;
        } else if (ui.open === fold.dataset.circle) {
            ui.open = '';
            if (ui.editing === fold.dataset.circle) ui.editing = '';
        }
    };
    const onInput = (event) => {
        const field = event.target.closest?.('[data-circles-draft]');
        if (!field) return;
        const key = field.dataset.circlesDraft, id = key.slice(0, key.lastIndexOf(':'));
        // The first key fixes the revision the draft is written on; later reads repaint around it.
        if (!(`${id}:revision` in ui.drafts) && circleById(id)) ui.drafts[`${id}:revision`] = circleById(id).revision;
        ui.drafts[key] = field.value;
    };
    let shownSeq = 0;
    const onShown = async (event) => {
        const visit = ++shownSeq;
        if (event?.detail?.page !== 'circles') return;
        const setup = telegramSetup;
        statusReads.delete('telegram-bot:owner_bot');
        await refresh({ invalidate: true });
        if (!setup || !shown() || visit !== shownSeq || telegramSetup !== setup) return;
        telegramSetup = null;
        // Keep the original ID if the latest read cannot confirm it; the server rejects a vanished circle.
        addPlace((setup.circle && circleById(setup.circle.id)) || setup.circle, setup.draft);
    };
    const onChanged = (event) => {
        const place = event?.detail?.place;
        // Allow can refresh the status before group intake is ready. Refresh this one route when the new place lands.
        if (event?.detail?.telegramGroupFeed || (place && isOwnerBotPair(place)
            && !view?.places?.some((entry) => entry.id === place.id))) statusReads.delete('telegram-bot:owner_bot');
        behind = true;
        if (shown()) void refresh({ invalidate: true });
    };
    const onVisibility = () => {
        if (!shown()) { ++shownSeq; behind = true; }
        else if (behind) void refresh({ invalidate: true });
    };
    const onPeerVisibility = ({ detail }) => {
        if (typeof detail?.away !== 'boolean') return;
        away = detail.away;
        if (away || detail.main !== true) onVisibility();  // the primary returns in place; guest Main is leaving Circles
    };
    // Another surface asks for this page ({}), or one circle ({circle}) in its edit state ({edit}): the place sheet's
    // "Edit in circle ›". That circle opens (the open one closes) and the page scrolls to it. A face beside Main without
    // an address asks for its Ouroboros ({place}): its row opens with its conversation (peer_faces.js).
    const onOpen = async (event) => {
        const { circle = '', edit = false, place = '', choiceCurrent = () => true } = event?.detail || {};
        const request = ++openRequest, from = shownSeq;
        let visit = from;
        const latest = () => !destroyed && request === openRequest && choiceCurrent();
        if (!await showPage?.('circles', { current: () => latest() && from === shownSeq, enter: () => { visit = shownSeq; } })) return;
        const current = () => latest() && shown() && visit === shownSeq;
        if (!current()) return;
        if (place) { await own.talk(place, (fresh) => current() && !behind && reading?.done && fresh === view); return; }
        if (!circle) return;
        ui.open = circle; ui.opened = true;
        if (edit) { ui.editing = circle; void readSuggestions(); }
        const land = () => {
            const fold = body.querySelector(`[data-circle="${CSS.escape(circle)}"]`);
            if (!fold) return false;
            fold.scrollIntoView({ block: 'start' });
            if (edit) fold.querySelector('[data-circles-draft$=":text"]')?.focus({ preventScroll: true });
            return true;
        };
        paint();
        if (!land()) { await refresh(); if (current()) land(); }
    };
    const offLifecycle = contributions.onLifecycle(onChanged);
    const offPlaceChange = contributions.onPlaceChange?.(onChanged);  // the host's place notice (a linked channel's change)
    // The same notice names its place, and ends that place's Reconnect check even when its channel stayed as it was: a check still
    // Checking… is over there (the read the notice asks for paints the channel without it); other places' checks go on.
    const offPlaceNotice = ws?.on?.('extension_lifecycle', (frame) => { if (isPlaceChange(frame)) own.settleChecks(frame.data?.place_id); });
    const offReconnect = ws?.on?.('open', (event) => {
        // A place notice can be lost while no socket listens: while it was down, and before its first open, which comes after
        // the first page has begun reading the places.
        if (event?.previouslyConnected === true || reading) onChanged();
    });
    page.addEventListener('click', onClick);
    body.addEventListener('toggle', onToggle, true);
    body.addEventListener('input', onInput);
    window.addEventListener('ouro:page-shown', onShown);
    window.addEventListener(PLACES_CHANGED_EVENT, onChanged);
    window.addEventListener('ouro:open-circles', onOpen);
    window.addEventListener(PEER_VISIBILITY_EVENT, onPeerVisibility);
    document.addEventListener('visibilitychange', onVisibility);
    document.addEventListener('settings-model-catalog:updated', onBroadcast);
    const offTiers = modelCatalog.subscribe(resay);
    window.addEventListener('ouro:language-changed', resay);
    paint();
    if (shown()) void refresh();
    return {
        page,
        refresh,
        destroy() {
            destroyed = true;
            if (reading && !reading.done) { reading.follow(null); reading.controller.abort(); }
            disposeVisit();
            wordsSizes?.disconnect();
            disposeChoosers();
            own.dispose();
            statusReads.clear();  // a late status answer finds no read of this page
            offLifecycle();
            offPlaceChange?.();
            offPlaceNotice?.();
            offReconnect?.();
            disposeBar();
            page.removeEventListener('click', onClick);
            body.removeEventListener('toggle', onToggle, true);
            body.removeEventListener('input', onInput);
            window.removeEventListener('ouro:page-shown', onShown);
            window.removeEventListener(PLACES_CHANGED_EVENT, onChanged);
            window.removeEventListener('ouro:open-circles', onOpen);
            window.removeEventListener(PEER_VISIBILITY_EVENT, onPeerVisibility);
            document.removeEventListener('visibilitychange', onVisibility);
            document.removeEventListener('settings-model-catalog:updated', onBroadcast);
            offTiers();
            window.removeEventListener('ouro:language-changed', resay);
        },
    };
}

function focusKeyOf(node) {
    const draft = node.closest?.('[data-circles-draft]');
    if (draft) return `[data-circles-draft="${CSS.escape(draft.dataset.circlesDraft)}"]`;
    const act = node.closest?.('[data-circles-act]');
    if (act) return `[data-circles-act="${act.dataset.circlesAct}"]${act.dataset.circle ? `[data-circle="${CSS.escape(act.dataset.circle)}"]` : ''}`;
    const row = node.closest?.('[data-place-open]');
    if (row) return `[data-place-open="${CSS.escape(row.dataset.placeOpen)}"]`;
    const head = node.closest?.('.circle-fold > summary');
    return head ? `[data-circle="${CSS.escape(head.parentElement.dataset.circle)}"] > summary` : ownFocusKey(node);
}
