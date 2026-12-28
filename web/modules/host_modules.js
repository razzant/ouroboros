// Skills' trusted page code (docs/CREATING_SKILLS.md "Page modules", CLIENT_CONTRACT §11): every live contribution
// with `render.kind: "host"` is imported from its revision URL and mounted with one small, versioned context, never
// the composer or the feed (placements are the way into those). A module that fails to load, throws, rejects or does
// not start within the host's module bound is off for this page: its providers are unregistered, one ordinary notice
// names it once, and it stays off until the page reloads or the skill's revision changes. A module is disposed when
// its skill leaves or changes revision, on this page's Panic and when the page goes away.
//
// Recovery never depends on the modules: each start is written to the start ledger (holds.js) before the import,
// and a module whose last start with this revision did not settle is not imported again by itself. One ordinary
// notice names the newly held modules with "Start it"; a new revision of the skill starts as usual. What stands is a
// case (`pageModuleCases`): one per contribution and revision, said in its place (Settings' card and Extensions row,
// the card that starts Extensions › Skills) with its own action, until the fact changes.
import { getHolds, HELD_LINES, LOOKS_KEY, START_SETTLE_MS } from './holds.js';
import { fmt, tr } from './i18n.js';
import { showToast } from './toast.js';
import { boundedText } from './utils.js';
import { WIDGET_REQUEST_TIMEOUT_MS } from './widget_job.js';

export const HOST_MODULE_API = 1;
export { LOOKS_KEY };
const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '::1', '[::1]']);

/** Where the page runs, as a module may need it: a secure context, and this computer (a loopback host). */
export function originFacts(win = globalThis.window) {
    const host = String(win?.location?.hostname || '').toLowerCase();
    return { secure: win?.isSecureContext === true, loopback: LOOPBACK_HOSTS.has(host) || host.endsWith('.localhost') };
}

/** A page module's key in the start ledger; its revision is the ledger's `rev`. */
export const moduleHoldKey = (item) => `module:${item.key}`;

/** A module as the owner reads it: its skill, with the module's own label when that differs. */
function moduleName(item) {
    const skill = item.skill_label || item.skill;
    return item.label && item.label !== skill ? `${item.label} (${skill})` : skill;
}

/**
 * The standing cases of `pageModuleFacts()`, the one list every place that says them reads: one per contribution key
 * and revision, a fault first, each with its words and its action. A held module is started in place while the page's
 * runtime lives (`start`); a fault, or a hold after Panic, opens its skill (`open`).
 */
export function pageModuleCases(facts = {}) {
    const seen = new Set();
    const cases = [];
    const add = (item, kind) => {
        const id = `${item.key}@${item.revision}`;
        if (seen.has(id)) return;
        seen.add(id);
        const name = moduleName(item);
        const start = kind === 'held' && !facts.stopped;
        cases.push({ id, kind, key: item.key, revision: item.revision, skill: item.skill, action: start ? 'start' : 'open',
            label: start ? tr('holds.start_it', 'Start it') : fmt('Open'),
            text: kind === 'fault' ? fmt('{name} stopped working', { name }) : fmt('{name} did not start', { name }),
            note: kind === 'fault' ? boundedText(String(item.reason || 'unknown error'), 240)
                : facts.stopped ? fmt('Reload this page to restore it.') : fmt(HELD_LINES[item.reason] || 'Held back in this window.') });
    };
    (facts.faults || []).filter((fault) => fault.current !== false).forEach((fault) => add(fault, 'fault'));
    (facts.held || []).forEach((item) => add(item, 'held'));
    return cases;
}

/**
 * The page-module runtime over a contributions store (contributions.js). `draft` is the visible room's draft port,
 * `notice(text, tone, options)` a toast, `holds` the start ledger; `importModule`, `mountTimeoutMs` and
 * `settleMs` are seams for tests.
 */
export function createHostModules({ store, draft = null, ws = null, win = globalThis.window, doc = globalThis.document,
    importModule = (url) => import(url), notice = (text, tone, options) => showToast(text, tone, options),
    holds = getHolds(), mountTimeoutMs = WIDGET_REQUEST_TIMEOUT_MS, settleMs = START_SETTLE_MS } = {}) {
    const mounts = new Map();  // contribution key -> { item, controller, status, stage, handle, looks, settle }
    const providers = new Map();  // contribution key -> { entry, record }
    const providerListeners = new Set();
    const factListeners = new Set();
    const disposers = [];
    const announced = new Set();  // `key@revision` of held modules a notice already named
    // early_looks.js puts the last page's looks back as `link[data-look]`, until their modules ask for them, and takes
    // `blocking` off once the sheet and its imports loaded.
    const came = (link) => !link.hasAttribute('blocking');
    let leaving = false;  // the page is going away: nobody sees what a repaint would draw
    const heldToasts = new Set();  // held notices still offering Start it: this page's Panic withdraws the offer
    // The held notices still on the page: one that left (its time ran out, closed or pressed) is let go.
    const shownHeldToasts = () => {
        for (const toast of heldToasts) if (toast.isConnected === false) heldToasts.delete(toast);
        return heldToasts;
    };
    let mode = 'idle';  // idle → running → stopped (Panic, unload, destroy)
    let toldFacts = '';  // the facts listeners last heard, so a store change that moved none tells nobody

    const live = (rec) => mounts.get(rec.item.key) === rec && (rec.status === 'mounting' || rec.status === 'mounted');

    function notifyProviders() {
        for (const listener of [...providerListeners]) {
            try { listener(); } catch (error) { console.error('provider listener failed', error); }
        }
    }

    function notifyFacts() {
        const facts = JSON.stringify(pageModuleFacts());
        if (facts === toldFacts) return;
        toldFacts = facts;
        for (const listener of [...factListeners]) {
            try { listener(); } catch (error) { console.error('page-module fact listener failed', error); }
        }
    }

    /** The colours moved: charts, diagrams and app cards on screen read them again (theme.js). */
    const repainted = () => { if (!leaving) win?.ouroTheme?.repainted?.(); };

    /** Take the early looks `unwanted(key)` names off the page: no module of this page took them over. */
    function dropEarlyLooks(unwanted) {
        for (const link of doc?.querySelectorAll?.('link[data-look]') || []) {
            if (!unwanted(link.dataset.look)) continue;
            link.remove();
            if (came(link)) repainted();
        }
    }

    /** Only at ordinary pagehide, which settles the ledger. No session space taken from edits or a profile change. */
    function keepLooks() {
        try {
            if (!win.ouroHoldsStore || win.ouroHoldsStore !== win.localStorage || ws?.foreignProfile?.()) return;
            const looks = [];
            const started = [...mounts.values()].filter((rec) => rec.status === 'mounted');
            for (const link of doc.querySelectorAll('link')) {
                const item = started.find((rec) => rec.looks.get(link))?.item;
                if (item) looks.push({ key: moduleHoldKey(item), rev: item.revision, href: link.href });
            }
            if (looks.length) win.sessionStorage.setItem(LOOKS_KEY, JSON.stringify(looks));
        } catch { /* storage blocked or full: the next page opens in the shipped colours */ }
    }

    function letGo(handle) {
        try {
            const result = handle?.dispose?.();
            if (typeof result?.then === 'function') result.then(null, (error) => console.warn('page module dispose failed', error));
        } catch (error) { console.warn('page module dispose failed', error); }
    }

    function retire(rec) {
        if (mounts.get(rec.item.key) === rec) mounts.delete(rec.item.key);
        const handle = rec.handle;
        rec.status = 'retired';
        rec.handle = null;
        rec.controller.abort();
        rec.settle();  // this page outlived the start: it is not a hold
        let dropped = false;
        for (const [key, provider] of providers) {
            if (provider.record === rec) { providers.delete(key); dropped = true; }
        }
        if (dropped) notifyProviders();
        if (handle) letGo(handle);
    }

    function fail(rec, error) {
        if (!live(rec)) return;  // retired while starting: its end is not a fault
        retire(rec);
        const { item } = rec;
        const reason = String(error?.message || error || 'unknown error');
        store.markFault(item, reason);
        notifyFacts();
        notice(fmt('{name} stopped working: {reason}. It stays off until you reload or update the skill.',
            { name: moduleName(item), reason }), 'warn');
    }

    function registerProvider(rec, kind, impl) {
        const { item } = rec;
        if (item.provides !== kind || item.runtime !== 'client') {
            throw new Error(`${item.key} declares no client ${String(kind)} provider to register`);
        }
        if (!impl || typeof impl !== 'object') throw new TypeError('providers.register(kind, impl) needs the provider object');
        if (!live(rec)) return () => {};
        const entry = Object.freeze({ key: item.key, skill: item.skill, skill_label: item.skill_label, label: item.label,
            kind, destination: item.destination || '', languages: item.languages || [], impl });
        providers.set(item.key, { entry, record: rec });
        notifyProviders();
        return () => {
            if (providers.get(item.key)?.entry !== entry) return;
            providers.delete(item.key);
            notifyProviders();
        };
    }

    // Exactly these facts and capabilities; one a future version adds is absent here, never a silent stub.
    function contextFor(rec) {
        const { item, controller } = rec;
        const root = doc?.documentElement;
        return Object.freeze({
            api: HOST_MODULE_API,
            skill: item.skill,
            key: item.key,
            signal: controller.signal,
            providers: Object.freeze({ register: (kind, impl) => registerProvider(rec, kind, impl) }),
            notice(text) {
                if (live(rec)) notice(fmt('{name}: {text}', { name: item.skill_label || item.skill, text: boundedText(String(text ?? ''), 300) }), 'info');
            },
            draft: Object.freeze({ insert: (text) => live(rec) && Boolean(draft?.insert(String(text ?? ''))) }),
            // The skill's own stylesheet, named beside the module as an import is: on the page with it, gone with it.
            style(path) {
                const module = new URL(item.render.url, win.location.href).href, href = new URL(String(path), module).href;
                const folder = module.match(/^.*?\/ui\/[^/]+\/ui\//)?.[0];  // this revision's own: …/<skill>/ui/<revision>/ui/
                if (!folder || !href.startsWith(folder)) throw new Error(`${path} is not a file of this skill's ui folder`);
                // On the page since before the first paint (its own load told the charts), or added now. One that has not
                // come is not waited for: the new link stands before it, so a late sheet moves no cascade. Only the early
                // looks behind this start's own sheets count: a module's sheets stand in the order it asks for them.
                const links = [...(doc.querySelectorAll?.('link') || [])];
                const early = links.slice(links.findLastIndex((node) => rec.looks.has(node)) + 1)
                    .filter((node) => node.dataset.look === moduleHoldKey(item));
                const place = early.find((node) => node.href === href);
                const taken = Boolean(place && came(place) && live(rec));
                const link = taken ? place : Object.assign(doc.createElement('link'), { rel: 'stylesheet', href });
                if (taken) delete link.dataset.look;
                if (rec.status === 'mounting') rec.looks.set(link, taken);
                return new Promise((resolve, reject) => {
                    let applied = taken;
                    const end = (why) => {  // whatever ends it, no start waits for it
                        link.remove();
                        rec.looks.delete(link);
                        if (applied) repainted();
                        reject(new Error(why));
                    };
                    if (!live(rec)) { end('the module was let go'); return; }
                    controller.signal.addEventListener('abort', () => end('the module was let go'), { once: true });
                    if (taken) { resolve(); return; }
                    link.onload = () => {
                        applied = true;
                        if (rec.looks.has(link)) rec.looks.set(link, true);
                        repainted();
                        resolve();
                    };
                    link.onerror = () => end(`${path} did not load`);
                    const next = place || early[0];
                    if (next) next.before(link); else doc.head.append(link);
                });
            },
            theme: Object.freeze({
                get dark() { return root?.dataset?.theme !== 'light'; },
                get reducedMotion() {
                    try { return Boolean(win?.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches); } catch { return false; }
                },
            }),
            origin: Object.freeze(originFacts(win)),
        });
    }

    function mount(item) {
        // The ledger entry stands before the module's first byte runs and goes a second after its start settled.
        const rec = { item, controller: new AbortController(), status: 'mounting', stage: 'import', handle: null,
            looks: new Map(),  // the stylesheets its start asked for -> whether each came: the next page paints with those
            settle: holds.starting(moduleHoldKey(item), item.revision) };
        mounts.set(item.key, rec);
        let timer = 0;
        const starting = Promise.resolve().then(async () => {
            const module = await importModule(item.render.url);
            rec.stage = 'mount';
            if (typeof module?.mount !== 'function') throw new Error('the module exports no mount(ctx)');
            return module.mount(contextFor(rec));
        });
        const bound = new Promise((_resolve, reject) => {
            timer = setTimeout(() => reject(new Error(tr('host_modules.timeout', 'it did not start in time'))), mountTimeoutMs);
        });
        return Promise.race([starting, bound]).then((handle) => {
            if (live(rec)) { rec.status = 'mounted'; rec.handle = handle || null; }
            else letGo(handle);  // retired while starting: let its late handle go at once
        }, async (error) => {
            starting.then(letGo, () => {});  // a start that outlives the bound is let go when it lands
            // A revision replaced since the read answers 404: read again, and the next revision mounts instead.
            if (rec.stage === 'import' && live(rec)) await store.refresh();
            fail(rec, error);
        }).finally(() => {
            clearTimeout(timer);
            dropEarlyLooks((key) => key === moduleHoldKey(item));  // its start is over: what it did not ask for is not its look
            setTimeout(rec.settle, settleMs);
        });
    }

    // One notice per reason for the modules this page holds back, each named once per revision.
    function announce(held) {
        const unnamed = held.filter((item) => !announced.has(`${item.key}@${item.revision}`));
        unnamed.forEach((item) => announced.add(`${item.key}@${item.revision}`));
        for (const reason of ['start', 'all']) {
            const group = unnamed.filter((item) => holds.reason(moduleHoldKey(item), item.revision) === reason);
            if (!group.length) continue;
            const labels = [...new Set(group.map((item) => item.skill_label || item.skill))];
            const names = labels.join(', ');
            const text = reason === 'all' ? fmt('{names} did not start: this page was opened with everything held.', { names })
                : labels.length > 1 ? fmt('{names} did not start: the page stopped while they were starting last time.', { names })
                    : fmt('{names} did not start: the page stopped while it was starting last time.', { names });
            const toast = notice(text, 'warn', { action: { label: tr('holds.start_it', 'Start it'), run() {
                group.forEach((item) => startHeldModule(item.key, item.revision));
            } } });
            if (toast?.dispose) shownHeldToasts().add(toast);
        }
    }

    // Starts the held module `key` while it is held now: a `revision` the store has since replaced, or a module already
    // started from another place (its start in flight keeps its ledger entry), starts nothing (a stale button).
    function startHeldModule(key, revision = undefined) {
        const item = store.byKey(key);
        if (!item || mode !== 'running' || (revision !== undefined && item.revision !== revision)
            || !holds.reason(moduleHoldKey(item), item.revision)) return false;
        holds.release(moduleHoldKey(item));
        sync();
        return true;
    }

    function pageModuleFacts() {
        const entries = store.hostEntries();
        const faults = store.faults().filter((fault) => fault.current);
        const held = entries.filter((item) => holds.reason(moduleHoldKey(item), item.revision))
            .map((item) => ({ key: item.key, skill: item.skill, skill_label: item.skill_label, label: item.label,
                revision: item.revision, reason: holds.reason(moduleHoldKey(item), item.revision) }));
        return { faults, held, stopped: mode === 'stopped' };
    }

    // Follows the store: while running it mounts, retires and names; stopped or not, it tells the facts that moved.
    function sync() {
        if (mode !== 'running') { notifyFacts(); return; }
        const wanted = new Map(store.hostEntries().map((item) => [item.key, item]));
        for (const rec of [...mounts.values()]) {
            const item = wanted.get(rec.item.key);
            if (!item || item.revision !== rec.item.revision || item.render.url !== rec.item.render.url) retire(rec);
        }
        const fresh = [...wanted.values()].filter((item) => !mounts.has(item.key) && !store.fault(item.key));
        const held = fresh.filter((item) => holds.reason(moduleHoldKey(item), item.revision));
        fresh.filter((item) => !held.includes(item)).forEach(mount);
        const { loaded, error } = store.status();
        if (loaded || error) {
            const starting = new Set([...mounts.values()].map((rec) => moduleHoldKey(rec.item)));
            dropEarlyLooks((key) => !starting.has(key));
        }
        announce(held);
        notifyFacts();
    }

    /** Panic, unload or teardown: every module is disposed and none mounts again in this page. */
    function stop() {
        if (mode === 'stopped') return;
        mode = 'stopped';
        for (const rec of [...mounts.values()]) retire(rec);
        dropEarlyLooks(() => true);
        for (const toast of shownHeldToasts()) toast.dispose?.();
        heldToasts.clear();
        notifyFacts();
    }

    function onPageHide(event) {
        if (event?.persisted) return;
        if (mode === 'running' && mounts.size) keepLooks();
        leaving = true;
        stop();
    }

    function onPageShow(event) {
        if (!event.persisted) return;
        // Back to an editable page without running early_looks.js. Discard the outgoing page's handoff.
        try { win.sessionStorage.removeItem(LOOKS_KEY); } catch { /* blocked */ }
    }

    const api = {
        /** Follow the store: mount every live module the ledger does not hold. */
        start() {
            if (mode !== 'idle') return api;
            mode = 'running';
            disposers.push(store.onChange(sync));
            win?.addEventListener?.('ouro:panic', stop);
            win?.addEventListener?.('pagehide', onPageHide);
            win?.addEventListener?.('pageshow', onPageShow);
            disposers.push(() => {
                win?.removeEventListener?.('ouro:panic', stop);
                win?.removeEventListener?.('pagehide', onPageHide);
                win?.removeEventListener?.('pageshow', onPageShow);
            });
            sync();
            return api;
        },
        /** `idle`, `running` or `stopped`. */
        mode: () => mode,
        /** Keys of the modules mounted now. */
        mounted: () => [...mounts.values()].filter((rec) => rec.status === 'mounted').map((rec) => rec.item.key),
        /** Page-local faults and holds; `pageModuleCases` says them as the owner's cases. */
        pageModuleFacts,
        /** One owner path for the held-module recovery offered by the notice, Settings and Skills. */
        startHeldModule,
        /** Providers page modules registered (`ctx.providers.register`), of one kind (`stt`, `tts`). */
        clientProviders: (kind) => [...providers.values()].map(({ entry }) => entry).filter((entry) => entry.kind === kind),
        onProvidersChange(listener) {
            providerListeners.add(listener);
            return () => providerListeners.delete(listener);
        },
        onFactsChange(listener) {
            factListeners.add(listener);
            return () => factListeners.delete(listener);
        },
        stop,
        destroy() {
            stop();
            for (const dispose of disposers.splice(0)) dispose();
            providerListeners.clear();
            factListeners.clear();
        },
    };
    return api;
}

let shared = null;

/** Start the page's one runtime (app.js, once); later calls return it. */
export function startHostModules(options) {
    if (!shared) shared = createHostModules(options).start();
    return shared;
}

/** The page's runtime, or null before app.js started it. */
export const getHostModules = () => shared;
