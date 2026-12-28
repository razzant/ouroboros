/* The stylesheets skills' page modules had on this window's last page (`ctx.style`, web/modules/host_modules.js), back
   before the first paint: the modules themselves start only once the app has read the live contributions, and until
   then a reload would show the shipped colours. A classic script after the core's stylesheets, so a look still comes
   last in the cascade, as it does when its module adds it.

   The outgoing page leaves one record in session storage. Spend it even on a recovery load, before the start ledger
   (web/modules/holds.js) needs room for its probe or a card needs room for an edit. A look that stops the page is
   never repeated by itself. The server answers 404 for a skill that is off or has another revision.

   The page waits for a sheet a second at most: one that has not loaded by then leaves, and its module asks for it as
   usual. Taking only `blocking` off would not do: WebKit runs no inline script behind a pending sheet, and the
   index's import map is one, so the page would have no body until the sheet answered. The host takes over each sheet
   that came and its module asks for, and removes the rest. */
(() => {
    'use strict';
    const LEDGER = 'ouroboros.holds';
    const LOOKS = 'ouroboros.looks';
    const WAIT_MS = 1000;
    const writable = (name) => {
        try {
            const store = window[name];
            store.setItem(`${LEDGER}.probe`, '1');
            store.removeItem(`${LEDGER}.probe`);
            return store;
        } catch { return null; }  // blocked or full
    };
    let looks;
    try {
        const own = window.sessionStorage;
        looks = own.getItem(LOOKS);
        own.removeItem(LOOKS);
    } catch { looks = null; }
    window.ouroHoldsStore = writable('localStorage') || writable('sessionStorage');
    if (!looks || !window.ouroHoldsStore || new URL(location.href).searchParams.get('hold') === 'all') return;
    try {
        const held = JSON.parse(window.ouroHoldsStore.getItem(LEDGER) || 'null')?.entries || {};
        for (const { key, rev, href } of JSON.parse(looks)) {
            const entry = held[key];
            if (entry?.reason === 'owner' || (entry?.reason === 'start' && String(entry.rev ?? '') === String(rev ?? ''))) continue;
            // Only a file of the ui folder of that very skill (`module:<skill>:<id>`) and revision, on this address.
            const [skill, revision] = [key.split(':')[1], rev].map(encodeURIComponent);
            const url = new URL(href, location.href).href;
            if (!url.startsWith(`${location.origin}/api/extensions/${skill}/ui/${revision}/ui/`)) continue;
            const link = Object.assign(document.createElement('link'), { rel: 'stylesheet', href: url });
            link.setAttribute('blocking', 'render');
            link.dataset.look = key;
            // It came, its imports too: `blocking` leaves with the wait, which is how the host knows. Where `blocking`
            // is unknown a chart may be drawn first: it hears the repaint like any other.
            link.addEventListener('load', () => { link.removeAttribute('blocking'); window.ouroTheme.repainted(); });
            // Late or refused: a link that loads nothing keeps its place in the cascade for the one its module brings.
            const leave = () => {
                if (!link.hasAttribute('blocking')) return;
                const place = link.cloneNode();
                place.removeAttribute('rel');
                link.replaceWith(place);
            };
            link.addEventListener('error', leave);
            document.head.append(link);
            setTimeout(leave, WAIT_MS);
        }
    } catch { /* storage blocked, or a record nobody can read: each module brings its look when it starts */ }
})();
