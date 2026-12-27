/* The stylesheets skills' page modules had on the page last time (`ctx.style`, web/modules/host_modules.js), back
   before the first paint: the modules themselves start only once the app has read the live contributions, and until
   then a reload would show the shipped colours. A classic script after the core's stylesheets, so a look still comes
   last in the cascade, as it does when its module adds it.

   The start ledger (web/modules/holds.js) keeps the record beside its holds, and this script obeys it: `?hold=all`
   and a held module put nothing here. A record is spent before its sheet goes on the page and written again only
   when the page outlived the module's start, so a look that stops the page is not repeated by itself. The server
   answers 404 for a skill that is off or has another revision. The host adopts each sheet its module asks for and
   removes the rest. */
(() => {
    'use strict';
    const LEDGER = 'ouroboros.holds';
    const SHEET = /\/api\/extensions\/[^/]+\/ui\/[^/]+\/ui\//;
    try {
        if (new URL(location.href).searchParams.get('hold') === 'all') return;
        const ledger = JSON.parse(localStorage.getItem(LEDGER) || 'null');
        const looks = Object.entries(ledger?.looks || {}).filter(([key]) => !ledger.entries?.[key]);
        if (!looks.length) return;
        for (const [key] of looks) delete ledger.looks[key];
        localStorage.setItem(LEDGER, JSON.stringify(ledger));  // refused: this throws and nothing goes on the page
        // In the order they stood on that page, whichever start settled first: two looks may set the same colour.
        const sheets = looks.flatMap(([key, own]) => own.map(({ href, place }) => ({ key, href, place })))
            .sort((a, b) => a.place - b.place);
        for (const { key, href } of sheets) {
            const url = new URL(href, location.href);
            if (url.origin !== location.origin || !SHEET.test(url.pathname)) continue;
            const link = Object.assign(document.createElement('link'), { rel: 'stylesheet', href: url.href });
            link.setAttribute('blocking', 'render');
            link.dataset.look = key;
            // Where `blocking` is unknown a chart may be drawn first: it hears the repaint like any other.
            link.addEventListener('load', () => window.ouroTheme.repainted());
            link.addEventListener('error', () => link.remove());
            document.head.append(link);
        }
    } catch { /* storage blocked, or a record nobody can read: each module brings its look when it starts */ }
})();
