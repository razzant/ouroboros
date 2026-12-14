let next = new URLSearchParams(location.search).get('next') || '/';

// Same one-use, same-tab navigation mark as the builtin form. It never carries a home address or a credential.
const key = 'ouroboros.peer-sign-in';
let link = '', guest = false, handoff, record, wanted;
try {
    const candidate = new URL(next, location.origin);
    if (candidate.origin === location.origin) wanted = candidate;
    link = wanted?.searchParams.get('_ouro_visit');
    guest = wanted?.searchParams.get('_ouro_guest') === '1';
    handoff = JSON.parse(sessionStorage.getItem(key));
    if (!link) record = JSON.parse(sessionStorage.getItem('ouroboros.peer-visit'));
} catch {}
// An ordinary reloaded entry can reach login with an already-clean URL. The tab record alone is not evidence.
const state = history.state;
const fromEntry = wanted && !link && Boolean(state?.ouroPeerArrival) && state.ouroPeerArrival === record?.link;
if (fromEntry) {
    link = record.link;
    guest = record.guest === true;
    wanted.searchParams.set('_ouro_visit', link);
    if (guest) wanted.searchParams.set('_ouro_guest', '1');
    if (!wanted.hash) wanted.hash = location.hash;
    wanted.searchParams.delete('_ouro_refresh');
    wanted.searchParams.delete('_ouro_reason');
    next = wanted.pathname + wanted.search + wanted.hash;
}
document.querySelector('#next').value = next;
const recovery = document.querySelector('#recovery');
recovery.href = '/auth/login?builtin=1&next=' + encodeURIComponent(next);
const resumed = handoff?.link === link && handoff.next === next && handoff.signedIn !== true
    && Number.isSafeInteger(handoff.back) && handoff.back >= 0;
const index = window.navigation?.currentEntry?.index;
const depth = Number.isSafeInteger(state?.ouroLayers) && state.ouroLayers > 0 ? state.ouroLayers : 0;
const entryBack = Number.isSafeInteger(state?.ouroPeerBack) && state.ouroPeerBack > 0 ? state.ouroPeerBack + depth : 0;
const back = fromEntry ? (entryBack < history.length && (!Number.isInteger(index) || index + 1 === entryBack) ? entryBack : 0)
    : resumed ? handoff.back : (!document.referrer && history.length > 1 && (index ?? 0) === 0 ? 1 : 0);
const replaces = Boolean(link && (guest || fromEntry || resumed || !document.referrer.startsWith(location.origin + '/')));
const mark = (value) => { try { sessionStorage.setItem(key, JSON.stringify(value)); } catch {} };
if (replaces) recovery.addEventListener('click', event => {
    if (event.defaultPrevented || event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    mark({link, next, back});
    location.replace(recovery.href);
});

let away = guest && window.__ouroPeerAway === true, destination = null;
const arrive = () => {
    if (away || !destination) return;
    const target = destination;
    mark({link, next: target.pathname + target.search + target.hash, back, signedIn: true});
    location.replace(target.href);
};
if (link && guest) {
    window.addEventListener('pagehide', () => { destination = null; }, {once: true});
    window.addEventListener('ouro-peer-visibility', ({detail}) => {
        if (typeof detail?.away !== 'boolean' || detail.away === away) return;
        away = detail.away;
        arrive();
    });
}

document.querySelector('#login').addEventListener('submit', async event => {
    event.preventDefault();
    const button = event.currentTarget.querySelector('button');
    if (button.disabled) return;
    let signedIn = false;
    button.disabled = true;
    try {
        const response = await fetch('/auth/login', {
            method: 'POST', mode: 'same-origin', redirect: 'error', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({password: document.querySelector('#password').value, next}),
        });
        const receipt = await response.json();
        if (!response.ok || receipt.ok !== true) {
            document.querySelector('#error').textContent = receipt.error || `Sign-in returned HTTP ${response.status}`;
            return;
        }
        // Use only the core's sanitized destination. Do not keep successful credentials while a native guest is hidden.
        if (typeof receipt.next !== 'string') throw new Error('Sign-in did not return a destination.');
        const target = new URL(receipt.next, location.origin);
        if (target.origin !== location.origin) throw new Error('Sign-in did not return a destination on this site.');
        if (replaces) {
            document.querySelector('#password').value = '';
            destination = target;
            arrive();
            signedIn = true;
        } else {
            location.assign(receipt.next);
        }
    } catch (error) { document.querySelector('#error').textContent = error.message; }
    finally { if (!signedIn) button.disabled = false; }
});
