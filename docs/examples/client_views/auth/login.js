const next = new URLSearchParams(location.search).get('next') || '/';
document.querySelector('#next').value = next;
const recovery = document.querySelector('#recovery');
recovery.href = '/auth/login?builtin=1&next=' + encodeURIComponent(next);

// Same one-use, same-tab navigation mark as the builtin form. It never carries a home address or a credential.
const key = 'ouroboros.peer-sign-in';
let link = '', guest = false, handoff;
try {
    const wanted = new URL(next, location.origin);
    if (wanted.origin === location.origin) {
        link = wanted.searchParams.get('_ouro_visit');
        guest = wanted.searchParams.get('_ouro_guest') === '1';
    }
    handoff = JSON.parse(sessionStorage.getItem(key));
} catch {}
const resumed = handoff?.link === link && handoff.next === next && handoff.signedIn !== true
    && Number.isSafeInteger(handoff.back) && handoff.back >= 0;
const index = window.navigation?.currentEntry?.index;
const back = resumed ? handoff.back : (!document.referrer && history.length > 1 && (index ?? 0) === 0 ? 1 : 0);
const replaces = Boolean(link && (guest || resumed || !document.referrer.startsWith(location.origin + '/')));
const mark = (value) => { try { sessionStorage.setItem(key, JSON.stringify(value)); } catch {} };
if (replaces) recovery.addEventListener('click', event => {
    if (event.defaultPrevented || event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    mark({link, next, back});
    location.replace(recovery.href);
});

let away = false, destination = null;
const arrive = () => {
    if (away || !destination) return;
    const target = destination;
    destination = null;
    mark({link, next: target.pathname + target.search + target.hash, back, signedIn: true});
    location.replace(target.href);
};
if (link && guest) window.addEventListener('ouro-peer-visibility', ({detail}) => {
    if (typeof detail?.away !== 'boolean') return;
    away = detail.away;
    arrive();
});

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
