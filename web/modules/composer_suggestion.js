/** One preview in the submitting room. A click or a plain key turns it into a normal editable draft. */
import { apiFetch } from './api_client.js';
import { tr } from './i18n.js';
import { showToast } from './toast.js';

const KEY = 'ouroboros.promptSuggestions';
const CHANGED = 'ouro:prompt-suggestions';
let unsaved;
function enabled() {
    if (unsaved !== undefined) return unsaved;
    try { return localStorage.getItem(KEY) !== 'off'; } catch { return true; }
}

function listen(fn) {
    const stored = e => { if (!e.key || e.key === KEY) fn(); };
    window.addEventListener('storage', stored);
    window.addEventListener(CHANGED, fn);
    return () => {
        window.removeEventListener('storage', stored);
        window.removeEventListener(CHANGED, fn);
    };
}

export function bindPromptPreference(toggle) {
    const paint = () => { toggle.checked = enabled(); };
    const save = () => {
        try {
            localStorage.setItem(KEY, toggle.checked ? 'on' : 'off');
            unsaved = undefined;
        } catch {
            unsaved = toggle.checked;
            showToast(tr('chat.suggestion_unsaved', 'This choice lasts until you reload. Device storage is unavailable.'), 'info');
        }
        window.dispatchEvent(new Event(CHANGED));
    };
    paint();
    toggle.addEventListener('change', save);
    const stop = listen(paint);
    return () => { stop(); toggle.removeEventListener('change', save); };
}

export function bindPromptSuggestion({ input, page, ready, insert, chatId }) {
    const hint = page.querySelector('[data-prompt-suggestion]');
    const words = page.querySelector('[data-prompt-text]');
    const button = page.querySelector('[data-prompt-tab]');
    let turn = null;
    function clear() {
        if (!turn) return;
        turn.request?.abort();
        turn = null;
        hint.hidden = true;
        words.textContent = '';
        input.removeAttribute('aria-description');
    }
    function available() {
        return enabled() && !input.value && !input.disabled && !input.readOnly && ready();
    }
    function sent(clientId) {
        clear();
        if (clientId && available()) turn = { clientId };
    }
    function typing(msg) {
        if (turn && msg.client_message_id === turn.clientId && msg.activity_id && !turn.taskId) turn.taskId = msg.activity_id;
    }
    function delivery() {
        if (turn?.answered) clear();
    }
    function chat(msg) {
        if (!turn || msg.is_progress) return;
        if (msg.role === 'user' && msg.client_message_id !== turn.clientId) clear();
        else if (msg.role === 'system' || (msg.role === 'assistant' && msg.task_id !== turn.taskId)) delivery();
        else if (msg.role === 'assistant' && turn.taskId && msg.task_terminal_status === 'completed') {
            turn.answered = true;
            if (turn.completed) void request(turn);
        }
    }
    // Delivery and completion have different producers. Require both in either order.
    function finished(event) {
        const owner = turn;
        if (!owner?.taskId || owner.taskId !== event.task_id || event.type !== 'task_done'
            || event._historical || owner.request) return;
        if (!event._is_direct_chat || event.status !== 'completed' || event.wake_silent
            || event.terminal_origin !== 'model_final') return clear();
        owner.completed = true;
        if (owner.answered) return request(owner);
    }
    async function request(owner) {
        if (owner.request) return;
        if (!available()) return clear();
        owner.request = new AbortController();
        try {
            const response = await apiFetch('/api/chat/suggestion', {
                method: 'POST', signal: owner.request.signal, headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ task_id: owner.taskId, chat_id: chatId, client_message_id: owner.clientId }),
            });
            const line = response.ok && (await response.json()).suggestion;
            if (owner !== turn) return;
            if (!available() || typeof line !== 'string' || !line) return clear();
            words.textContent = line;
            input.setAttribute('aria-description', line + ' · ' + tr('chat.accept_suggestion', 'Press Tab to insert'));
            hint.hidden = false;
        } catch { if (owner === turn) clear(); }
    }
    function accept() {
        if (!turn || hint.hidden || !available()) return clear();
        const text = words.textContent;
        clear();
        insert(text);
    }
    function keydown(event) {
        if (!turn || hint.hidden || event.defaultPrevented || event.isComposing || event.keyCode === 229 || event.repeat
            || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey
            || !['Tab', 'ArrowRight', 'Escape'].includes(event.key)) return;
        if (!available()) return clear();
        event.preventDefault();
        event.stopPropagation();
        if (event.key === 'Escape') clear();
        else accept();
    }
    const keepFocus = event => event.preventDefault();
    const stop = listen(clear);
    input.addEventListener('keydown', keydown);
    input.addEventListener('compositionstart', clear);
    button.addEventListener('mousedown', keepFocus);
    button.addEventListener('click', accept);
    return { sent, typing, chat, delivery, finished, clear,
        check() { if (turn && !available()) clear(); },
        destroy() {
            clear();
            stop();
            button.removeEventListener('mousedown', keepFocus);
            button.removeEventListener('click', accept);
            input.removeEventListener('keydown', keydown);
            input.removeEventListener('compositionstart', clear);
        },
    };
}
