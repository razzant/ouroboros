/** Immediate controls never enter an offline queue or a saved resend store. */
import { showToast } from './toast.js';

export function hasDesktopPanic() {
    return typeof globalThis.pywebview?.api?.panic_stop === 'function';
}

export function isPanicFrame(frame) {
    return ['chat', 'command'].includes(frame?.type)
        && String(frame.content || frame.cmd || '').trim().toLowerCase().startsWith('/panic');
}

export async function panicWithoutSocket(surface, socket = null, onAccepted) {
    // The desktop launcher owns its own stop, even if the server cannot answer.
    const bridge = globalThis.pywebview?.api?.panic_stop;
    const failed = () => showToast(typeof bridge === 'function'
        ? 'Panic was not confirmed. Use Panic in the tray or menu bar.'
        : 'Panic was not confirmed. Check Ouroboros on the host computer.', 'error', { ttl: 0 });
    if (typeof bridge === 'function') {
        // Accepted only once the launcher saved the stop for the next start (``persisted``, #5015). Any other
        // answer, an older launcher's bare ``stopping`` included, is final: the launcher has it, nothing resends.
        // A call that threw brought no answer: the captured live socket below gets its one attempt (a repeat
        // of a Panic the launcher did take stops nothing twice).
        let resolved = false, accepted = false;
        try {
            const reply = await bridge();
            resolved = true;
            accepted = reply?.status === 'stopping' && reply?.persisted === true;
        } catch { /* Try the captured live socket once. */ }
        if (resolved) {
            if (accepted) onAccepted?.(); else failed();
            return;
        }
    }
    // A WebSocket belongs to one server connection. HTTP can reconnect to a
    // successor; this door must not. No client/server clock comparison is needed.
    // Bytes already sent may arrive later on this same connection: an ACK proves
    // acceptance, neither physical exit nor a bounded network delivery time.
    if (!socket || socket.readyState !== 1 || socket.bufferedAmount > 0) {
        failed();
        return;
    }
    let timer;
    const dispose = () => {
        clearTimeout(timer);
        socket.removeEventListener('message', received);
        socket.removeEventListener('close', closed);
    };
    const closed = () => { dispose(); failed(); };
    const received = event => {
        let message;
        try { message = JSON.parse(event.data); } catch { return; }
        if (message?.type !== 'panic_accepted') return;
        // Saved for the next start only with ``persisted`` (#5015): a core before it sent this frame before
        // saving. A bare frame is that core's final answer, unconfirmed like the bridge's bare ``stopping``.
        dispose();
        if (message.persisted === true) onAccepted?.(); else failed();
    };
    socket.addEventListener('message', received);
    socket.addEventListener('close', closed);
    timer = setTimeout(() => { dispose(); failed(); }, 2000);
    try {
        socket.send(JSON.stringify({ type: 'command', cmd: '/panic', client_surface: surface || { channel: 'web' } }));
    } catch {
        dispose();
        failed();
    }
}
