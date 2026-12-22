// The page socket's subscriptions for a test's own `ws`, kept as the real client keeps them (web/modules/ws.js `on`,
// `emit`): every listener of an event stays, in order, and `on` returns the disposer of that listener alone.
// `get(event)` fires them all, over a snapshot; with nobody listening it is undefined, as a plain Map's.
export function socketListeners() {
    const sets = new Map();
    return {
        on(event, fn) {
            if (!sets.has(event)) sets.set(event, new Set());
            const set = sets.get(event);
            set.add(fn);
            return () => set.delete(fn);
        },
        get: (event) => (sets.get(event)?.size ? (data) => [...sets.get(event)].forEach((fn) => fn(data)) : undefined),
    };
}
