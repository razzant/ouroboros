/**
 * The time zone a test's words are read in, `inZone(t, 'Europe/Moscow')`, as often as the test likes; after it the process
 * has its own again. Its own is said once more before `TZ` goes: on Windows Node takes a zone only from a value, so a
 * variable merely removed would leave the last zone to every later test of the file.
 */
const held = new WeakSet();

export function inZone(t, zone) {
    if (!held.has(t)) {
        const prior = process.env.TZ, own = prior ?? Intl.DateTimeFormat().resolvedOptions().timeZone;
        t.after(() => { process.env.TZ = own; if (prior === undefined) delete process.env.TZ; });
        held.add(t);
    }
    process.env.TZ = zone;
}
