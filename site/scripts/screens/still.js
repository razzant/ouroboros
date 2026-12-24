// Runs before the product's own code in every page that is taken. Time, chance and the connection belong to the tool:
// nothing happens by itself, so a recipe always ends in the same picture, however busy the computer is.
({ now, kept }) => {
  // ---- time stands still until `pass` lets it go on
  const Real = Date, start = (now = Real.parse(now)), due = new Map();
  const [sleep, frame] = [window.setTimeout.bind(window), window.requestAnimationFrame.bind(window)];
  let timers = 0;
  const later = (every) => (act, delay, ...words) => {
    const wait = Math.max(Number(delay) || 0, every ? 4 : 0);
    due.set((timers += 1), { at: now + wait, every: every ? wait : 0, act: () => act(...words) });
    return timers;
  };
  window.setTimeout = later(false);
  window.setInterval = later(true);
  window.requestAnimationFrame = (draw) => setTimeout(() => draw(performance.now()), 16);
  window.requestIdleCallback = (act) => setTimeout(() => act({ didTimeout: false, timeRemaining: () => 50 }), 1);
  for (const stop of ["clearTimeout", "clearInterval", "cancelAnimationFrame", "cancelIdleCallback"]) window[stop] = (id) => { due.delete(id); };
  performance.now = () => now - start;
  const second = () => now - (now % 1000); // the page reads whole seconds: a thousandth would tell in which order two answers came
  window.Date = class extends Real { constructor(...at) { super(...(at.length ? at : [second()])); } static now() { return second(); } };

  // ---- chance repeats, and this very computer stays out of the picture
  let turn = 1;
  Math.random = () => (turn = (turn * 48271) % 2147483647) / 2147483647;
  crypto.randomUUID = () => `00000000-0000-4000-8000-${String((turn += 1)).padStart(12, "0")}`;
  crypto.getRandomValues = (list) => { for (const at of list.keys()) list[at] = 256 * Math.random(); return list; };
  for (const [name, value] of Object.entries(kept)) localStorage.setItem(name, typeof value === "string" ? value : JSON.stringify(value));
  Object.defineProperty(Notification, "permission", { get: () => "granted" });
  Object.defineProperty(navigator, "platform", { get: () => "MacIntel" }); // the names of the keys
  if (navigator.mediaDevices) navigator.mediaDevices.enumerateDevices = async () => [];

  // ---- the connection: answers come in the order of the questions, the socket says nothing
  const ask = window.fetch.bind(window), sockets = [];
  let online = true, asked = 0, line = Promise.resolve();
  window.fetch = (...about) => {
    if (!online && new URL(about[0]?.url || about[0], location.href).pathname.startsWith("/api/")) return Promise.reject(new TypeError("Failed to fetch"));
    asked += 1;
    const answer = ask(...about).then(async (found) => { await found.clone().arrayBuffer(); return found; });
    answer.catch(() => {}); // a question withdrawn while it waits for its turn is no fault of the page
    const mine = line.then(() => answer);
    line = mine.catch(() => {});
    return mine.finally(() => { asked -= 1; });
  };
  window.WebSocket = class extends EventTarget {
    static CONNECTING = 0; static OPEN = 1; static CLOSING = 2; static CLOSED = 3;
    readyState = 0;
    constructor(url) { super(); this.url = url; sockets.push(this); setTimeout(() => { if (!online) this.close(); else if (!this.readyState) this.become(1, "open"); }, 1); }
    become(state, name) { this.readyState = state; const event = new Event(name); this[`on${name}`]?.(event); this.dispatchEvent(event); }
    send() {}
    close() { if (this.readyState < 3) this.become(3, "close"); }
  };

  // ---- what the tool asks for
  let moved = 0;
  new MutationObserver(() => { moved += 1; }).observe(document, { subtree: true, childList: true, attributes: true, characterData: true });
  /** What the page has asked is answered and what it does at once is done. */
  async function calm() {
    const since = Real.now();
    do {
      await new Promise((done) => sleep(done, 0));
      if (Real.now() - since > 20000) throw new Error("an answer does not come");
    } while (asked);
  }
  const drawn = () => new Promise((done) => frame(() => frame(done)));
  /** Let so much time pass: every timer in its turn, and everything it has asked for answered before the next one. */
  async function pass(time) {
    const until = now + time;
    for (;;) {
      await calm();
      const [id, timer] = [...due].filter(([, one]) => one.at <= until).sort(([a, one], [b, other]) => one.at - other.at || a - b)[0] || [];
      if (!timer) break;
      now = Math.max(now, timer.at);
      if (timer.every) timer.at = now + timer.every; else due.delete(id);
      try { timer.act(); } catch (error) { reportError(error); }
    }
    now = until;
  }
  const lost = new Set(); // pictures that cannot be read, also those the page then hides
  window.addEventListener("error", ({ target }) => { if (target?.tagName === "IMG") lost.add(target.currentSrc || target.src); }, true);
  window.taking = {
    pass, lost,
    /** Let time pass until nothing changes any more; false if the page does not come to rest. */
    async rest() {
      for (let spent = 0; spent < 20000; spent += 500) {
        const before = moved;
        await pass(500);
        const set = timers;
        for (const moving of document.getAnimations()) if (Number.isFinite(moving.effect?.getComputedTiming().endTime)) moving.finish();
        await drawn(); // what watches sizes and what is in sight speaks only when a frame is drawn
        await calm();
        if (before === moved && set === timers) return true;
      }
      return false;
    },
    offline() { online = false; for (const socket of sockets) socket.close(); },
    read: ask, // for the tool's own questions: no lost connection stops them
  };
}
