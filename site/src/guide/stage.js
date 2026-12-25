// The product's frozen screens, alive on the page. One frame per window: a change of state swaps the markup inside it,
// so text stays sharp at any size and a camera can stand on any detail.
import { ICONS } from "./icons.js";
import { scene } from "./scenes.js";
import { escapeHtml } from "./text.js";

const FREEZE = `
html{overflow:hidden!important;overscroll-behavior:none}
*{scrollbar-width:none!important;caret-color:transparent!important}
*::-webkit-scrollbar{display:none!important}
*,*::before,*::after,dialog::backdrop{backdrop-filter:none!important;-webkit-backdrop-filter:none!important}
dialog[data-fz-modal]::backdrop{background:rgba(24,24,30,.28)}
:not(#primary-sidebar):has(~ .project-panel-backdrop.open){filter:blur(3px)}
.room-edge[data-edge="soft"],.room-edge[data-edge="deep"]{display:none!important}
.room-edge{--edge-tint:.97!important}
.status-mark[data-shape="moving"]>i{animation-name:st-dot!important}
@keyframes st-dot{0%,100%{background-color:color-mix(in srgb,currentColor 38%,transparent);margin-top:0}50%{background-color:currentColor;margin-top:-5px}}
@keyframes st-rise{from{opacity:0;transform:translateY(16px) scale(.985)}to{opacity:1;transform:none}}
@keyframes st-pop{from{opacity:0;transform:translateY(22px) scale(.96)}to{opacity:1;transform:none}}
.st-new{animation:st-rise .5s cubic-bezier(.2,.9,.25,1) both}
.st-pop{animation:st-pop .46s cubic-bezier(.2,.9,.25,1) both}
.st-hit{outline:3px solid #e0263c!important;outline-offset:4px!important;box-shadow:0 0 0 9px rgba(224,38,60,.13)!important}
html.st-solo,html.st-solo body{background:transparent!important}
html.st-solo dialog[data-fz-modal]::backdrop{background:transparent!important}
.st-off,.st-off *,.st-up::before,.st-up::after{visibility:hidden!important}
.st-up{background:none!important;opacity:1!important;border-color:transparent!important;box-shadow:none!important;outline:0!important}
@media (prefers-reduced-motion:reduce){.st-new,.st-pop{animation:none}}`;

export const DIALOG = "dialog[data-fz-modal]";
export const WINDOW = 760 / 1120; // height to width of the product's window
const FEED = "chat-messages";

export const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
export const sleep = (ms) => new Promise((done) => setTimeout(done, calm() ? Math.min(ms, 20) : ms));

const attributes = (all) => Object.entries(all || {}).filter(([name]) => !/^on/i.test(name)).map(([name, value]) => ` ${name}="${escapeHtml(value)}"`).join("");
const important = (element, name, value) => element.style.setProperty(name, value, "important");
const textOf = (element) => (element.textContent || "").trim();

/** One product window in its own frame. options: device "desk" | "phone", lang, solo (keep one object of the screen), pad … */
export class Screen {
  constructor(host, options = {}) {
    this.host = host;
    this.options = { device: "desk", lang: "en", pad: 26, ...options };
    this.sheetKey = "";
    this.token = 0;
    this.frame = document.createElement("iframe");
    this.frame.className = "stage-frame";
    this.frame.title = "Ouroboros";
    this.frame.tabIndex = -1;
    this.frame.sandbox = "allow-same-origin"; // a picture never runs scripts
    for (const [name, value] of [["aria-hidden", "true"], ["scrolling", "no"], ["inert", ""]]) this.frame.setAttribute(name, value);
  }

  get doc() { return this.frame.contentDocument; }

  style(element) { return this.frame.contentWindow.getComputedStyle(element); }

  query(selector) {
    try { return selector && this.doc ? this.doc.querySelector(selector) : null; } catch { return null; }
  }

  /** An element by a CSS selector, by its exact words ("text:Connect", the second one "text:Connect#1"), or the box around
   *  either ("text:Scheduled^.ui-card"). */
  find(selector) {
    if (!selector || !this.doc) return null;
    const box = selector.lastIndexOf("^");
    if (box > 0) return this.find(selector.slice(0, box))?.closest(selector.slice(box + 1)) || null;
    if (!selector.startsWith("text:")) return this.query(selector);
    const [words, number = 0] = selector.slice(5).split("#");
    const same = [...this.doc.querySelectorAll('button,a,summary,label,[role="button"],[role="tab"],h1,h2,h3,strong,span,p,div')]
      .filter((element) => textOf(element) === words && element.getClientRects().length);
    const controls = same.filter((element) => /^(BUTTON|A|SUMMARY|LABEL)$/.test(element.tagName) || element.getAttribute("role"));
    return (controls.length ? controls : same)[Number(number)] || null;
  }

  rect(selector) {
    const box = this.find(selector)?.getBoundingClientRect();
    return box ? { x: box.x, y: box.y, w: box.width, h: box.height } : null;
  }

  /** Bring a lower part of a page into view inside its own scroller. */
  scroll(selector, top = 66) {
    const element = this.find(selector);
    for (let box = element?.parentElement; box; box = box.parentElement) {
      if (box.scrollHeight <= box.clientHeight + 4 || !/auto|scroll|hidden/.test(this.style(box).overflowY)) continue;
      const off = () => element.getBoundingClientRect().top - box.getBoundingClientRect().top - top;
      box.scrollTop += off();
      if (Math.abs(off()) < 3) break;
    }
  }

  async show(ref, { animate = true } = {}) {
    const token = (this.token += 1);
    let next;
    try { next = await scene(ref, this.options.device, this.options.lang); } catch (error) {
      console.warn(error.message);
      if (token === this.token) this.clear(); // an empty window, not the picture of another step
      return this;
    }
    if (token !== this.token) return this;
    const same = this.sheetKey === next.sheetKey && this.doc?.body;
    const before = same ? this.snapshot() : null;
    if (same) this.swap(next);
    else await this.open(next);
    if (token !== this.token) return this;
    Object.assign(this, { sheetKey: next.sheetKey, ref, w: next.w, h: next.h });
    this.restore();
    if (this.options.solo) this.solo(this.options.solo);
    if (animate && before && !calm()) this.arrive(before);
    return this;
  }

  /** A new frame enters the page with its screen already inside: one that changed its address later would count as a
   *  visited page, and the browser's Back would stop on it. The old frame stays in view until the new one is ready. */
  async open(next) {
    this.release?.(); // a screen that is still opening gives way
    this.sheetKey = ""; // and nothing is swapped into a frame that has no sheet yet
    const old = this.frame.isConnected ? this.frame : null;
    const frame = old ? old.cloneNode(false) : this.frame;
    this.frame = frame;
    Object.assign(frame.style, { width: `${next.w}px`, height: `${next.h}px` });
    if (old) Object.assign(frame.style, { position: "absolute", left: "0", top: "0", visibility: "hidden" });
    await new Promise((ready) => {
      this.release = ready;
      frame.onload = ready;
      frame.srcdoc = `<!doctype html><html${attributes(next.html)}><head><meta charset="utf-8"><style>${next.css}</style><style>${FREEZE}</style></head><body${attributes(next.bodyAttrs)}>${next.body}</body></html>`;
      if (old) old.after(frame);
      else this.host.appendChild(frame);
    });
    if (frame !== this.frame) return;
    for (const other of this.host.querySelectorAll("iframe")) if (other !== frame) other.remove();
    for (const name of ["position", "left", "top", "visibility"]) frame.style.removeProperty(name);
  }

  clear() {
    this.frame.remove();
    Object.assign(this, { sheetKey: "", w: 0, box: null });
  }

  swap(next) {
    const root = this.doc.documentElement, body = this.doc.body;
    for (const { name } of [...root.attributes]) root.removeAttribute(name);
    for (const [name, value] of Object.entries(next.html)) root.setAttribute(name, value);
    for (const [name, value] of Object.entries(next.bodyAttrs)) body.setAttribute(name, value);
    body.innerHTML = next.body;
  }

  /** What markup alone cannot say: open dialogs, popovers and scroll positions. The page keeps its keyboard focus. */
  restore() {
    const focused = document.activeElement;
    this.doc.querySelectorAll(DIALOG).forEach((dialog) => {
      try { dialog.close(); dialog.showModal(); this.doc.activeElement?.blur(); } catch { dialog.setAttribute("open", ""); }
    });
    this.doc.querySelectorAll("[data-fz-pop]").forEach((popover) => { try { popover.showPopover(); } catch { /* already shown */ } });
    this.doc.querySelectorAll("[data-fz-scroll]").forEach((element) => {
      [element.scrollTop, element.scrollLeft] = element.getAttribute("data-fz-scroll").split(",").map(Number);
    });
    if (document.activeElement !== this.frame) return;
    this.frame.blur();
    if (focused && focused !== this.frame && focused !== document.body) focused.focus({ preventScroll: true });
  }

  get feed() { return this.query(`#${FEED}`) || this.query(".page.active") || this.doc.body; }

  snapshot() {
    return { rows: new Set([...this.feed.children].map(textOf)), dialog: Boolean(this.query(DIALOG)), room: Boolean(this.query('[id^="panel-pchat"]')) };
  }

  /** New messages rise, a new dialog or project panel pops up. */
  arrive(before) {
    if (this.feed.id === FEED) {
      [...this.feed.children].filter((row) => !before.rows.has(textOf(row))).forEach((row, i) => {
        row.classList.add("st-new");
        row.style.animationDelay = `${i * 90}ms`;
      });
    }
    if (!before.dialog) this.query(DIALOG)?.classList.add("st-pop");
    if (!before.room) this.query('[id^="panel-pchat"]')?.classList.add("st-pop");
  }

  /** Keep one real object of the screen, or several joined with "&&", and let the page show around it. */
  solo(selector) {
    const { css, pad, air = 0, plate } = this.options;
    if (css && !this.doc.querySelector("style[data-own]")) {
      const style = this.doc.createElement("style");
      style.dataset.own = "1";
      style.textContent = css;
      this.doc.body.appendChild(style);
    }
    const kept = selector.split("&&").map((part) => this.find(part.trim())).filter(Boolean);
    if (!kept.length) return;
    const root = this.doc.documentElement, chain = new Set();
    root.classList.add("st-solo");
    this.doc.querySelectorAll(".st-off,.st-up").forEach((element) => element.classList.remove("st-off", "st-up"));
    for (const element of kept) for (let box = element; box && box !== root; box = box.parentElement) chain.add(box);
    for (const box of chain) this.uncover(box, kept, chain);
    const around = () => {
      const all = kept.map((element) => element.getBoundingClientRect());
      const x = Math.min(...all.map((r) => r.x)), y = Math.min(...all.map((r) => r.y));
      return { x, y, w: Math.max(...all.map((r) => r.right)) - x, h: Math.max(...all.map((r) => r.bottom)) - y };
    };
    for (let i = 0; i < 2; i += 1) {
      const box = around(), need = Math.ceil(box.y + box.h + pad);
      if (need > this.frame.clientHeight) this.frame.style.height = `${need}px`;
    }
    const box = around(), wide = { x: box.x - air, y: box.y - air, w: box.w + air * 2, h: box.h + air * 2 };
    if (plate) this.layPlate(wide, plate);
    this.h = Math.max(this.h, this.frame.clientHeight);
    this.box = { x: wide.x - pad, y: wide.y - pad, w: wide.w + pad * 2, h: wide.h + pad * 2 };
  }

  /** A box around a kept object loses its own paint and cuts, its other children disappear. */
  uncover(box, kept, chain) {
    if (kept.includes(box)) return;
    if (!kept.some((element) => element.contains(box))) {
      box.classList.add("st-up");
      for (const child of box.children) if (!chain.has(child)) child.classList.add("st-off");
    }
    const style = this.style(box);
    if (style.overflow !== "visible") important(box, "overflow", "visible");
    for (const [name, free] of [["contain", "none"], ["clip-path", "none"], ["content-visibility", "visible"]]) {
      const value = style.getPropertyValue(name);
      if (value && value !== free) important(box, name, free);
    }
    if (style.maskImage && style.maskImage !== "none") {
      important(box, "mask-image", "none");
      important(box, "-webkit-mask-image", "none");
    }
  }

  layPlate({ x, y, w, h }, background) {
    if (!this.plate) {
      this.plate = document.createElement("i");
      this.plate.className = "plate";
      this.host.insertBefore(this.plate, this.frame);
    }
    Object.assign(this.plate.style, { left: `${x}px`, top: `${y}px`, width: `${w}px`, height: `${h}px`, background });
  }

  async type(words, selector = "#chat-input") {
    const field = this.query(selector), token = this.token;
    if (!field) return;
    if (calm()) { field.value = words; return; }
    for (let i = 1; i <= words.length && token === this.token; i += 1) {
      field.value = words.slice(0, i);
      await sleep(/\s/.test(words[i - 1]) ? 47 : 26);
    }
  }

  /** Outline one control; without a selector the outline goes. */
  mark(selector) {
    this.doc?.querySelectorAll(".st-hit").forEach((element) => element.classList.remove("st-hit"));
    const element = this.find(selector);
    if (!element) return;
    element.classList.add("st-hit");
    if (parseFloat(this.style(element).borderTopLeftRadius) < 9) important(element, "border-radius", "14px");
  }
}

const value = (x) => (typeof x === "function" ? x() : x);

/** A screen that scales itself to its box, aims at a detail, shows a pointer and numbered marks.
 *  frame "bare": no window around, only the object kept by `solo`; hug: the box takes the object's height. */
export class Shot {
  constructor(box, options = {}) {
    this.box = box;
    this.options = { frame: "window", device: "desk", lang: "en", cursor: true, ...options };
    const bare = this.options.frame === "bare";
    box.classList.add("shot-box", ...(bare ? ["shot-bare"] : []));
    this.cam = document.createElement("div");
    this.cam.className = "shot-cam";
    let home = box;
    if (!bare) {
      home = document.createElement("div");
      home.className = "shot-clip";
      box.appendChild(home);
    }
    home.appendChild(this.cam);
    this.screen = new Screen(this.cam, this.options);
    if (this.options.cursor) this.addCursor();
    this.target = null;
    this.zoom = 1;
    new ResizeObserver(() => this.fit()).observe(box);
  }

  addCursor() {
    const touch = this.options.device === "phone";
    this.cursor = document.createElement("i");
    this.cursor.className = touch ? "shot-cursor touch" : "shot-cursor";
    this.cursor.innerHTML = touch ? "" : ICONS.cursor;
    this.cam.appendChild(this.cursor);
  }

  async show(ref, options) {
    // an empty window waits at once; a picture that is late lets the one before it fade
    clearTimeout(this.late);
    const late = (this.late = setTimeout(() => this.box.classList.add("waiting"), this.screen.w ? 400 : 0));
    await this.screen.show(ref, options);
    if (late === this.late) { // else a newer request is on its way
      clearTimeout(late);
      this.box.classList.remove("waiting");
    }
    this.fit();
    return this;
  }

  fit() {
    if (!this.screen.w || !this.box.clientWidth) return;
    if (this.options.solo && this.screen.box) this.fitObject();
    else this.fitWindow();
    this.layPins();
  }

  move(x, y, scale) {
    Object.assign(this, { x, y, scale });
    Object.assign(this.cam.style, { width: `${this.screen.w}px`, height: `${this.screen.h}px`, transform: `translate(${x}px,${y}px) scale(${scale})` });
  }

  fitObject() {
    const { box } = this.screen, width = this.box.clientWidth;
    let height = this.box.clientHeight;
    const scale = Math.min(width / box.w, (value(this.options.maxH) || height || 1e9) / box.h, value(this.options.maxScale) || 9);
    if (this.options.hug) {
      height = Math.round(box.h * scale);
      this.box.style.height = `${height}px`;
    }
    this.move((width - box.w * scale) / 2 - box.x * scale, (height - box.h * scale) / 2 - box.y * scale, scale);
  }

  /** The whole window, or its part around the target. */
  fitWindow() {
    const { screen } = this, W = this.box.clientWidth, H = this.box.clientHeight, whole = W / screen.w;
    const target = this.target && screen.rect(this.target), element = this.target && screen.find(this.target);
    const modal = screen.query(`${DIALOG}, .ui-modal-backdrop`);
    let scale = whole, x = 0, y = 0;
    if (target && this.zoom > 1) {
      const menu = element.matches(".task-control-menu");
      const chat = screen.query(".page.active") || screen.query("#page-chat");
      const column = chat && !modal && (menu || chat.contains(element)) ? chat.getBoundingClientRect() : null;
      const inChat = column && column.width < screen.w - 4;
      // inside a chat the camera stands exactly on the chat column; elsewhere it keeps a clean edge of the window
      scale = inChat && column.width > 300 ? W / column.width : Math.max(whole, Math.min(whole * this.zoom, W / (target.w * 1.06), H / (target.h * 1.06)));
      const viewW = W / scale, viewH = H / scale;
      const clamp = (at, full, view) => Math.min(full - view, Math.max(0, at));
      const snap = (at, size, view, full) => {
        if (size >= view) return clamp(at, full, view);
        if (at + size <= view * 0.97) return 0;
        return at >= full - view * 0.97 ? full - view : clamp(at + size / 2 - view / 2, full, view);
      };
      x = inChat ? column.x : snap(target.x, target.w, viewW, screen.w);
      if (menu) y = clamp(target.y + target.h + 96 / scale - viewH, screen.h, viewH);
      else if (element.id === FEED) y = this.low ? screen.h - viewH : 0;
      else y = snap(target.y, target.h, viewH, screen.h);
    }
    this.move(-x * scale, -y * scale, scale);
    this.cam.style.setProperty("--k", String(1 / scale));
    this.box.classList.toggle("cut-top", !modal && -y * scale < -6);
    this.box.classList.toggle("cut-bot", !modal && (screen.h - y) * scale > H + 6 && element?.id !== "chat-input-area");
  }

  aim(selector, zoom = 1) {
    this.target = selector;
    this.zoom = zoom;
    this.fit();
  }

  /** Numbered marks. Sides: L T R B stand outside the window's edge beside the control, l t r b next to it. */
  pins(selectors = [], sides = []) {
    if (!this.pinBox) {
      this.pinBox = document.createElement("div");
      this.pinBox.className = "pins";
      this.box.appendChild(this.pinBox);
    }
    this.pinned = selectors.flatMap((selector, k) => {
      if (!selector) return [];
      const pin = document.createElement("i");
      pin.className = "pin";
      pin.dataset.k = k;
      pin.textContent = k + 1;
      return [{ selector, side: sides[k] || "l", pin }];
    });
    this.pinBox.replaceChildren(...this.pinned.map(({ pin }) => pin));
    this.layPins();
  }

  layPins() {
    if (!this.pinned?.length) return;
    const W = this.box.clientWidth, H = this.box.clientHeight, bare = Boolean(this.options.solo), OUT = 21, NEAR = 5;
    const left = []; // marks close to each other on the left edge step aside in turn
    for (const { selector, side, pin } of this.pinned) {
      const box = this.screen.rect(selector);
      pin.hidden = !box;
      if (!box) continue;
      const x = box.x * this.scale + this.x, y = box.y * this.scale + this.y, w = box.w * this.scale, h = box.h * this.scale;
      const middleX = x + w / 2, middleY = y + h / 2, gap = h < 32 ? 17 : NEAR;
      const [px, py] = {
        L: [bare ? x - OUT : -OUT, middleY], R: [bare ? x + w + OUT : W + OUT, middleY],
        T: [middleX, bare ? y - OUT : -OUT], B: [middleX, bare ? y + h + OUT : H + OUT],
        l: [x - NEAR - 4, middleY], r: [x + w + NEAR, middleY], t: [middleX, y - gap], b: [middleX, y + h + gap],
      }[side];
      const crowded = side === "L" && left.some((other) => !other.aside && Math.abs(other.y - py) < 27);
      if (side === "L") left.push({ y: py, aside: crowded });
      Object.assign(pin.style, { left: `${px - (crowded ? 29 : 0)}px`, top: `${py}px` });
    }
  }

  async point(selector) {
    const box = this.cursor && this.screen.rect(selector);
    if (!box) return;
    Object.assign(this.cursor.style, { left: `${box.x + Math.min(box.w * 0.62, box.w - 10)}px`, top: `${box.y + box.h * 0.58}px` });
    await press(this.cursor, 620, 170);
  }

  hideCursor() { this.cursor?.classList.remove("on"); }
}

async function press(cursor, travel, hold) {
  cursor.classList.add("on");
  await sleep(travel);
  cursor.classList.add("press");
  await sleep(hold);
  cursor.classList.remove("press");
  await sleep(120);
}

/** A drawn phone around the same screens; it is always shown whole. */
export class Phone {
  constructor(host, { lang, close }) {
    host.insertAdjacentHTML("beforeend", `<div class="dev"><div class="scr"><div class="in"><div class="clock"><span>8:03</span><i></i></div><div class="isl"></div><div class="tgc a">✕ ${close}</div><div class="tgc b">•••</div></div></div></div>`);
    this.box = host.lastElementChild.querySelector(".scr");
    this.cam = this.box.firstElementChild;
    this.screen = new Screen(this.cam, { device: "phone", lang });
    this.cursor = document.createElement("i");
    this.cursor.className = "shot-cursor touch";
    this.cam.appendChild(this.cursor);
    new ResizeObserver(() => this.fit()).observe(this.box);
    this.fit();
  }

  fit() {
    const scale = this.box.clientWidth / 390;
    if (scale) this.cam.style.transform = `scale(${scale})`;
  }

  async show(ref, options) {
    await this.screen.show(ref, options);
    this.fit();
    return this;
  }

  async point(selector) {
    const box = this.screen.rect(selector);
    if (!box) return;
    Object.assign(this.cursor.style, { left: `${box.x + box.w / 2}px`, top: `${box.y + box.h / 2 + 44}px` });
    await press(this.cursor, 520, 190);
    this.hideCursor();
  }

  hideCursor() { this.cursor.classList.remove("on"); }
}
