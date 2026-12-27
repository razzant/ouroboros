// An open lesson. On a wide screen the steps scroll on the left and one stage on the right follows them;
// on a narrow one every step carries its own picture.
import { LAST_MESSAGE, MENU, isChat, look, narrow, overlay, play, screensOf } from "./camera.js";
import { talk, terminal, tree } from "./drawings.js";
import { renderContents, renderLesson } from "./render.js";
import { prefetch } from "./scenes.js";
import { DIALOG, Phone, Shot, WINDOW, calm, sleep } from "./stage.js";
import { VISUALS } from "./visuals.js";

const div = (className = "") => Object.assign(document.createElement("div"), { className });

function kindOf(view) {
  for (const kind of ["talk", "tree", "terminal", "piece"]) if (view[kind]) return kind;
  if (narrow()) return "desk";
  return view.dialog ? "dialog" : view.phone ? "phone" : "desk";
}

export function openLesson(id, guide, close, { instant = false } = {}) {
  const { lang, say, ui } = guide, views = VISUALS[id].v;
  document.body.insertAdjacentHTML("beforeend", renderLesson(guide, id, VISUALS));
  const element = document.body.lastElementChild, $ = (selector) => element.querySelector(selector);
  if (instant) element.classList.remove("pre"); // before the first layout: nothing fades in
  const steps = [...element.querySelectorAll(".ls-steps > li")], plate = $(".plate2"), again = $(".ls-re");
  const holds = Object.fromEntries([...element.querySelectorAll(".hold")].map((hold) => [hold.dataset.k, hold]));
  let current = -1, turn = 0, gone = false;
  let desk = null, phone = null, dialogShot = null, twin = null;
  const heights = [];

  for (const view of views) prefetch(screensOf(view), narrow() || view.phone ? "phone" : "desk", lang);

  const enlarged = () => plate.classList.contains("big");
  const tallest = (height) => () => (narrow() ? 420 : enlarged() ? innerHeight - 70 : Math.min(height, innerHeight - 200));

  /** Numbered marks of a step; pointing at a line of the list lights its mark. A picture in two halves shares one row of numbers. */
  function pin(shots, view, step) {
    const ownerOf = (k) => (shots.length > 1 && k >= view.half ? 1 : 0);
    shots.forEach((shot, n) => shot.pins((view.pins || []).map((selector, k) => (ownerOf(k) === n ? selector : null)), (narrow() && view.mpinAt) || view.pinAt));
    if (!view.pins) return;
    step?.querySelectorAll(".pinl li").forEach((line) => {
      const k = Number(line.dataset.k);
      const light = (on) => shots.forEach((shot, n) => {
        shot.pinBox.querySelectorAll(".pin").forEach((mark) => mark.classList.toggle("on", on && Number(mark.dataset.k) === k));
        shot.screen.mark(on && ownerOf(k) === n ? view.pins[k] : "");
      });
      line.onpointerenter = () => light(true);
      line.onpointerleave = () => light(false);
    });
  }

  // ---------- one object on its own
  async function showPiece(host, view, step) {
    const { piece } = view, small = narrow();
    plate.classList.toggle("pinned", Boolean(view.pins));
    const common = { frame: "bare", lang, cursor: false, pad: piece.pad ?? 20, hug: true, maxH: tallest(piece.h || 500), plate: piece.plate, air: piece.air };
    if (piece.parts) {
      const row = div("pair"), shots = [];
      row.append(...piece.parts.map(() => div("object")));
      host.replaceChildren(row);
      const same = () => Math.min(enlarged() ? 2.4 : piece.max || 1.3, ...shots.filter((shot) => shot.screen.box).map((shot) => Math.min(shot.box.clientWidth / shot.screen.box.w, tallest(piece.h || 500)() / shot.screen.box.h)));
      piece.parts.forEach((solo, n) => shots.push(new Shot(row.children[n], { ...common, solo, maxScale: same })));
      await Promise.all(shots.map((shot) => shot.show(piece.ref, { animate: false })));
      shots.forEach((shot) => shot.fit());
      pin(shots, view, step);
      return;
    }
    const box = div("object");
    host.replaceChildren(box);
    const shot = new Shot(box, { ...common, device: small && !piece.wide ? "phone" : "desk", solo: (small && piece.msel) || piece.sel, css: (small && piece.mcss) || piece.css, maxScale: () => (enlarged() ? 2.4 : piece.max || 1.3) });
    await shot.show(piece.ref, { animate: false });
    if (view.pins) pin([shot], view, step);
    if (!piece.loop || calm()) return;
    for (let i = 0; ; i = (i + 1) % piece.loop.length) {
      await sleep(2600);
      if (gone || !host.contains(box) || calm()) return;
      if (box.clientWidth) await shot.show(piece.loop[i], { animate: false }); // another step may stand on the stage now
    }
  }

  // ---------- the wide layout: one stage for all steps
  /** How tall a conversation really is, measured once on a hidden twin: a talk of two messages must not end in emptiness. */
  async function chatHeight(number, view) {
    if (number in heights) return heights[number];
    heights[number] = 0;
    const screens = screensOf({ scene: view.scene, do: view.do });
    if (view.pins || view.aim || !screens.every(isChat)) return 0;
    const width = desk.box.clientWidth, full = Math.min(width * WINDOW, innerHeight - 180);
    if (!twin) {
      const box = div("twin");
      plate.appendChild(box);
      twin = new Shot(box, { lang, cursor: false });
    }
    Object.assign(twin.box.style, { width: `${width}px`, height: `${full}px`, aspectRatio: "auto" });
    let need = 0;
    for (const ref of screens) {
      await twin.show(ref, { animate: false });
      if (gone || twin.screen.ref !== ref) { // the reader has gone on: measure it another time
        delete heights[number];
        return 0;
      }
      look(twin, ref, { low: view.low, at: view.at });
      const fixed = twin.low || view.at || twin.screen.query(MENU) || twin.screen.query(`${DIALOG}, [role="menu"]`);
      const last = fixed ? null : twin.screen.rect(LAST_MESSAGE);
      need = Math.max(need, last ? (last.y + last.h) * twin.scale + twin.y + 30 : full);
    }
    heights[number] = need < full * 0.92 ? Math.round(Math.max(230, need)) : 0;
    return heights[number];
  }

  async function showStep(number) {
    if (number === current || gone) return;
    current = number;
    const mine = (turn += 1), alive = () => mine === turn && !gone, view = views[number], kind = kindOf(view), hold = holds[kind];
    steps.forEach((step, i) => step.classList.toggle("on", i === number));
    if (narrow()) return;
    for (const [name, other] of Object.entries(holds)) other.classList.toggle("on", name === kind);
    again.hidden = !view.do?.length && !view.talk;
    if (kind === "talk") hold.replaceChildren(talk(view.talk, lang, { play: true }));
    else if (kind === "tree") hold.replaceChildren(tree(view.tree, lang));
    else if (kind === "terminal") hold.replaceChildren(terminal(view.terminal, lang));
    else if (kind === "piece") await showPiece(hold, view, steps[number]);
    else if (kind === "dialog") {
      dialogShot ||= new Shot(hold.appendChild(div()), { lang, frame: "bare", solo: `${DIALOG}, .new-project-dialog`, pad: 26, hug: true, maxH: tallest(640), maxScale: () => (enlarged() ? 1.8 : 1.12) });
      await play(dialogShot, view, say, alive);
    } else if (kind === "phone") {
      phone ||= new Phone(hold, { lang, close: ui.close });
      await play(phone, view, say, alive);
    } else {
      desk ||= new Shot(hold.appendChild(div()), { lang });
      desk.pins();
      const height = await chatHeight(number, view);
      if (!alive()) return;
      Object.assign(desk.box.style, height ? { height: `${height}px`, aspectRatio: "auto" } : { height: "", aspectRatio: "" });
      plate.classList.toggle("pinned", Boolean(view.pins));
      await play(desk, view, say, alive);
      if (view.pins && alive()) pin([desk], view, steps[number]);
    }
  }

  /** The step nearest to the middle of the window is the current one. */
  let frame = 0;
  function follow() {
    frame = 0;
    const off = steps.map((step) => { const box = step.getBoundingClientRect(); return Math.abs((box.top + box.bottom) / 2 - innerHeight / 2); });
    showStep(off.indexOf(Math.min(...off)));
  }

  // ---------- the narrow layout: a picture under every step
  async function mount(host, view, step) {
    const kind = kindOf(view), { m = {} } = view;
    const own = kind === "piece" ? (m.scene ? m : view) : { ...view, ...m }; // instead of an object a narrow screen may show a whole screen
    if (kind === "talk") return host.append(talk(view.talk, lang));
    if (kind === "tree") return host.append(tree(view.tree, lang));
    if (kind === "terminal") return host.append(terminal(view.terminal, lang));
    if (own.piece) return showPiece(host.appendChild(div("grey")), view, step);
    const shot = new Shot(host.appendChild(div()), { device: "phone", lang });
    let need = 0;
    for (const ref of screensOf({ scene: own.scene, do: own.do })) { // a short conversation gets a short picture
      await shot.show(ref, { animate: false });
      if (gone) return;
      look(shot, ref, own);
      const over = overlay(shot), last = !over && isChat(ref) && !shot.low && !shot.screen.query(MENU) ? shot.screen.rect(LAST_MESSAGE) : null;
      const bottom = (box, limit, air) => Math.min(limit, (box.y + box.h) * shot.scale + shot.y + air);
      need = Math.max(need, over ? bottom(over, 620, 46) : last ? bottom(last, 430, 26) : 430);
    }
    shot.box.style.height = `${Math.round(Math.max(210, own.mh || need))}px`;
    await play(shot, own, say, () => !gone);
    if (own.pins && !gone) pin([shot], own, step);
  }
  /** A list keeps its numbers only where the picture shows them. */
  const markLists = () => steps.forEach((step, i) => {
    const { m = {}, piece, pins } = views[i];
    step.classList.toggle("nopins", !(narrow() ? (piece && m.scene ? m.pins : { pins, ...m }.pins) : pins));
  });
  const soon = new IntersectionObserver((entries) => entries.forEach(({ isIntersecting, target }) => {
    const host = target.querySelector(".ls-m");
    if (narrow() && isIntersecting && !host.firstChild) mount(host, views[Number(target.dataset.i)], target);
  }), { root: element, rootMargin: "300px 0px" });
  const watch = () => steps.forEach((step) => { soon.unobserve(step); soon.observe(step); });
  markLists();
  watch();

  // ---------- the bar and the buttons
  const bar = $(".lbar"), contents = $(".all"), top = $(".ls-top");
  element.addEventListener("scroll", () => {
    frame ||= requestAnimationFrame(follow);
    bar.classList.toggle("on", element.scrollTop > 170);
    bar.classList.toggle("strip", element.scrollTop > top.offsetHeight - 34);
  }, { passive: true });
  again.onclick = () => { const number = current; current = -1; showStep(number); };
  $(".ls-big").onclick = () => plate.classList.toggle("big");
  $(".lbar .x").onclick = close;
  function toggleContents() {
    const list = $(".toc");
    contents.setAttribute("aria-expanded", String(!list));
    if (list) { list.remove(); contents.focus(); return; }
    element.insertAdjacentHTML("beforeend", renderContents(guide, id));
    $(".toc .on").focus();
    $(".toc").onclick = (event) => { if (event.target === $(".toc")) toggleContents(); };
  }
  contents.onclick = toggleContents;
  // a turned tablet or another width of the window: the current step is laid out anew
  let width = innerWidth, quiet = 0;
  const resized = () => {
    clearTimeout(quiet);
    quiet = setTimeout(() => {
      if (width === innerWidth) return;
      width = innerWidth;
      heights.length = 0;
      current = -1;
      markLists();
      watch();
      follow();
    }, 200);
  };
  addEventListener("resize", resized);
  follow();

  return {
    id,
    element,
    /** Escape and a click on the lesson's own link close what lies over it first. */
    dismiss() {
      if ($(".toc")) toggleContents();
      else if (enlarged()) plate.classList.remove("big");
      else return false;
      return true;
    },
    remove() {
      gone = true;
      soon.disconnect();
      removeEventListener("resize", resized);
      element.remove();
    },
  };
}
