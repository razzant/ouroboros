// The wall: covers of the cards, the one card that moves, the section bar and search.
import { look, narrow } from "./camera.js";
import { talk, terminal } from "./drawings.js";
import { Phone, Shot, WINDOW, calm, sleep } from "./stage.js";
import { homeOf } from "./render.js";
import { pick, plain } from "./text.js";
import { VISUALS } from "./visuals.js";

const SIDES = ["left", "right", "bottom", "width", "height"];
/** What an art object says about itself on this width: `m` overrides on a narrow screen. */
const here = (art) => (narrow() ? { ...art, ...art.m } : art);
const place = (art) => SIDES.filter((side) => art[side] != null).map((side) => `${side}:${typeof art[side] === "number" ? `${art[side]}%` : art[side]}`)
  .concat(art.size ? `font-size:${art.size}` : []).join(";");

/** One object on a card. Each maker fills its spot and returns what can play, or nothing. */
const MAKERS = {
  window(spot, art, lang) {
    const shot = new Shot(spot, { lang, device: narrow() ? "phone" : "desk", cursor: false });
    shot.camera = narrow() ? {} : art; // a phone screen is made for its width
    shot.home = art.ref.split("/")[0];
    shot.show(art.ref, { animate: false }).then(() => { if (shot.screen.ref === art.ref) look(shot, art.ref, shot.camera); });
    return shot;
  },
  object(spot, art, lang) {
    const small = narrow();
    const shot = new Shot(spot, {
      frame: "bare", lang, cursor: false, device: small && !art.wide ? "phone" : art.device, solo: (small && art.msel) || art.sel,
      pad: art.pad ?? 14, plate: art.plate, air: art.air,
    });
    shot.show(art.ref, { animate: false });
    return shot;
  },
  phone(spot, art, lang, ui) {
    const phone = new Phone(spot, { lang, close: ui.close });
    phone.show(art.ref, { animate: false });
    return phone;
  },
  talk(spot, art, lang) { spot.replaceWith(talk(art.talk, lang, { brief: art.brief })); },
  terminal(spot, art, lang) { spot.replaceWith(terminal(art.lines, lang)); },
  word(spot, art, lang) {
    spot.classList.toggle("note", Boolean(art.note));
    spot.innerHTML = pick(art.text, lang);
  },
  circle(spot) { spot.innerHTML = '<img src="/guide/circle.svg" alt="">'; },
};

/** A picture lives in the space its title leaves: never closer than a breath to the words; a single object stands in the middle. */
function settle(card, art) {
  const cap = card.querySelector(".cap"), H = card.clientHeight, W = card.clientWidth, small = narrow();
  const top = cap.offsetHeight + (small ? 16 : 30), low = small ? 18 : 30, free = H - top - low, alone = art.children.length === 1;
  const percent = (value) => (parseFloat(value) * H) / 100;
  for (const element of art.children) {
    const { classList, style } = element;
    if (classList.contains("word") || classList.contains("circle")) continue;
    if (classList.contains("window")) {
      const height = Math.min(free, W * 0.9 * WINDOW);
      Object.assign(style, small
        ? { left: "6%", right: "6%", width: "auto", height: `${free}px`, aspectRatio: "auto", bottom: `${low}px` }
        : { height: `${height}px`, bottom: `${low + (free - height) / 2}px` });
    } else if (classList.contains("phone")) {
      if (!small) continue;
      element.firstElementChild.style.setProperty("--pw", `${Math.floor(free * 0.454)}px`);
      Object.assign(style, { top: `${top}px`, bottom: "auto" });
    } else if (classList.contains("object") && alone) {
      Object.assign(style, { top: `${top}px`, bottom: `${low}px`, height: "auto" });
    } else if (element.getBoundingClientRect().left < cap.getBoundingClientRect().right - 40 || cap.offsetWidth >= W * 0.8) {
      const bottom = style.bottom.endsWith("%") ? percent(style.bottom) : parseFloat(style.bottom) || low, room = H - bottom - top;
      if (style.height.endsWith("%")) {
        Object.assign(style, { height: `${Math.min(percent(style.height), room)}px`, bottom: `${bottom}px` });
      } else if (!classList.contains("object")) {
        const height = element.offsetHeight, scale = Math.min(1, room / height);
        style.bottom = `${alone ? Math.max(low, low + (free - height * scale) / 2) : bottom}px`;
        if (scale < 1) Object.assign(style, { transformOrigin: "50% 100%", transform: `scale(${scale})` });
      }
    }
  }
}

export function createWall(root, guide) {
  const { lang, ui } = guide;
  const cards = [...root.querySelectorAll(".card")], cardOf = (id) => root.querySelector(`.c-${CSS.escape(id)}`);
  const layouts = new Map(), loops = new Map(); // of the cards that have their covers now
  let playing = "", turn = 0, hovered = "", paused = false;

  function build(card) {
    const { id } = card.dataset, { art, play } = VISUALS[id].card, area = card.querySelector(".art");
    const all = art.map(here), shown = all.filter((one) => !one.hide);
    const made = all.map((one) => {
      if (one.hide) return null;
      const spot = area.appendChild(document.createElement("div"));
      spot.className = one.kind;
      return MAKERS[one.kind](spot, one, lang, ui);
    });
    const lay = () => {
      shown.forEach((one, i) => area.children[i].setAttribute("style", place(one)));
      settle(card, area);
    };
    lay();
    layouts.set(id, lay);
    if (play) loops.set(id, (alive) => playLoop(play, made, alive));
  }
  function clear(card) {
    const { id } = card.dataset;
    if (id === playing) { playing = ""; turn += 1; }
    loops.delete(id);
    layouts.delete(id);
    card.querySelector(".art").replaceChildren();
    near.observe(card);
  }

  async function playLoop(play, made, alive) {
    while (alive()) {
      for (const [number, what, ms] of play) {
        const stage = made[number];
        if (!alive() || calm()) return;
        if (stage && what[0] === "!") await stage.point(what.slice(1));
        else if (stage) {
          stage.hideCursor();
          await stage.show(what, { animate: stage.options?.frame !== "bare" });
          // the camera of a card is written for its own part of the product
          if (stage.home) look(stage, what, what.startsWith(`${stage.home}/`) ? stage.camera : {});
        }
        await sleep(ms);
      }
    }
  }

  function run(id) {
    const mine = (turn += 1);
    playing = id;
    if (loops.has(id) && !calm()) loops.get(id)(() => mine === turn && !paused);
  }

  /** One card moves at a time: the one under the pointer, else the one in the middle of the screen. */
  function choose() {
    if (paused) return;
    let id = hovered, nearest = Infinity;
    if (!id) {
      for (const card of cards) {
        if (card.hidden) continue;
        const box = card.getBoundingClientRect();
        if (box.bottom < 0 || box.top > innerHeight) continue;
        const off = Math.abs((box.top + box.bottom) / 2 - innerHeight * 0.52) + (box.left > innerWidth / 2 ? 40 : 0);
        if (off < nearest) [nearest, id] = [off, card.dataset.id];
      }
    }
    if (id && (id !== playing || !loops.has(id))) run(id);
  }

  // covers appear when a card comes near and go when it is far, so forty live screens never stand at once
  const near = new IntersectionObserver((entries) => entries.forEach(({ isIntersecting, target }) => {
    if (!isIntersecting) return;
    near.unobserve(target);
    build(target);
    if (target.dataset.id === playing) run(playing);
  }), { rootMargin: "700px 0px" });
  const far = new IntersectionObserver((entries) => entries.forEach(({ isIntersecting, target }) => {
    if (!isIntersecting && layouts.has(target.dataset.id)) clear(target);
  }), { rootMargin: "3200px 0px" });
  cards.forEach((card) => { near.observe(card); far.observe(card); });
  // a picture stands under its title: a font that arrives and a new width of the window move it, another layout redraws it
  const layAll = () => layouts.forEach((lay) => lay());
  document.fonts.ready.then(layAll);
  let width = innerWidth, small = narrow();
  addEventListener("resize", () => {
    if (width === innerWidth) return; // a phone's address bar comes and goes
    width = innerWidth;
    if (small === narrow()) { layAll(); return; }
    small = narrow();
    cards.filter((card) => layouts.has(card.dataset.id)).forEach(clear);
  });
  root.addEventListener("pointerover", (event) => {
    const id = (event.pointerType === "mouse" && event.target.closest(".card")?.dataset.id) || "";
    if (id === hovered) return;
    hovered = id;
    choose();
  });

  // ---------- the section bar
  const bar = root.querySelector(".bar"), chips = [...bar.querySelectorAll("a")];
  const sections = chips.map((chip) => root.querySelector(`#s-${chip.dataset.section}`));
  let pressedUntil = 0;
  const light = (number) => chips.forEach((chip, i) => {
    const on = i === number;
    if (on === chip.classList.contains("on")) return;
    chip.classList.toggle("on", on);
    const strip = chip.parentElement;
    if (on) strip.scrollTo({ left: chip.offsetLeft - (strip.clientWidth - chip.offsetWidth) / 2, behavior: calm() ? "auto" : "smooth" });
  });
  const follow = () => {
    bar.classList.toggle("stuck", bar.getBoundingClientRect().top <= (narrow() ? 70 : 78));
    if (performance.now() >= pressedUntil) light(sections.findLastIndex((s) => !s.hidden && s.getBoundingClientRect().top < innerHeight * 0.42));
  };
  bar.addEventListener("click", (event) => {
    const number = chips.indexOf(event.target.closest("a"));
    if (number < 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return; // a new tab or window
    event.preventDefault();
    if (field.value) clearSearch();
    light(number);
    pressedUntil = performance.now() + 900;
    scrollTo({ top: scrollY + sections[number].getBoundingClientRect().top - (narrow() ? 132 : 150), behavior: calm() ? "auto" : "smooth" });
  });
  let frame = 0;
  const onScroll = () => { frame ||= requestAnimationFrame(() => { frame = 0; choose(); follow(); }); };
  addEventListener("scroll", onScroll, { passive: true });
  addEventListener("resize", onScroll);
  setTimeout(onScroll, 400);

  // ---------- search: every word must be somewhere in the lesson
  const fold = (text) => text.toLowerCase().replace(/ё/g, "е");
  const allWords = (value) => (typeof value === "string" ? plain(value) : value && typeof value === "object" ? Object.values(value).map(allWords).join(" ") : "");
  const texts = new Map();
  const learn = (topics) => topics.forEach(({ id, rel, ...topic }) => texts.set(id, `${texts.get(id) || ""} ${fold(allWords(topic))}`));
  learn(guide.topics);
  /** The same names written in Russian letters. */
  const NAMES = { телег: "telegram", слак: "slack", гитхаб: "github", клод: "claude", клауд: "claude", кодекс: "codex", курсор: "cursor", докер: "docker", хром: "chrome", джемин: "gemini", гемин: "gemini", гугл: "google", сворм: "swarm", антиграв: "antigravity", виндо: "windows", макос: "macos", линукс: "linux", вижн: "vision", паник: "panic", конте: "context", эффор: "effort" };
  const has = (text, word) => text.includes(word) || Object.entries(NAMES).some(([russian, name]) => word.startsWith(russian) && text.includes(name));
  const field = root.querySelector(".find input"), nothing = root.querySelector(".none"), terms = [...root.querySelectorAll(".terms dl > div")];
  function search() {
    // a long word is cut by two letters: Russian endings change
    const asked = fold(field.value).split(/\s+/).filter(Boolean).map((word) => (word.length > 5 ? word.slice(0, -2) : word));
    const fits = (text) => asked.every((word) => has(text, word));
    cards.forEach((card) => { card.hidden = !fits(texts.get(card.dataset.id)); });
    terms.forEach((term) => { term.hidden = !fits(fold(term.textContent)); });
    root.querySelectorAll(".sec").forEach((section) => { section.hidden = asked.length > 0 && !section.querySelector(".card:not([hidden]), dl > div:not([hidden])"); });
    nothing.hidden = !asked.length || [...cards, ...terms].some((element) => !element.hidden);
    onScroll();
  }
  function clearSearch() { field.value = ""; search(); }
  field.addEventListener("input", search);
  // the words of the other language come when the reader turns to the search: many know the interface by its English names
  let learned = false;
  field.addEventListener("focus", async () => {
    if (learned) return;
    learned = true;
    try {
      const response = await fetch(homeOf(lang === "en" ? "ru" : "en"));
      learn(JSON.parse(new DOMParser().parseFromString(await response.text(), "text/html").getElementById("guide-data").textContent).topics);
      if (field.value) search();
    } catch { learned = false; /* no network: one language for now, the next turn to the search asks again */ }
  });
  field.addEventListener("keydown", (event) => { if (event.key === "Escape") clearSearch(); });

  return {
    field,
    /** The card of a lesson, visible even if a search has hidden it. */
    card(id) {
      if (cardOf(id).hidden) clearSearch();
      return cardOf(id);
    },
    /** Under an open lesson nothing moves and nothing takes the keyboard. */
    pause() { paused = root.inert = true; },
    resume() { paused = root.inert = false; playing = ""; choose(); },
  };
}
